import os
import sys

if __name__ == "__main__":
    # add to sys path the father directory of the directory of this file
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()

# import the color option
from termcolor import colored

import labels_mapping.labels_mapper as labels_mapper_file

# import labels_mapping.labels_tree_mapper as labels_tree_file
import labels_mapping.old_categories as old_categories


class OldCategoriesLabelsMapper(labels_mapper_file.LabelsMapper):
    def __init__(self, mapped_labels_to_classify: set):
        super().__init__(mapped_labels_to_classify)

    def mapped_labels_to_classify_are_valid(self) -> bool:
        """
        Return True if self.mapped_labels_to_classify are valid, False otherwise.
        In this mapper, valid iff all unmapped labels that mapped
        to one of the self.mapped_labels_to_classify are distinct,
        to simulate tree-structure where can't be 2 mapped labels with the same unmapped
        label that mapped to both. To allow better multilabel classification.
        """
        all_unmapped_labels_for_our_mapped_labels = set()
        for mapped_label in self.mapped_labels_to_classify:
            current_label_unmapped_labels = self.get_all_unmapped_labels(mapped_label)
            # if all_unmapped_labels_for_our_mapped_labels have intersection with
            # current_label_unmapped_labels - we found unmapped that mapped to 2 mapped labels,
            # so it's not a tree, so not valid.
            if (
                len(
                    all_unmapped_labels_for_our_mapped_labels.intersection(
                        current_label_unmapped_labels
                    )
                )
                > 0
            ):
                print(
                    colored(
                        "Found unmapped labels that mapped to >1 mapped labels, try remove some mapped labels to classify. The unmapped for each mapped is:",
                        "red",
                    )
                )
                for mapped_label in self.mapped_labels_to_classify:
                    print(
                        colored(
                            f"{mapped_label}: {self.get_all_unmapped_labels(mapped_label)}",
                            "red",
                        )
                    )
                    print(
                        colored(
                            f"for example, the labels:{all_unmapped_labels_for_our_mapped_labels.intersection(current_label_unmapped_labels)} appear in >1 mapped labels",
                            "red",
                        )
                    )
                # so it's not a tree, so not valid"
                return False
            all_unmapped_labels_for_our_mapped_labels.update(
                current_label_unmapped_labels
            )
        return True

    @staticmethod
    def get_all_unmapped_labels(mapped_label):
        """
        Return all datasets labels(unmapped_labels) that mapped to param:mapped_label.
        """
        all_unmapped_labels_set = set()
        for (
            categories_ds_name,
            categories_object,
        ) in old_categories.dataset_lookup_dicts.items():
            ds_lookup_dict = categories_object.get_categories_lookup_dict()
            for (
                categories_terminology_disease_name,
                unmapped_labels,
            ) in ds_lookup_dict.items():
                if labels_mapper_file.LabelsMapper.equal_in_basic_form(
                    mapped_label, categories_terminology_disease_name
                ):
                    # if one label only - make it anyway in a list format as others.
                    if isinstance(unmapped_labels, str):
                        unmapped_labels = [unmapped_labels]
                    all_unmapped_labels_set.update(unmapped_labels)
        return all_unmapped_labels_set

    # override
    @staticmethod
    def get_all_mapped_labels(unmapped_label):
        """
        Return the old categories forms of param:unmapped_label, all our terminologies labels for this unmapped_label.
        """
        all_mapped_labels = set()
        basic_label = labels_mapper_file.LabelsMapper.basicize_label(unmapped_label)
        # iterate old_categories.dataset_lookup_dicts keys and values
        for (
            categories_ds_name,
            categories_object,
        ) in old_categories.dataset_lookup_dicts.items():
            ds_lookup_dict = categories_object.get_categories_lookup_dict()
            for (
                categories_terminology_disease_name,
                disease_labels,
            ) in ds_lookup_dict.items():
                # if one label only - make it anyway in a list format as others.
                if isinstance(disease_labels, str):
                    disease_labels = [disease_labels]
                basic_disease_labels = [
                    labels_mapper_file.LabelsMapper.basicize_label(x)
                    for x in disease_labels
                ]
                if basic_label in basic_disease_labels:
                    all_mapped_labels.add(categories_terminology_disease_name)
        return all_mapped_labels

    def get_canonial_form_for_classification_task(self, unmapped_label):
        """
        Return the unique canonial form that we want: param:unmapped_label to be
        classified as in training\testing.
        """
        mapped_labels_for_unmapped = OldCategoriesLabelsMapper.get_all_mapped_labels(
            unmapped_label
        )
        mapped_labels_to_classify_intersection_mapped_labels_for_unmapped = (
            self.mapped_labels_to_classify.intersection(mapped_labels_for_unmapped)
        )
        # print(
        #     f"unmapped = {unmapped_label}, mapped_labels_for_unmapped = {mapped_labels_for_unmapped}, self.mapped_labels_to_classify = {self.mapped_labels_to_classify}"
        # )
        # print(
        #     f"intersection: {mapped_labels_to_classify_intersection_mapped_labels_for_unmapped}"
        # )
        # assert mapped_labels_for_unmapped intersect self.mapped_labels_to_classify have <=1 elem. Cause the validation check should assert it.
        # len=0 represent image with no label we want to classify. 1 if it has. >2 is error that validation not recognized.
        intersection_len = len(
            mapped_labels_to_classify_intersection_mapped_labels_for_unmapped
        )
        assert intersection_len <= 1
        if intersection_len == 0:
            return labels_mapper_file.LabelsMapper.label_not_in_task_string
        # now len must be 1
        return mapped_labels_to_classify_intersection_mapped_labels_for_unmapped.pop()

    @staticmethod
    def equal_in_basic_form(label1, label2):
        # use the father class method
        return labels_mapper_file.LabelsMapper.equal_in_basic_form(label1, label2)


def test_get_old_categories_form(old_categories_labels_mapper):
    # assertion for example. cause type I is in both AV Block - First-degree and PR Interval - Prolonged
    assert old_categories_labels_mapper.get_all_unmapped_labels(
        "AV Block - First-degree"
    ) == {
        "LPR",
        "1dAVb",
        "AV Block - First-degree",
        "AV block_ varying conduction",
        " type I",
        "IAVB",
        "AV Block",
    }
    assert old_categories_labels_mapper.get_all_mapped_labels(
        "type  - ___ I ___  "
    ) == {
        "AV Block - First-degree",
        "PR Interval - Prolonged",
    }
    # assert all possibles:
    for (
        categories_ds_name,
        categories_object,
    ) in old_categories.dataset_lookup_dicts.items():
        ds_lookup_dict = categories_object.get_categories_lookup_dict()
        for (
            categories_terminology_disease_name,
            disease_labels,
        ) in ds_lookup_dict.items():
            # if one label only - make it anyway in a list format as others.
            if isinstance(disease_labels, str):
                disease_labels = [disease_labels]
            for ds_label in disease_labels:
                print(
                    f"asserting that {ds_label} is {categories_terminology_disease_name}"
                )
                print(
                    f"so need that:{categories_terminology_disease_name} is in:{old_categories_labels_mapper.get_all_mapped_labels(ds_label)}"
                )
                assert (
                    categories_terminology_disease_name
                    in old_categories_labels_mapper.get_all_mapped_labels(ds_label)
                )


def test_valid_mapped_labels():
    mapped_labels_to_classify = {
        "AV Block - First-degree",
        "AV Block - Second-degree",
        "PR Interval - Prolonged",
    }
    try:
        old_categories_labels_mapper = OldCategoriesLabelsMapper(
            mapped_labels_to_classify
        )
    except labels_mapper_file.LabelMappingError:
        print(colored("mapped_labels_to_classify_are_valid passed test", "green"))


if __name__ == "__main__":
    mapped_labels_to_classify = {
        "AV Block - First-degree",
        "AV Block - Second-degree",
    }
    old_categories_labels_mapper = OldCategoriesLabelsMapper(mapped_labels_to_classify)
    # test_valid_mapped_labels()
    print(
        old_categories_labels_mapper.get_canonial_form_for_classification_task(
            # "AV Block - First-degree"
            " type I"
        )
    )
