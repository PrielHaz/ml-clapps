import os
import sys

if __name__ == "__main__":
    # Add to sys path the parent directory of the directory of this file
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import labels_mapping.labels_mapper as labels_mapper_file
from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


class IdentityLabelsMapper(labels_mapper_file.LabelsMapper):
    def __init__(self, mapped_labels_to_classify: set):
        super().__init__(mapped_labels_to_classify)

    def mapped_labels_to_classify_are_valid(self) -> bool:
        """
        Return True if self.mapped_labels_to_classify are valid, False otherwise.
        Validity check:
        - No empty strings in mapped_labels_to_classify.
        - No duplicate labels.
        """
        # Check for empty strings
        if "" in self.mapped_labels_to_classify:
            return False

        # Check for duplicates
        if len(self.mapped_labels_to_classify) != len(
            set(self.mapped_labels_to_classify)
        ):
            return False

        return True

    def get_canonial_form_for_classification_task(self, unmapped_label):
        """
        Return the unique canonical form for classification:
        - If unmapped_label is in mapped_labels_to_classify, return unmapped_label.
        - Otherwise, return label_not_in_task_string.
        """
        if unmapped_label in self.mapped_labels_to_classify:
            return unmapped_label
        return labels_mapper_file.LabelsMapper.label_not_in_task_string


# Example test cases
if __name__ == "__main__":
    mapped_labels_to_classify = {"label1", "label2", "label3"}

    try:
        identity_mapper = IdentityLabelsMapper(mapped_labels_to_classify)
        print(
            identity_mapper.get_canonial_form_for_classification_task("label1")
        )  # Should return "label1"
        print(
            identity_mapper.get_canonial_form_for_classification_task("saddsgsddsfa")
        )  # Should return "label_not_in_task"
    except labels_mapper_file.LabelMappingError as e:
        log.error(f"Label mapping error: {e}")
    # empty:
    try:
        identity_mapper = IdentityLabelsMapper(mapped_labels_to_classify)
        print(
            identity_mapper.get_canonial_form_for_classification_task("")
        )  # Should raise an error
    except labels_mapper_file.LabelMappingError as e:
        log.error(f"Label mapping error: {e}")
