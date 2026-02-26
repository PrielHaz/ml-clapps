import os
import sys
from abc import ABC, abstractmethod

if __name__ == "__main__":
    # add to sys path the father directory of the directory of this file
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


class LabelMappingError(Exception):
    """Base exception for errors in label mapping operations."""

    def __init__(self, label, message="Error in label mapping"):
        self.label = label
        self.message = message
        super().__init__(self.message)

    def __str__(self):
        return f"{self.message}: {self.label}"


class MappedLabelNotFoundError(LabelMappingError):
    """Exception raised when a mapped label is not found in the tree."""

    def __init__(self, label, message="Mapped label not found in tree"):
        self.label = label
        self.message = message
        super().__init__(self.message)

    def __str__(self):
        return f"{self.message}: {self.label}"


class UnmappedLabelError(LabelMappingError):
    """Exception raised when an unmapped label doesn't map to any tree node."""

    def __init__(
        self, unmapped_label, message="Unmapped label does not map to any tree node"
    ):
        self.unmapped_label = unmapped_label
        self.message = message
        super().__init__(self.message)

    def __str__(self):
        return f"{self.message}: {self.unmapped_label}"


# * mapped_label == label in our terminology
# * unmapped_label == label in some dataset terminology
class LabelsMapper:
    label_not_in_task_string = "label_not_in_task"

    def __init__(self, mapped_labels_to_classify: set):
        self.mapped_labels_to_classify = mapped_labels_to_classify
        if not self.mapped_labels_to_classify_are_valid():
            raise LabelMappingError("Mapped labels to classify are not valid")

    @abstractmethod
    def mapped_labels_to_classify_are_valid(self) -> bool:
        """
        Return True if self.mapped_labels_to_classify are valid.
        """
        raise NotImplementedError

    @staticmethod
    def remove_label_not_in_task_string(lst_or_set):
        """
        Return param:lst_or_set without the string LabelsMapper.label_not_in_task_string.
        """
        if isinstance(lst_or_set, list):
            return [x for x in lst_or_set if x != LabelsMapper.label_not_in_task_string]
        elif isinstance(lst_or_set, set):
            return lst_or_set.discard(LabelsMapper.label_not_in_task_string)
        else:
            raise LabelMappingError(
                "param:lst_or_set must be a list or a set, but it's not"
            )

    @staticmethod
    def get_canonical_form(unmapped_label):
        """
        Return the canonical form of param:unmapped_label.
        """
        pass

    # requires more info so not static
    def get_canonial_form_for_classification_task(self, unmapped_label):
        """
        Return the unique canonial form that we want: param:unmapped_label to be classified as in training\testing.
        """
        raise NotImplementedError

    # @staticmethod
    # def distance()

    @staticmethod
    def equal_in_basic_form(label1, label2):
        """
        Return True if label1 and label2 are equal in basic form.
        """
        return LabelsMapper.basicize_label(label1) == LabelsMapper.basicize_label(
            label2
        )

    @staticmethod
    def basicize_label(label):
        """
        Basicize a label to a basic form.
        """
        trimmed_label = label.strip()
        spaces_and_hyphens_replaced_with_underscores = trimmed_label.replace(
            " ", "_"
        ).replace("-", "_")
        lowercase_trimmed = spaces_and_hyphens_replaced_with_underscores.lower()
        # Step 5: Replace multiple underscores with a single underscore
        two_or_more_underscores_replaced_with_one = "_".join(
            [x for x in lowercase_trimmed.split("_") if x != ""]
        )
        return two_or_more_underscores_replaced_with_one


if __name__ == "__main__":
    x = " type  - ___ I ___  "
    print(f"||{LabelsMapper.basicize_label(x)}||")
