from typing import Dict, Set, Callable


# File: dataset_labels.py
class ImageNotInLabelsException(Exception):
    def __init__(self, message="Image not found in labels object"):
        self.message = message
        super().__init__(self.message)


class DatasetLabels:

    def __init__(
        self,
        mapped_labels_to_classify,
        image_basename_to_index_score_func: Callable[[str], int],
    ):
        self.image_base_name_to_labels_str_set: Dict[str, Set[str]] = {}
        self.sorted_images_basenames = None
        self.sorted_mapped_labels_to_classify_list = sorted(
            list(mapped_labels_to_classify)
        )
        self.image_basename_to_index_score_func = image_basename_to_index_score_func

    def add_label(self, image_basename, mapped_labels):
        if image_basename not in self.image_base_name_to_labels_str_set:
            self.image_base_name_to_labels_str_set[image_basename] = set()
            # Invalidate the sorted list as the keys have changed
            self.sorted_images_basenames = None
        self.image_base_name_to_labels_str_set[image_basename].update(mapped_labels)

    def get_labels_str_set_for_basename(self, image_basename):
        if image_basename not in self.image_base_name_to_labels_str_set:
            raise ImageNotInLabelsException(
                f"Image '{image_basename}' not found in labels object"
            )
        return self.image_base_name_to_labels_str_set[image_basename]

    def get_labels_binary_vector_for_labels_we_classify(self, image_basename):
        """
        Return a binary vector of the labels we classify.
        Index i in the vector will be 1 if the ith(alphabetically)
        label in self.sorted_mapped_labels_to_classify_list is in the labels of the image.
        """
        image_labels_str_set = self.get_labels_str_set_for_basename(image_basename)
        return self.mapped_labels_we_classify_str_set_to_binary_vector(
            image_labels_str_set
        )

    def binary_vector_to_mapped_labels_we_classify_str_set(self, binary_vector):
        """
        Return a set of labels whose indices in the binary vector are 1.
        """
        mapped_labels_str_set = set()
        for i, bit in enumerate(binary_vector):
            if bit == 1:
                mapped_labels_str_set.add(self.sorted_mapped_labels_to_classify_list[i])
        return mapped_labels_str_set

    def mapped_labels_we_classify_str_set_to_binary_vector(self, mapped_labels_str_set):
        """
        Return a binary vector of the labels we classify.
        Index i in the vector will be 1 if the ith(alphabetically)
        label in self.sorted_mapped_labels_to_classify_list is in the labels of the image.
        """
        labels_binary_vector = [
            int(label in mapped_labels_str_set)
            for label in self.sorted_mapped_labels_to_classify_list
        ]
        return labels_binary_vector

    def binary_vector_to_labels_str_set(self, binary_vector):
        """
        Return a set of labels whose indices in the binary vector are 1.
        """
        labels_str_set = set()
        for i, bit in enumerate(binary_vector):
            if bit == 1:
                labels_str_set.add(self.sorted_mapped_labels_to_classify_list[i])
        return labels_str_set

    def get_sorted_images_basenames(self):
        if self.sorted_images_basenames is None:
            # Sort(ascending) and update the list only if it's None
            # print(f"keys before sorting: {self.image_base_name_to_labels_str_set.keys()}")
            # sort by: image_basename_to_index_score_func if not None, else by image_basename
            self.sorted_images_basenames = sorted(
                self.image_base_name_to_labels_str_set.keys(),
                # * Maybe check uniqueness of the scores, so that only 1 sorting will be possible
                key=self.image_basename_to_index_score_func,  # None will sort it by the python default sorting
            )
            # print(f"keys after sorting: {self.sorted_images_basenames}")
        return self.sorted_images_basenames

    def get_sorted_mapped_labels_to_classify_list(self):
        # ret copy
        return self.sorted_mapped_labels_to_classify_list.copy()
