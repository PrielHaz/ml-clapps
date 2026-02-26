# File: mobile_dataset.py

import logging
import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


import configparser
import csv
import getpass
from collections import Counter
from typing import Callable, Union

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import utilities.utils_funcs as utils_funcs
from datasets_module.dataset_labels import DatasetLabels, ImageNotInLabelsException
from datasets_module.images_dataset import ImagesDataset
from labels_mapping.labels_mapper import LabelsMapper
from utilities.configs.config_funcs import get_config_value


class MobileDataset(ImagesDataset):

    means = [
        0.645534694194794,
        0.626623511314392,
        0.619095325469971,
    ]
    stds = [0.192399442195892, 0.189810246229172, 0.195195987820625]
    mobile_default_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize(
                (500, 889), interpolation=InterpolationMode.BICUBIC, antialias=True
            ),
            transforms.Normalize(mean=means, std=stds),
        ]
    )

    def __init__(
        self,
        labels_mapper: LabelsMapper,
        mapped_labels_to_classify: set,
        images_dir: str = get_config_value("MobileDataset", "pngs_path"),
        labels_file: str = get_config_value("MobileDataset", "labels_path"),
        original_image_size_W_H: tuple[int, int] = (1920, 1080),
        images_ext: str = "png",
        image_basename_to_index_score_func: Callable[[str], int] = int,
    ):
        self.transform = MobileDataset.mobile_default_transform
        super().__init__(
            labels_mapper,
            mapped_labels_to_classify,
            images_dir,
            labels_file,
            original_image_size_W_H,
            MobileDataset.means,
            MobileDataset.stds,
            images_ext=images_ext,
            image_basename_to_index_score_func=image_basename_to_index_score_func,
        )
        # only vars specified for this dataset
        self.col_contain_img_num = 0
        self.first_col_contain_labels = 3
        self.ds_labels: DatasetLabels = self.load_labels()

    def load_labels(self):
        dataset_labels: DatasetLabels = DatasetLabels(
            self.mapped_labels_to_classify, self.image_basename_to_index_score_func
        )
        existing_images = {
            f for f in os.listdir(self.images_dir) if f.endswith(f".{self.images_ext}")
        }

        with open(self.labels_file, "r") as file:
            reader = csv.reader(file)
            for row in reader:
                image_num = row[self.col_contain_img_num]
                img_file_name = f"{image_num}.{self.images_ext}"
                if img_file_name not in existing_images:
                    continue  # we need to label only images we have
                image_labels = row[self.first_col_contain_labels :]
                # log.info(f"Mobile: image{image_num} unmapped_labels: {image_labels}")
                mapped_labels_set_for_curr_img = {  # use mapper to get our terminology
                    self.labels_mapper.get_canonial_form_for_classification_task(label)
                    for label in image_labels
                }
                # remove label_not_in_task_string. We already know that not all image labels are in the labels we want to classify..
                mapped_labels_set_for_curr_img.discard(
                    LabelsMapper.label_not_in_task_string
                )
                image_basename = str(image_num)
                dataset_labels.add_label(image_basename, mapped_labels_set_for_curr_img)
                # log.info(
                #     f"Now dataset_labels.image_base_name_to_labels_str_set is: {dataset_labels.image_base_name_to_labels_str_set}"
                # )
        return dataset_labels

    # To get all unmapped labels

    @staticmethod
    def get_all_unmapped_labels(
        images_dir: str,
        labels_file: str,
        images_ext: str = "png",
        col_contain_img_num: int = 0,
        first_col_contain_labels: int = 3,
    ) -> tuple[set, list[tuple[str, int]]]:
        """
        Static method to get the union of all labels and class statistics.

        Args:
            images_dir (str): Directory containing the image files.
            labels_file (str): Path to the labels file.
            images_ext (str, optional): Extension of the image files. Defaults to "png".
            col_contain_img_num (int, optional): Column index containing image numbers. Defaults to 0.
            first_col_contain_labels (int, optional): Column index of the first label. Defaults to 3.

        Returns:
            tuple: A tuple containing:
                - set: The union of all unmapped labels.
                - list[tuple[str, int]]: A list of tuples (class, class_positives), sorted by class_positives in ascending order.
        """
        all_unmapped_labels_set = set()
        label_counter = Counter()
        existing_images = {
            f for f in os.listdir(images_dir) if f.endswith(f".{images_ext}")
        }

        with open(labels_file, "r") as file:
            reader = csv.reader(file)
            for row in reader:
                image_num = row[col_contain_img_num]
                img_file_name = f"{image_num}.{images_ext}"
                if img_file_name not in existing_images:
                    continue  # Skip if the image file does not exist
                image_labels = row[first_col_contain_labels:]
                all_unmapped_labels_set.update(image_labels)
                label_counter.update(image_labels)

        # Create a sorted list of tuples (class, class_positives) in ascending order
        class_statistics = sorted(label_counter.items(), key=lambda x: x[1])

        return all_unmapped_labels_set, class_statistics


def test_get_labels_statistics(mobile_dataset):
    indices_to_inspect = {1, 3, 9}
    statistics = mobile_dataset.get_labels_statistics(indices_to_inspect, save=True)
    assert statistics == {
        "Sinus Bradycardia": 1,
        "T Wave Inversion": 2,
        "QT Interval - Prolonged": 1,
        "QRS - Prolonged": 1,
        "Wolff-Parkinson-White": 1,
        "PR Interval - Short": 1,
    }


def run_module_tests(mobile_dataset):
    test_get_labels_statistics(mobile_dataset)
