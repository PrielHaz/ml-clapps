# File: datasets_module/images_dataset.py
import logging
import os
import sys

from matplotlib import pyplot as plt
from tqdm import tqdm

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from utilities.logging_preferences import LoggingManager
from utilities.utils_funcs import delete_files_with_ending

log = LoggingManager.get_logger()

import shutil
from abc import ABC, abstractmethod
from typing import Callable, Dict, Set, Union

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import utilities.torch_utils as torch_utils
from labels_mapping.labels_mapper import LabelsMapper


class ImagesDataset(Dataset, ABC):
    UNIFORM_IMAGES_SIZE_W_H = (
        1600,
        900,
    )  # Target size for all images (Width x Height)
    UNIFORM_IMAGES_SIZE_H_W = (
        UNIFORM_IMAGES_SIZE_W_H[1],
        UNIFORM_IMAGES_SIZE_W_H[0],
    )  # Target size (Height x Width)

    def __init__(
        self,
        labels_mapper: LabelsMapper,
        mapped_labels_to_classify: set,
        images_dir: str,
        labels_file: str,
        original_image_size_W_H: tuple[int, int],  # (width, height)
        means: list[float],
        stds: list[float],
        images_ext: str = "png",
        image_basename_to_index_score_func: Callable[[str], int] = None,
        augmentations: list[Callable] = None,
    ):
        if images_dir[-1] == "/":  # Remove trailing slash
            images_dir = images_dir[:-1]
        self.images_dir = images_dir
        self.labels_file = labels_file
        self.labels_mapper = labels_mapper
        self.mapped_labels_to_classify = mapped_labels_to_classify
        self.original_image_size_W_H = original_image_size_W_H
        self.means = means
        self.stds = stds
        self.images_ext = images_ext
        self.image_basename_to_index_score_func: Callable[[str], int] = (
            image_basename_to_index_score_func
        )

        self.images_dir_name = os.path.basename(self.images_dir)
        self.images_dir_father = os.path.dirname(self.images_dir)
        self.ds_labels = None  # will be loaded in load_labels in each child class
        self.augmentations = augmentations
        log.info(
            f"{self.get_dataset_name()} dataset: images_dir: {self.images_dir}, labels_file: {self.labels_file}, labels_mapper: {labels_mapper}"
        )

    # function that reverses the normalization process for an image tensor. Tested.
    def unnormalize(self, image_tensor, inplace=False):
        return torch_utils.unnormalize(
            self.means, self.stds, image_tensor, inplace=inplace
        )

    def get_unnormalized_image(self, index, inplace=False):
        image, y = self[index]
        return self.unnormalize(image, inplace=inplace), y

    @abstractmethod
    def load_labels(self):
        raise NotImplementedError(
            "load_labels method must be implemented and load DatasetLabels object to self.labels"
        )

    def get_dataset_name(self):
        return self.__class__.__name__

    def __len__(self):
        # Return the number of sorted image basenames
        return len(self.ds_labels.get_sorted_images_basenames())

    def __getitem__(self, idx):
        # Get the sorted list of image basenames
        sorted_basenames = self.ds_labels.get_sorted_images_basenames()
        # Access the basename corresponding to the given index
        image_basename = sorted_basenames[idx]

        # Load the tensor image
        image_path = os.path.join(
            self.images_dir, f"{image_basename}.{self.images_ext}"
        )
        pil_image = Image.open(image_path).convert(
            "RGB"
        )  # convert not neccessaty for RGB(it's already RGB) but for unified format(removes png transparent channels etc)
        transformed_image_tensor = self.transform(pil_image)
        binary_labels_vector = (
            self.ds_labels.get_labels_binary_vector_for_labels_we_classify(
                image_basename
            )
        )  # can use binary_vector_to_labels_str_set to convert to strings
        # log.debug(f"getitem[{idx}] of dataset: {self.get_dataset_name()} returns:")
        # log.debug(f"tensor_image.shape: {tensor_image.shape}")
        # log.debug(f"binary_labels_vector: {binary_labels_vector}")
        return transformed_image_tensor, torch.tensor(binary_labels_vector)

    def calculate_dataset_statistics(self, append_to_csv: bool = True):
        # Initialize the variables for calculating means and stds
        channel_sums = torch.tensor([0.0, 0.0, 0.0])
        num_pixels = 0

        # Load the first image to get its resolution
        first_image, _ = self[0]
        first_image_resolution = first_image.shape[1:3]  # Get height and width
        log.info(
            f"Calc {self.get_dataset_name()} statistics, resolution: {first_image_resolution}"
        )
        # First pass to calculate means
        for i in tqdm(range(len(self)), desc="First pass (calculating means)"):
            image, _ = self[i]
            channel_sums += image.sum([1, 2])
            num_pixels += image.shape[1] * image.shape[2]

        means = channel_sums / num_pixels

        log.info(
            f"means: {means}, channel_sums: {channel_sums}, num_pixels: {num_pixels}"
        )

        # Second pass to calculate standard deviations
        channel_sq_diffs = torch.tensor([0.0, 0.0, 0.0])

        for i in tqdm(range(len(self)), desc="Second pass (calculating std)"):
            image, _ = self[i]
            channel_sq_diffs += ((image - means[:, None, None]) ** 2).sum(
                [1, 2]
            )  # sum on H and W, to remain the channel dim
        correction = 1
        variances = channel_sq_diffs / (
            num_pixels - correction
        )  # correction of 1 is pretty negligible for large datasets
        stds = torch.sqrt(variances)

        if append_to_csv:
            # Data for DataFrame
            data = {
                "image_resolution": [
                    f"{first_image_resolution[0]}x{first_image_resolution[1]}"
                ],
                "red_mean": [means[0].item()],
                "green_mean": [means[1].item()],
                "blue_mean": [means[2].item()],
                "red_std": [stds[0].item()],
                "green_std": [stds[1].item()],
                "blue_std": [stds[2].item()],
            }

            stats_file = os.path.join(
                self.images_dir_father, f"{self.get_dataset_name()}_stats.csv"
            )

            # Create or append the CSV file
            if os.path.isfile(stats_file):
                df = pd.read_csv(stats_file)
                new_df = pd.DataFrame(data)
                updated_df = pd.concat([df, new_df], ignore_index=True)
            else:
                updated_df = pd.DataFrame(data)

            updated_df.to_csv(stats_file, index=False)

        return means.tolist(), stds.tolist()

    def get_dataset_labels_statistics(self) -> list[Dict[str, Union[int, str, list]]]:
        """
        Calculate and return statistics for dataset labels, providing the count of images
        associated with each label and the indices of positive examples.

        Returns:
            list[dict]: A list of dictionaries with each dict containing:
                        - index_in_binary_vector: The index of the label in the binary vector.
                        - mapped_label: The actual label corresponding to the index.
                        - Trues_in_ds: The count of images in the dataset with this label.
                        - positive_indices: The indices of the images with this label.
        """
        # Initialize structures to store counts and indices for each label
        label_counts = [0] * len(self.ds_labels.sorted_mapped_labels_to_classify_list)
        positive_indices = {i: [] for i in range(len(label_counts))}

        # Iterate over all images, increment count for each label present, and store indices
        sorted_basenames = self.ds_labels.get_sorted_images_basenames()
        for idx, image_basename in enumerate(sorted_basenames):
            binary_vector = (
                self.ds_labels.get_labels_binary_vector_for_labels_we_classify(
                    image_basename
                )
            )
            for i, presence in enumerate(binary_vector):
                if presence == 1:
                    label_counts[i] += 1  # another positive for label i
                    positive_indices[i].append(
                        idx
                    )  # cause image with idx have the ith disease

        # Create the list of dictionaries, each with data on 1 label (disease)
        labels_statistics = [
            {
                "index_in_binary_vector": i,
                "mapped_label": self.ds_labels.sorted_mapped_labels_to_classify_list[i],
                "Trues_in_ds": label_counts[i],
                "positive_indices": positive_indices[i],
            }
            for i in range(len(label_counts))
        ]

        return labels_statistics

    def get_labels_matrix(self, save_path: str = None):
        """
        Generate a labels matrix for the entire dataset.

        The matrix will have dimensions:
        - Rows: Number of labels we're classifying
        - Columns: Number of images in the dataset

        Each column represents the binary vector for an image in the dataset.

        Args:
        save_path (str, optional): Path to save the labels matrix as a PyTorch tensor.
                                If None, the matrix won't be saved.

        Returns:
        torch.Tensor: The labels matrix
        """
        num_labels = len(self.ds_labels.sorted_mapped_labels_to_classify_list)
        num_images = len(self)

        # Initialize the matrix
        labels_matrix = torch.zeros(num_labels, num_images, dtype=torch.float32)
        sorted_basenames = self.ds_labels.get_sorted_images_basenames()
        # Fill the matrix
        for i in range(num_images):
            image_basename = sorted_basenames[i]
            binary_vector = (
                self.ds_labels.get_labels_binary_vector_for_labels_we_classify(
                    image_basename
                )
            )
            labels_matrix[:, i] = torch.tensor(binary_vector, dtype=torch.float32)

        # Save the matrix if a save path is provided
        if save_path:
            data = {
                "labels_matrix": labels_matrix,
                "sorted_labels": self.ds_labels.sorted_mapped_labels_to_classify_list,
            }
            torch.save(data, save_path)
            print(f"Labels matrix saved to {save_path}")

        return labels_matrix

    ################# Utility Functions #################

    def show_images(self, num_images_to_save=5):
        # Create the DataLoader with a batch size of 1
        dataloader = DataLoader(self, batch_size=1, shuffle=False)

        def show_images_aux(image, label, index):
            log.info(
                f"Image shape: {image.shape}, Value range: {image.min()} until: {image.max()}"
            )
            # Reverse the normalization
            # means = torch.tensor(MobileDataset.means).view(3, 1, 1)
            # stds = torch.tensor(MobileDataset.stds).view(3, 1, 1)
            if image.shape[0] == 3:  # assuming 3 channels (RGB)
                # image = image * stds + means  # Unnormalize
                # unormalize using mobile_dataset
                image = self.unnormalize(image)
                image = image.permute(1, 2, 0)  # Rearrange dimensions for plotting
            plt.figure(figsize=(20, 20))
            plt.imshow(image)
            plt.title(f"Labels: {label}, image index in dl: {index}")
            plt.axis("off")

            # Save the figure
            plt.savefig(f"{index}.png")
            plt.close()  # Close the figure to free memory

        # Iterate over the DataLoader
        for i, batch in enumerate(dataloader):
            images, labels = batch
            if i < num_images_to_save:
                show_images_aux(
                    images[0], labels[0], i
                )  # Access the first (and only) element in the batch
            else:
                break
