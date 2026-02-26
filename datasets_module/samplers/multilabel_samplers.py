import logging
import os
import sys
from time import time

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import torch
from cvxpy import Minimize, Problem, Variable
from termcolor import colored
from torch import nn, optim

if __name__ == "__main__":
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )
from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()

import random
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Dict, Iterator, List, Optional, Protocol, Sequence, Set, Sized, Tuple

import torch
from torch.utils.data import Dataset

import datasets_module.samplers.samplers_plot_utils as samplers_plot_utils
import datasets_module.samplers.samplers_utils as samplers_utils
import labels_mapping.old_categories_labels_mapper as old_categories_labels_mapper_file
import utilities.utils_funcs as utils_funcs
from datasets_module.images_dataset import ImagesDataset
from datasets_module.mobile_dataset import MobileDataset
from datasets_module.samplers.base_sampler import BaseSampler


def class_cycler_splitter_to_train_val_test(
    train_weight: float,
    val_weight: float,
    ds: ImagesDataset,
    labels_statistics: List[Dict],
    seed: Optional[int] = None,  # Add seed parameter
):
    """
    Splits the given dataset into train, validation, and test sets based on the provided weights,
    and balancing the classes across the sets. Uses a seed for reproducible splits.

    Args:
        train_weight: Proportion of data for training set
        val_weight: Proportion of data for validation set
        ds: Dataset to split
        labels_statistics: Statistics about labels in the dataset
        seed: Random seed for reproducible splits. If None, random split is used.
    """
    # Set the random seed at the start of the function
    if seed is not None:
        # Save the current random state
        python_state = random.getstate()
        # Set the new seed
        log.info(f"For splitting to sets, uses random seed: {seed}")
        random.seed(seed)

    original_ds_len = len(ds)
    # Initialize mapping from new indices to original dataset indices
    sets_new_to_original_indices: Dict[str, List[int]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    train_target_size = int(train_weight * original_ds_len)
    val_target_size = int(val_weight * original_ds_len)
    test_target_size = original_ds_len - train_target_size - val_target_size

    sets_target_sizes = {
        "train": train_target_size,
        "val": val_target_size,
        "test": test_target_size,
    }
    original_indices_set_without_any_label = (
        samplers_utils.get_indices_set_without_any_label(
            labels_statistics, original_ds_len
        )
    )

    temp_original_indices_list_without_any_label = list(
        deepcopy(original_indices_set_without_any_label)
    )

    samples_without_any_label_size = len(temp_original_indices_list_without_any_label)
    val_samples_without_any_label_size = (
        int(samples_without_any_label_size * val_weight) + 1
    )  # cause both train and val rounded down.
    sets_samples_without_any_label_sizes = {
        "train": int(samples_without_any_label_size * train_weight),
        "val": val_samples_without_any_label_size,
        "test": samples_without_any_label_size
        - int(samples_without_any_label_size * train_weight)
        - val_samples_without_any_label_size,
    }
    # a deepcopy of it for counting how much more to take.
    sets_samples_without_any_label_remain_to_take = deepcopy(
        sets_samples_without_any_label_sizes
    )
    sets_samples_with_any_label_sizes = {
        "train": train_target_size - sets_samples_without_any_label_sizes["train"],
        "val": val_target_size
        - sets_samples_without_any_label_sizes["val"],  # here not need to balance.
        "test": test_target_size - sets_samples_without_any_label_sizes["test"],
    }
    sets_samples_with_any_label_remain_to_take = deepcopy(
        sets_samples_with_any_label_sizes
    )
    log.info(
        f"Sets samples without any label sizes: \n{sets_samples_without_any_label_sizes}"
    )
    log.info(
        f"Sets samples with any label sizes: \n{sets_samples_with_any_label_sizes}"
    )
    log.info(f"sets Target sizes: {sets_target_sizes}")
    # deep copy of the labels statistics to avoid modifying the original
    temp_labels_statistics = deepcopy(labels_statistics)
    while any(  # while exist set without target size reached
        len(sets_new_to_original_indices[set_name]) < target_size
        for set_name, target_size in sets_target_sizes.items()
    ):
        # log.info(
        #     f"still in while, cause sets sizes: {len(sets_new_to_original_indices['train'])}, {len(sets_new_to_original_indices['val'])}, {len(sets_new_to_original_indices['test'])} but targets: {train_target_size}, {val_target_size}, {test_target_size}"
        # )
        for label_stat in temp_labels_statistics:  # iterate labels
            # log.info(
            #     f"Look at label: {label_stat['mapped_label']}, with temp_labels_statistics: {temp_labels_statistics}"
            # )
            for set_name, target_size in sets_target_sizes.items():  # iterate sets
                if len(sets_new_to_original_indices[set_name]) >= target_size:
                    # log.info(f"set {set_name} reached target size")
                    continue  # set target size reached
                if (
                    len(label_stat["positive_indices"]) > 0
                    and sets_samples_with_any_label_remain_to_take[set_name] > 0
                ):
                    sets_samples_with_any_label_remain_to_take[set_name] -= 1
                    selected_original_index = random.choice(
                        label_stat["positive_indices"]
                    )
                    sets_new_to_original_indices[set_name].append(
                        selected_original_index
                    )
                    samplers_utils.remove_index_from_label_statistics(
                        selected_original_index, temp_labels_statistics
                    )
                else:
                    pass
                # now add index that not have any label(if target size not reached):
                if len(sets_new_to_original_indices[set_name]) >= target_size:
                    continue
                if len(temp_original_indices_list_without_any_label) > 0 and (
                    sets_samples_without_any_label_remain_to_take[set_name] > 0
                ):
                    sets_samples_without_any_label_remain_to_take[set_name] -= 1
                    selected_original_index_without_any_label = random.choice(
                        temp_original_indices_list_without_any_label
                    )
                    sets_new_to_original_indices[set_name].append(
                        selected_original_index_without_any_label
                    )
                    temp_original_indices_list_without_any_label.remove(
                        selected_original_index_without_any_label
                    )
                else:
                    pass
    del temp_original_indices_list_without_any_label  # all removed from there. for safety to not use.
    del temp_labels_statistics  # all removed from there. for safety to not use.
    # assert all indices took
    assert all(
        value == 0 for value in sets_samples_without_any_label_remain_to_take.values()
    )
    assert all(
        value == 0 for value in sets_samples_with_any_label_remain_to_take.values()
    )
    log.info(f"Sets new to original indices: {sets_new_to_original_indices}")

    # Create dataset subsets based on the indices collected
    train_original_indices = sets_new_to_original_indices["train"]
    val_original_indices = sets_new_to_original_indices["val"]
    test_original_indices = sets_new_to_original_indices["test"]
    train_dataset: Dataset = torch.utils.data.Subset(ds, train_original_indices)
    val_dataset: Dataset = torch.utils.data.Subset(ds, val_original_indices)
    test_dataset: Dataset = torch.utils.data.Subset(ds, test_original_indices)

    train_original_indices_labels_statistics = samplers_utils.get_sub_labels_statistics(
        train_original_indices, labels_statistics, inplace=False
    )
    train_new_indices_labels_statistics = (
        samplers_utils.map_labels_statistics_indices_to_new_indices(
            train_original_indices_labels_statistics,
            train_original_indices,
            inplace=False,
        )
    )

    sets_labels_count = samplers_utils.get_sets_labels_counts(
        labels_statistics, sets_new_to_original_indices
    )
    # iterate labels_counts keys and add for each set the "without any label" key with the value.
    for set_name, labels_count in sets_labels_count.items():
        labels_count["without any label"] = sets_samples_without_any_label_sizes[
            set_name
        ]

    # Calculate list of all train indices that don't have any label
    train_original_indices_without_any_label = list(
        set(train_original_indices).intersection(original_indices_set_without_any_label)
    )
    # map the the original indices to the new indices
    train_new_indices_without_any_label = [
        sets_new_to_original_indices["train"].index(original_index)
        for original_index in train_original_indices_without_any_label
    ]

    # Restore the random state if we used a seed
    if seed is not None:
        random.setstate(python_state)
    return (
        train_new_indices_without_any_label,
        train_new_indices_labels_statistics,
        train_original_indices_labels_statistics,
        train_dataset,
        val_dataset,
        test_dataset,
        sets_new_to_original_indices,
        sets_labels_count,
    )


class BalancedSampler(BaseSampler, ABC):

    def __init__(
        self,
        train_dataset,
        train_new_indices_labels_statistics,
        train_new_indices_without_any_label,
        indices_without_any_label_reduction_factor=0.5,
        labeled_samples_per_epoch_factor=1.0,
    ):
        super().__init__()
        self.train_dataset = train_dataset
        self.train_dataset_len = len(train_dataset)
        self.labeled_samples_per_epoch_factor = labeled_samples_per_epoch_factor

        self.train_new_indices_labels_statistics = deepcopy(
            train_new_indices_labels_statistics
        )
        self.train_new_indices_without_any_label = deepcopy(
            train_new_indices_without_any_label
        )
        self.indices_without_any_label_reduction_factor = (
            indices_without_any_label_reduction_factor
        )
        # all indices set - train_new_indices_without_any_label
        self.indices_with_labels = set(range(self.train_dataset_len)).difference(
            self.train_new_indices_without_any_label
        )
        self.sorted_indices_with_labels_list = sorted(list(self.indices_with_labels))
        self.labeled_samples_per_epoch = int(
            self.labeled_samples_per_epoch_factor
            * len(self.sorted_indices_with_labels_list)
        )
        # create the opposite mapping, train_idx_to_sorted_list_idx
        self.train_idx_to_sorted_list_idx = {
            train_idx: sorted_idx
            for sorted_idx, train_idx in enumerate(self.sorted_indices_with_labels_list)
        }
        log.info(
            f"Indices with labels: {len(self.indices_with_labels)}, without any label: {len(self.train_new_indices_without_any_label)}"
        )

        self.total_indices_without_any_label = len(
            self.train_new_indices_without_any_label
        )

        self.num_indices_without_any_label_to_sample_without_replacement = int(
            self.indices_without_any_label_reduction_factor
            * self.total_indices_without_any_label
        )
        self.samples_per_epoch = (
            self.labeled_samples_per_epoch
            + self.num_indices_without_any_label_to_sample_without_replacement
        )
        self.last_indices_loaded = []

        log.info(
            f"Initialized {self.__class__.__name__} with {self.train_dataset_len}=train len samples"
        )
        log.info(
            f"Total indices without any label: {self.total_indices_without_any_label}"
        )
        log.info(
            f"Number of indices without any label to sample without replacement = indices without any label * reduction factor = {self.num_indices_without_any_label_to_sample_without_replacement}"
        )

    def __iter__(self) -> Iterator[int]:
        self.last_indices_loaded = []

        # Sample indices without any label
        sampled_indices_without_any_label = random.sample(
            self.train_new_indices_without_any_label,
            self.num_indices_without_any_label_to_sample_without_replacement,
        )
        num_sampled_without_any_label = len(sampled_indices_without_any_label)
        self.last_indices_loaded.extend(sampled_indices_without_any_label)

        self.sample_labeled_indices()
        num_sampled_with_label = (
            len(self.last_indices_loaded) - num_sampled_without_any_label
        )
        log.info(
            f"Sampled {num_sampled_without_any_label} indices without any label from {self.total_indices_without_any_label} total, and {num_sampled_with_label} with label from {len(self.indices_with_labels)} images with labels , total in this epoch: {len(self.last_indices_loaded)}, train set size: {self.train_dataset_len}"
        )

        random.shuffle(self.last_indices_loaded)
        return iter(self.last_indices_loaded)

    @abstractmethod
    def sample_labeled_indices(self):
        raise NotImplementedError

    def __len__(self) -> int:
        return self.train_dataset_len

    def get_last_indices_loaded(self) -> Sequence[int]:
        return self.last_indices_loaded


def distribute_samples(
    bags_list: list, start_idx: int, remainder: float, mean_size: float, delete: bool
) -> list:
    """
    Distributes remainder samples among bags that come after start_idx, either removing or adding samples.
    Continues in a circular fashion until remainder is fully distributed or no more changes possible.

    Args:
        bags_list: List of (label_key, indices_list) tuples to distribute among
        start_idx: Starting index in bags_list - will only distribute to bags after this index
        remainder: Number of samples left to distribute
        mean_size: Target mean size

    Returns:
        Updated bags_list
    """
    j = start_idx + 1  # Start from the next bag after current

    while remainder > 0:
        # Reset to start if we've reached the end
        if j >= len(bags_list):
            j = start_idx + 1

        current_bag = bags_list[j][
            1
        ]  # Get the indices list from the tuple structure (key, indices_list)

        # For RUS - only delete if still above mean
        if delete and len(current_bag) <= mean_size:
            j += 1
            continue

        # For ROS - only add if still below mean
        if not delete and len(current_bag) >= mean_size:
            j += 1
            continue

        # Select random sample
        x = random.randint(0, len(current_bag) - 1)

        if delete:
            current_bag.pop(x)  # Remove the sample
        else:
            sample = current_bag[x]  # Get the sample to duplicate
            current_bag.append(sample)  # Add the duplicate

        remainder -= 1
        j += 1

    return bags_list


class LPROSSampler(BalancedSampler):
    # from https://link.springer.com/chapter/10.1007/978-3-642-40846-5_16
    def __init__(self, *args, expansion_factor: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.expansion_factor = expansion_factor
        self.cached_indices = None

    def _calculate_label_bags(self) -> Dict[str, List[int]]:
        """Calculate label bags by grouping indices by their label combinations."""
        label_bags = {}
        num_labels = len(self.train_new_indices_labels_statistics)

        for idx in self.indices_with_labels:
            label_vector = ["0"] * num_labels
            for label_idx, stat in enumerate(self.train_new_indices_labels_statistics):
                if idx in stat["positive_indices"]:
                    label_vector[label_idx] = "1"
            label_key = "".join(label_vector)

            if label_key not in label_bags:
                label_bags[label_key] = []
            label_bags[label_key].append(idx)

        return label_bags

    def sample_labeled_indices(self):
        if self.cached_indices is None:
            log.info(f"\n{'='*50}\nStarting LP-ROS sampling process\n{'='*50}")

            # Group indices by their label combinations
            label_bags = self._calculate_label_bags()
            log.info(f"Found {len(label_bags)} different label combinations")

            # Print label combinations statistics
            log.info("\nLabel combinations statistics:")
            for label_key, bag in label_bags.items():
                num_labels = sum(1 for bit in label_key if bit == "1")
                log.info(
                    f"Combination {label_key} (has {num_labels} labels): {len(bag)} samples"
                )

            # Calculate mean bag size
            total_indices = sum(len(bag) for bag in label_bags.values())
            mean_size = total_indices / len(label_bags)
            log.info(
                f"\nTotal indices: {total_indices}, Mean bag size: {mean_size:.2f}"
            )

            # Convert to list of tuples and identify minority bags
            bags_list = [(k, v) for k, v in label_bags.items()]
            minority_bags = [(k, v) for k, v in bags_list if len(v) < mean_size]

            log.info(f"Number of minority bags (size < mean): {len(minority_bags)}")
            log.info("Initial minority bag sizes:")
            for k, v in minority_bags:
                num_labels = sum(1 for bit in k if bit == "1")
                log.info(f"Combination {k} (has {num_labels} labels): {len(v)} samples")

            # Calculate total samples to add
            total_to_add = int(len(self.indices_with_labels) * self.expansion_factor)

            # Calculate mean increment PER MINORITY BAG
            mean_increment = total_to_add / len(minority_bags) if minority_bags else 0
            log.info(f"\nTotal samples to add: {total_to_add}")
            log.info(f"Mean increment per minority bag: {mean_increment:.2f}")

            # Sort minority bags from largest to smallest
            minority_bags.sort(key=lambda x: len(x[1]), reverse=True)

            # Process each minority bag
            total_added = 0
            for i, (label_key, bag) in enumerate(minority_bags):
                initial_size = len(bag)
                # Calculate increment for this bag
                under_mean = mean_size - len(bag)
                increment = min(under_mean, mean_increment)

                num_labels = sum(1 for bit in label_key if bit == "1")
                log.info(f"\nProcessing minority bag {i+1}/{len(minority_bags)}:")
                log.info(f"Label combination: {label_key} (has {num_labels} labels)")
                log.info(f"Initial size: {initial_size}")
                log.info(f"Under mean by: {under_mean:.2f}")
                log.info(f"Will add: {int(increment)} samples")

                # Add random samples
                for _ in range(int(increment)):
                    x = random.randint(0, len(bag) - 1)
                    sample = bag[x]
                    bag.append(sample)

                actual_increment = len(bag) - initial_size
                total_added += actual_increment

                # Distribute remainder to add among later minority bags
                remainder = mean_increment - increment
                if remainder > 0:
                    log.info(f"Distributing remainder: {remainder:.2f} samples")
                    minority_bags = distribute_samples(
                        minority_bags, i, remainder, mean_size, delete=False
                    )

                log.info(f"Final size: {len(bag)} (added {actual_increment})")

            # Update original bags_list with modified minority bags
            minority_dict = dict(minority_bags)
            bags_list = [(k, minority_dict.get(k, v)) for k, v in bags_list]

            log.info(f"\nFinal statistics:")
            log.info(f"Total samples added: {total_added}")
            log.info(f"Target addition was: {total_to_add}")

            # Combine all indices
            self.cached_indices = []
            for _, bag in bags_list:
                self.cached_indices.extend(bag)

            log.info(f"Final dataset size: {len(self.cached_indices)}")
            log.info(f"{'='*50}\n")

        self.last_indices_loaded.extend(self.cached_indices)


def ensure_valid_probability_distribution(p):
    """
    Ensures p is a valid probability distribution (non-negative, sums to 1).

    If p has negative values:
    1. Find the minimum value
    2. Take its absolute value
    3. Add to all p entries plus a small epsilon
    4. Normalize by dividing by the sum

    Args:
        p (torch.Tensor): Input vector

    Returns:
        torch.Tensor: Valid probability distribution
    """
    min_val = p.min().item()

    if min_val < 0:
        # Add abs(min_val) + small epsilon to all entries
        eps = 1e-8
        p_shifted = p + abs(min_val) + eps
        log.info(
            f"ensure_valid_probability_distribution: Had negative values (min={min_val:.3e}), "
            f"shifted all entries by {abs(min_val) + eps:.3e}"
        )
    else:
        p_shifted = p
        eps = 1e-10
        # Still add small epsilon to avoid zeros
        p_shifted = p_shifted + eps

    # Normalize to sum to 1
    p_normalized = p_shifted / p_shifted.sum()

    log.info(
        f"ensure_valid_probability_distribution: Result - min={p_normalized.min().item():.3e}, "
        f"max={p_normalized.max().item():.3e}, sum={p_normalized.sum().item():.6f}"
    )

    return p_normalized


class ProbabilityOptimizationSampler(BalancedSampler):
    """
    Base class for samplers that optimize a probability distribution p over samples.

    Common functionality:
    - Creating Y matrix
    - Sampling according to p
    - Plotting p and d vectors

    Subclasses need to implement:
    - compute_optimal_p(): Method to compute the optimal distribution
    """

    def __init__(
        self,
        train_dataset,
        train_new_indices_labels_statistics,
        train_new_indices_without_any_label,
        figures_dir,
        sorted_mapped_labels_to_classify_list,
        weight_vector=None,
        gamma=1000,
        indices_without_any_label_reduction_factor=0.5,
        labeled_samples_per_epoch_factor=1.0,
        sampler_type_name="probability_sampler",
        **kwargs,
    ):
        super().__init__(
            train_dataset,
            train_new_indices_labels_statistics,
            train_new_indices_without_any_label,
            indices_without_any_label_reduction_factor,
            labeled_samples_per_epoch_factor=labeled_samples_per_epoch_factor,
            **kwargs,
        )

        self.figures_dir = figures_dir
        self.sampler_figures_dir = os.path.join(
            figures_dir, f"{sampler_type_name}_figures"
        )
        os.makedirs(self.sampler_figures_dir, exist_ok=True)

        self.sorted_mapped_labels_to_classify_list = (
            sorted_mapped_labels_to_classify_list
        )
        self.weight_vector = weight_vector
        self.gamma = gamma

        # Plot weight vector if provided
        samplers_plot_utils.plot_weight_vector(
            self.weight_vector,
            self.sorted_mapped_labels_to_classify_list,
            self.sampler_figures_dir,
        )

        # Y col i represents labels of image: train_dataset[sorted_indices_with_labels_list[i]]
        self.Y = self.create_Y_matrix()

        # Compute optimal p (to be implemented by subclasses)
        self.opt_p_normalized = self.compute_optimal_p()

        # Plot p vector
        samplers_plot_utils.plot_p_vector(
            (
                self.opt_p_normalized.cpu().numpy()
                if isinstance(self.opt_p_normalized, torch.Tensor)
                else self.opt_p_normalized
            ),
            self.gamma,
            (
                torch.var(self.opt_p_normalized).item()
                if isinstance(self.opt_p_normalized, torch.Tensor)
                else torch.var(torch.tensor(self.opt_p_normalized)).item()
            ),
            save_dir=self.sampler_figures_dir,
            title=f"P Vector (γ={self.gamma:.2e})",
        )

        # Compute d = Y @ p
        self.d = self.Y @ self.opt_p_normalized

        # Plot d vector
        samplers_plot_utils.plot_d_vector(
            self.d.cpu().numpy(),
            self.gamma,
            self.sorted_mapped_labels_to_classify_list,
            save_dir=self.sampler_figures_dir,
        )

        log.info(
            f"{self.__class__.__name__}: p computed. "
            f"Var(p)={torch.var(self.opt_p_normalized).item():.3e}, "
            f"Var(d)={torch.var(self.d).item():.3e}"
        )

    def create_Y_matrix(self):
        """
        Creates the label matrix Y where:
        - Y[i, j] = 1 if sample j has label i, else 0
        - Rows correspond to classes
        - Columns correspond to samples with labels
        """
        num_classes = len(self.train_new_indices_labels_statistics)
        num_samples = len(self.indices_with_labels)
        Y = torch.zeros((num_classes, num_samples), dtype=torch.float32)

        for row_idx, mapped_label in enumerate(
            self.sorted_mapped_labels_to_classify_list
        ):
            positive_train_indices = get_positive_indices_for_label(
                mapped_label, self.train_new_indices_labels_statistics
            )
            for train_idx in positive_train_indices:
                y_col_idx = self.train_idx_to_sorted_list_idx[train_idx]
                Y[row_idx, y_col_idx] = 1

        return Y

    def compute_optimal_p(self):
        """
        Compute the optimal probability distribution p.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement compute_optimal_p()")

    def sample_labeled_indices(self):
        """
        Sample indices according to the optimal distribution p*
        Uses multinomial sampling
        """
        num_samples_to_gen = self.samples_per_epoch - len(self.last_indices_loaded)
        sampled_Y_cols_indices = torch.multinomial(
            self.opt_p_normalized, num_samples_to_gen, replacement=True
        ).tolist()
        train_indices_sampled = [
            self.sorted_indices_with_labels_list[col_idx]
            for col_idx in sampled_Y_cols_indices
        ]
        self.last_indices_loaded.extend(train_indices_sampled)


class InteriorPointMLCLAPPSSampler(ProbabilityOptimizationSampler):
    """
    ML-CLAPPS Sampler solved via an interior-point method using CVXPY + CLARABEL.

    Solves the convex QP from the ML-CLAPPS paper exactly:

        min   (1/m) ||M p||^2  +  (gamma/n) ||p - (1/n) 1||^2
        s.t.  1^T p = 1,  p >= 0

    where:
        w_hat = w / ||w||_1
        M     = Y - w_hat * 1^T * Y          (m x n)

    Expanding the squared norms:

        L(p) = (1/m) p^T M^T M p
             + (gamma/n) (p^T p  -  (2/n) 1^T p  +  (1/n^2) 1^T 1)

    Regrouping into standard QP form  (1/2) p^T H p  +  b^T p  +  const:

        L(p) = (1/2) p^T H p  +  b^T p  +  gamma/n^2

        H = (2/m) M^T M + (2*gamma/n) I     (n x n)
        b = -(2*gamma / n^2) 1               (n,)

    On the probability simplex  {p : 1^T p = 1, p >= 0},  the linear
    term is constant:

        b^T p = -(2*gamma/n^2) 1^T p = -(2*gamma/n^2)   (since 1^T p = 1)

    Since constant terms do not affect the argmin, the problem reduces to:

        p* = argmin_{p in simplex}  (1/2) p^T H p

    CLARABEL is an interior-point solver.
    """

    def __init__(
        self,
        train_dataset,
        train_new_indices_labels_statistics,
        train_new_indices_without_any_label,
        figures_dir,
        sorted_mapped_labels_to_classify_list,
        weight_vector=None,
        gamma=1000,
        indices_without_any_label_reduction_factor=0.5,
        labeled_samples_per_epoch_factor=1.0,
        **kwargs,
    ):
        super().__init__(
            train_dataset,
            train_new_indices_labels_statistics,
            train_new_indices_without_any_label,
            figures_dir,
            sorted_mapped_labels_to_classify_list,
            weight_vector=weight_vector,
            gamma=gamma,
            indices_without_any_label_reduction_factor=indices_without_any_label_reduction_factor,
            labeled_samples_per_epoch_factor=labeled_samples_per_epoch_factor,
            sampler_type_name="interior_point_ml_clapps",
            **kwargs,
        )
        self.init_time = (
            self._solve_time
        )  # only the QP solver time is meaningful overhead

    def __iter__(self):
        result = super().__iter__()
        self.last_iter_time = (
            0.0  # per-epoch is just multinomial sampling from precomputed p, trivial
        )
        return result

    def compute_optimal_p(self):
        """
        Solves the ML-CLAPPS QP using CVXPY with the CLARABEL interior-point solver.

        Returns:
            torch.Tensor: Optimal probability distribution p* of shape (n,)
        """
        if isinstance(self.Y, torch.Tensor):
            Y = self.Y.cpu().numpy().astype(float)
        else:
            Y = self.Y.astype(float)

        m, n = Y.shape
        gamma = self.gamma

        log.info(
            f"InteriorPointMLCLAPPS: Solving QP with γ={gamma}, "
            f"Y shape={Y.shape} (classes x samples)"
        )

        # Step 1: normalize importance vector
        if self.weight_vector is None:
            w_raw = np.ones(m)
        else:
            w_raw = (
                self.weight_vector.cpu().numpy()
                if isinstance(self.weight_vector, torch.Tensor)
                else np.array(self.weight_vector)
            )
        w_hat = w_raw / w_raw.sum()  # shape (m,)

        # Step 2: build M = Y - w_hat * 1^T * Y
        # w_hat @ 1^T has shape (m,1) * (1,m) -> outer product; then * Y
        M = Y - np.outer(w_hat, np.ones(m)) @ Y  # shape (m, n)

        # Step 3: build H for the QP form
        # H = (2/m) M^T M + (2*gamma/n) I
        H = (2.0 / m) * (M.T @ M) + (2.0 * gamma / n) * np.eye(n)

        log.info(f"InteriorPointMLCLAPPS: H shape={H.shape}, solving with CLARABEL...")

        # Step 4: set up and solve via CVXPY (interior-point via CLARABEL)
        p_var = cp.Variable(n)
        objective = cp.Minimize(0.5 * cp.quad_form(p_var, H))
        constraints = [cp.sum(p_var) == 1, p_var >= 0]
        prob = cp.Problem(objective, constraints)
        _t0 = time.time()
        prob.solve(solver=cp.CLARABEL)
        _solve_time = time.time() - _t0
        self._solve_time = _solve_time

        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(
                f"InteriorPointMLCLAPPS: CVXPY solver failed with status '{prob.status}'"
            )

        p_opt = np.array(p_var.value, dtype=float)

        # Numerical clean-up: clip tiny negatives introduced by solver tolerance
        p_opt = np.clip(p_opt, 0.0, None)
        p_opt /= p_opt.sum()

        log.info(
            f"InteriorPointMLCLAPPS: p* solved in {_solve_time:.3f}s. "
            f"min={p_opt.min():.3e}, max={p_opt.max():.3e}, sum={p_opt.sum():.6f}, "
            f"solver status='{prob.status}'"
        )

        device = (
            self.Y.device if isinstance(self.Y, torch.Tensor) else torch.device("cpu")
        )
        return torch.from_numpy(p_opt).float().to(device)


def get_positive_indices_for_label(
    mapped_label: str, train_new_indices_labels_statistics: List[Dict]
) -> List[int]:
    for label_stat in train_new_indices_labels_statistics:
        if label_stat["mapped_label"] == mapped_label:
            return label_stat["positive_indices"]


class UniformSampler(BalancedSampler):
    """
    A sampler that randomly samples indices (with replacement) from uniform distribution over the set of indices with labels,
    until the required number of samples (`self.samples_per_epoch`) is reached.
    """

    def sample_labeled_indices(self):
        while len(self.last_indices_loaded) < self.samples_per_epoch:
            # Randomly sample an index with replacement from the set of labeled indices
            sampled_index = random.choice(self.sorted_indices_with_labels_list)
            self.last_indices_loaded.append(sampled_index)


class LeastSampledClassSampler(BalancedSampler):
    "from https://github.com/issamemari/pytorch-multilabel-balanced-sampler"

    def sample_labeled_indices(self):
        labels_count = {
            label_stat["mapped_label"]: 0
            for label_stat in self.train_new_indices_labels_statistics
        }
        while len(self.last_indices_loaded) < self.samples_per_epoch:
            min_count = min(labels_count.values())
            min_labels = [
                label for label, count in labels_count.items() if count == min_count
            ]

            selected_label = random.choice(min_labels)
            # log.info(
            #     f"LeastSampledClassSampler: Min count: {min_count}, labels with min count: {min_labels} -> randomly selected label: {selected_label}"
            # )

            label_stat = next(
                stat
                for stat in self.train_new_indices_labels_statistics
                if stat["mapped_label"] == selected_label
            )

            if label_stat["positive_indices"]:

                sampled_index = random.choice(label_stat["positive_indices"])
                # log.info(
                #     f"positives of label {selected_label}: {label_stat['positive_indices']}"
                # )
                # log.info(f"So sampled randomly index {sampled_index}")
                self.last_indices_loaded.append(sampled_index)

                # Update counts for all labels associated with this index
                for stat in self.train_new_indices_labels_statistics:
                    if sampled_index in stat["positive_indices"]:
                        labels_count[stat["mapped_label"]] += 1

                log.info(f"Sampled index {sampled_index} for label {selected_label}")
            else:
                pass
                log.info(f"No indices for label {selected_label}")

        log.info(
            f"LeastSampledClassSampler: Final label counts (hope uniform):\n {labels_count}"
        )


from sklearn.cluster import KMeans


class ClusterUniformSampler(BalancedSampler):
    """
    Tries to achieve uniform sampling across all clusters (KMeans over multi-hot label vectors),
    instead of uniform sampling across labels.

    Implements the "ClusterClip" idea from:
    "Balanced Data Sampling for Language Model Training with Clustering"
    Yunfan Shao, Linyang Li, Zhaoye Fei, Hang Yan, Dahua Lin, Xipeng Qiu

    When sampling uniformly by cluster, small clusters can be repeatedly consumed, which may
    cause overfitting. ClusterClip mitigates this by capping how many samples can be drawn
    from any single cluster in an epoch; once a cluster reaches the cap it is knocked out and
    will not be sampled further (unless the epoch cannot be filled, in which case we fall back
    to unclipped sampling to avoid hanging the dataloader).
    """

    def __init__(
        self,
        *args,
        n_clusters: int = 10,
        max_samples_from_cluster: int | None = 1000,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.n_clusters = n_clusters
        self.max_samples_from_cluster = max_samples_from_cluster
        self.clusters = self.create_clusters()

    def create_clusters(self):
        # Create a binary matrix of samples x labels
        label_matrix = np.zeros(
            (len(self.train_dataset), len(self.train_new_indices_labels_statistics))
        )
        for i, stat in enumerate(self.train_new_indices_labels_statistics):
            label_matrix[stat["positive_indices"], i] = 1

        # Perform clustering
        kmeans = KMeans(n_clusters=self.n_clusters)
        cluster_labels = kmeans.fit_predict(label_matrix)

        # Group indices by cluster
        clusters = {i: [] for i in range(self.n_clusters)}
        for idx, cluster in enumerate(cluster_labels):
            clusters[cluster].append(idx)

        return clusters

    def sample_labeled_indices(self):
        num_samples_to_gen = self.samples_per_epoch - len(self.last_indices_loaded)
        if num_samples_to_gen <= 0:
            return

        non_empty_clusters = [c for c, idxs in self.clusters.items() if len(idxs) > 0]
        if not non_empty_clusters:
            log.warning(
                "ClusterUniformSampler: No non-empty clusters found. "
                "Falling back to uniform labeled sampling."
            )
            labeled_pool = list(self.indices_with_labels)
            for _ in range(num_samples_to_gen):
                self.last_indices_loaded.append(random.choice(labeled_pool))
            return

        # Track how many samples were drawn per cluster in this epoch.
        cluster_counts = {c: 0 for c in non_empty_clusters}

        max_per_cluster = self.max_samples_from_cluster
        if max_per_cluster is not None and max_per_cluster <= 0:
            max_per_cluster = None

        if max_per_cluster is not None:
            total_capacity = len(non_empty_clusters) * max_per_cluster
            if num_samples_to_gen > total_capacity:
                log.warning(
                    "ClusterUniformSampler: requested labeled samples exceed ClusterClip "
                    f"capacity (need={num_samples_to_gen}, capacity={total_capacity}, "
                    f"clusters={len(non_empty_clusters)}, max_samples_from_cluster={max_per_cluster}). "
                    "Will fall back to unclipped sampling once all clusters are knocked out."
                )

        active_clusters = set(non_empty_clusters)

        for _ in range(num_samples_to_gen):
            if not active_clusters:
                # Avoid hanging the dataloader if the epoch can't be filled under the cap.
                sampled_cluster = min(cluster_counts, key=cluster_counts.get)
            else:
                # Select the cluster with the least samples (approx uniform over clusters).
                sampled_cluster = min(active_clusters, key=lambda c: cluster_counts[c])

            # ClusterClip: knock out clusters that reached the cap.
            if (
                max_per_cluster is not None
                and cluster_counts[sampled_cluster] >= max_per_cluster
            ):
                if sampled_cluster in active_clusters:
                    active_clusters.remove(
                        sampled_cluster
                    )  # cluster not active anymore, we clip it
                # Retry this draw with a different cluster if possible.
                if active_clusters:
                    sampled_cluster = min(
                        active_clusters, key=lambda c: cluster_counts[c]
                    )
                # If no active clusters remain, we fall back above on next iteration.

            sampled_index = random.choice(self.clusters[sampled_cluster])
            self.last_indices_loaded.append(sampled_index)
            cluster_counts[sampled_cluster] += 1

        log.info(
            f"ClusterUniformSampler: Final cluster counts (labeled draws): {cluster_counts}"
        )


class RandomPermutationSampler(BaseSampler):
    def __init__(self, train_dataset):
        super().__init__()
        self.train_dataset = train_dataset
        self.indices = list(range(len(train_dataset)))
        self.last_indices_loaded = []

    def __iter__(self) -> Iterator[int]:
        self.last_indices_loaded = self.indices.copy()
        random.shuffle(self.last_indices_loaded)
        return iter(self.last_indices_loaded)

    def __len__(self) -> int:
        return len(self.train_dataset)

    def get_last_indices_loaded(self) -> Sequence[int]:
        return self.last_indices_loaded
