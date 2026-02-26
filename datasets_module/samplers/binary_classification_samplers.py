# logger
import logging
import os
import sys

if __name__ == "__main__":
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )


from datasets_module.samplers.my_weighted_random_sampler import MyWeightedRandomSampler
from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()
import random

import torch
from torch.utils.data import DataLoader, Subset


def create_weighted_sampler_and_train_val_test(
    all_pos_indices: list,
    all_neg_indices: list,
    train_weight: float,
    val_weight: float,
    dataset: torch.utils.data.Dataset,
    shuffle_pos_neg_indices=True,
):
    if shuffle_pos_neg_indices:
        random.shuffle(all_pos_indices)
        random.shuffle(all_neg_indices)
    else:
        pass

    num_total_pos = len(all_pos_indices)
    num_total_neg = len(all_neg_indices)

    train_end_pos = int(train_weight * num_total_pos)
    val_end_pos = train_end_pos + int(val_weight * num_total_pos) + 1

    train_end_neg = int(train_weight * num_total_neg)
    val_end_neg = train_end_neg + int(val_weight * num_total_neg) + 1

    train_indices = all_pos_indices[:train_end_pos] + all_neg_indices[:train_end_neg]
    val_indices = (
        all_pos_indices[train_end_pos:val_end_pos]
        + all_neg_indices[train_end_neg:val_end_neg]
    )
    test_indices = all_pos_indices[val_end_pos:] + all_neg_indices[val_end_neg:]
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    # Calculate the ratio for positive and negative classes in the training dataset
    train_pos = train_end_pos
    train_neg = train_end_neg
    train_negative_to_positive_ratio = train_neg / train_pos
    negative_weight = 1
    log.info(
        f"train pos({train_pos}) / train neg({train_neg}) = {train_negative_to_positive_ratio}, so positives weight = {train_negative_to_positive_ratio}, negatives weight = {negative_weight} "
    )
    # Define the weights for each training sample
    train_weights = [
        (
            train_negative_to_positive_ratio  # which is > 1, to give importance to positives
            if i in all_pos_indices[:train_end_pos]
            else negative_weight
        )
        for i in train_indices
    ]

    train_sampler = MyWeightedRandomSampler(
        weights=train_weights,
        num_samples=len(train_indices),
        replacement=True,
    )

    # vars for logging:
    train_total_positives_num = train_end_pos
    val_total_positives_num = val_end_pos - train_end_pos
    test_total_positives_num = (
        num_total_pos - train_total_positives_num - val_total_positives_num
    )
    log.info(
        f"Tot: {num_total_pos+num_total_neg}, Total Pos: {num_total_pos}, Total neg: {num_total_neg},\n Train have: {train_total_positives_num} positives, val have: {val_total_positives_num} positives, test have: {test_total_positives_num} positives"
    )
    sets_new_to_original_indices = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }
    return (
        train_sampler,
        train_dataset,
        val_dataset,
        test_dataset,
        sets_new_to_original_indices,
    )
