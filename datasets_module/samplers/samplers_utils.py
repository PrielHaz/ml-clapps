from copy import deepcopy
from typing import Dict, List, Set

import numpy as np


def get_sets_labels_counts(labels_statistics, set_names_to_indices):
    set_label_counts = {}

    for set_name, indices in set_names_to_indices.items():
        label_counts = {}
        for label_info in labels_statistics:
            label_name = label_info["mapped_label"]
            positive_indices = label_info["positive_indices"]
            count = sum(1 for i in indices if i in positive_indices)
            label_counts[label_name] = count
        set_label_counts[set_name] = label_counts

    return set_label_counts


def get_indices_set_without_any_label(
    labels_statistics: List[Dict], original_ds_len: int
) -> Set[int]:
    """
    Returns a set of indices that do not have any label in the labels statistics.
    """
    original_indices_set_without_any_label = set(range(original_ds_len))
    for label_stat in labels_statistics:
        original_indices_set_without_any_label -= set(label_stat["positive_indices"])
    return original_indices_set_without_any_label


def remove_index_from_label_statistics(
    index: int, labels_statistics: List[Dict]
) -> None:
    """
    Removes the given index from the positive_indices of all label statistics.
    """
    for stat in labels_statistics:
        if index in stat["positive_indices"]:
            stat["positive_indices"].remove(index)
            stat["Trues_in_ds"] -= 1


def get_sub_labels_statistics(
    indices_to_keep: List[int], labels_statistics: List[Dict], inplace=False
) -> List[Dict]:
    """
    Returns a deepcopy of the labels statistics with only the indices that are in the indices_to_keep.
    """
    if not inplace:
        sub_labels_statistics = deepcopy(labels_statistics)
    else:
        sub_labels_statistics = labels_statistics
    for stat in sub_labels_statistics:
        stat["positive_indices"] = [
            index for index in stat["positive_indices"] if index in indices_to_keep
        ]
        stat["Trues_in_ds"] = len(stat["positive_indices"])
    return sub_labels_statistics


def map_labels_statistics_indices_to_new_indices(
    labels_statistics: List[Dict], indices_mapping_new_to_old: List[int], inplace=False
) -> List[Dict]:
    """
    Maps each inex in labels statistics to the index it appear in indices_mapping_new_to_old
    cause that's the new index in the new dataset.
    """
    if not inplace:
        labels_statistics = deepcopy(labels_statistics)
    for stat in labels_statistics:
        stat["positive_indices"] = [
            indices_mapping_new_to_old.index(index)
            for index in stat["positive_indices"]
        ]
    return labels_statistics


def calc_index_to_labels(labels_statistics):
    """Create a mapping from index to a set of label names."""
    index_to_labels = {}
    for stat in labels_statistics:
        for idx in stat["positive_indices"]:
            if idx not in index_to_labels:
                index_to_labels[idx] = set()
            index_to_labels[idx].add(stat["mapped_label"])
    return index_to_labels


def get_original_ds_indices(
    indices_returned_from_sampler: List[int], new_to_original_mapping: List[int]
) -> List[int]:
    """Get the original indices from the indices returned by the sampler.

    Args:
        indices_returned_from_sampler (List[int]): The indices returned by the sampler.
        new_to_original_mapping (List[int]): The mapping from the new indices to the original indices.

    Returns:
        List[int]: The original indices sorted.
    """
    return sorted(
        [new_to_original_mapping[idx] for idx in indices_returned_from_sampler]
    )


def project_to_simplex(v, z=1.0):
    """
    Projection onto the probability simplex.
    Reference: Duchi et al. (2008).
    Efficient projections onto the l1-ball for learning in high dimensions.
    """
    v_array = np.array(v)
    n_features = v_array.shape[0]

    # Step 1: Sort v in descending order
    u = np.sort(v_array)[::-1]

    # Step 2: Compute cumulative sum
    cssv = np.cumsum(u)

    # Step 3: Find rho (the number of positive components)
    ind = np.arange(1, n_features + 1)
    cond = u - (cssv - z) / ind > 0
    # Find the largest index where condition is true.
    # If no condition is true, rho will be empty, handle that if necessary,
    # but for simplex projection of a real vector, it should exist.
    rho_indices = ind[cond]
    if rho_indices.size > 0:
        rho = rho_indices[-1]
    else:
        rho = n_features  # Fallback, though theoretically shouldn't happen for valid inputs

    # Step 4: Compute the threshold theta
    theta = (cssv[rho - 1] - z) / rho

    # Step 5: Project and return
    return np.maximum(v_array - theta, 0)
