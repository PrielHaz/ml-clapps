import getpass
import os
import pickle
import sys
from copy import deepcopy
from typing import Dict, List, Tuple

import nbformat
import torch
from nbconvert import PythonExporter

if __name__ == "__main__":
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root_dir)

from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


def print_class_count(class_count: list[tuple[str, int]]) -> None:
    print("Class Count (sorted by positives):")
    for cls, count in class_count:
        print(f"Class: {cls:<25} | Positives: {count:>3}")


def filter_by_exclude_labels(
    unmapped_labels_set: set, class_count: list[tuple[str, int]], exclude_labels: set
) -> tuple[set, list[tuple[str, int]]]:
    """
    Filters out labels in exclude_labels from both the label set and class statistics.

    Args:
        unmapped_labels_set (set): Set of all labels.
        class_count (list[tuple[str, int]]): List of tuples (label, positives).
        exclude_labels (set): Set of labels to exclude.

    Returns:
        tuple: A tuple containing:
            - set: Filtered label set.
            - list[tuple[str, int]]: Filtered class statistics.
    """
    filtered_labels_set = unmapped_labels_set - exclude_labels
    filtered_class_count = [
        (cls, count) for cls, count in class_count if cls not in exclude_labels
    ]
    return filtered_labels_set, filtered_class_count


def filter_by_minimum_positives(
    class_count: list[tuple[str, int]], min_positives: int
) -> tuple[set, list[tuple[str, int]]]:
    """
    Filters out labels with positives below the minimum threshold.

    Args:
        class_count (list[tuple[str, int]]): List of tuples (label, positives).
        min_positives (int): Minimum number of positives required to keep a label.

    Returns:
        tuple: A tuple containing:
            - set: Filtered label set.
            - list[tuple[str, int]]: Filtered class statistics.
    """
    filtered_class_count = [
        (cls, count) for cls, count in class_count if count >= min_positives
    ]
    filtered_labels_set = {cls for cls, _ in filtered_class_count}
    return filtered_labels_set, filtered_class_count


def save_sampler_data(
    exp_dir, train_sampler, properties_to_save_if_exist, labels_statistics
):

    # Create the sampler directory
    sampler_dir = os.path.join(exp_dir, "sampler")
    os.makedirs(sampler_dir, exist_ok=True)

    # Prepare the data to save
    data = {"sampler_name": train_sampler.__class__.__name__}

    for prop in properties_to_save_if_exist:
        if hasattr(train_sampler, prop):
            log.info(f"Saving {prop} for {data['sampler_name']}")
            data[prop] = getattr(train_sampler, prop)
        else:
            log.info(f"{prop} not found in {data['sampler_name']}")

    # Save as text file
    with open(os.path.join(sampler_dir, "sampler.txt"), "w") as f:
        for key, value in data.items():
            f.write(f"{key}: {value}\n")

    # Save as pickle
    with open(os.path.join(sampler_dir, "sampler.pkl"), "wb") as f:
        pickle.dump(data, f)

    # Save the labels statistics
    with open(os.path.join(sampler_dir, "labels_statistics.pkl"), "wb") as f:
        pickle.dump(labels_statistics, f)


def create_experiment_dir(base_dir_path, exp_num):
    experiment_dir = os.path.join(base_dir_path, f"exp_{exp_num}")
    if os.path.exists(experiment_dir):
        log.error(
            "Experiment dir already exists. prone to errors, each run should have another exp dir."
        )
        log.error(
            "To deal with preemptions-experiment can load CP from another exp dir and continue training. Exiting..."
        )
        sys.exit(1)

    # Create directory, ensure it does not exist again
    os.makedirs(experiment_dir, exist_ok=False)
    return experiment_dir


def convert_ipynb_to_py(ipynb_path):
    # Load the notebook
    with open(ipynb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Create a Python exporter that includes only code cells
    exporter = PythonExporter()
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    exporter.exclude_output = True

    # Convert the notebook to Python code
    (body, _) = exporter.from_notebook_node(nb)

    # Write the Python code to a new file with the same name but .py extension
    py_path = ipynb_path.rsplit(".", 1)[0] + ".py"
    with open(py_path, "w", encoding="utf-8") as f:
        f.write(body)


def is_dir_empty(directory_path):
    return len(os.listdir(directory_path)) == 0


def record_run(records_dir, model_name, exp_num, exp_info):
    # Pad the experiment number with zeros to be 6 digits
    exp_num_padded = str(exp_num).zfill(6)
    # Create the directory name
    exp_info_file = os.path.join(
        records_dir, f"exp_{exp_num_padded}_model_{model_name}.txt"
    )

    # Ensure the directory exists
    os.makedirs(records_dir, exist_ok=True)

    # Write the experiment info to the file
    with open(exp_info_file, "w") as file:
        file.write(exp_info)


def ensure_dir_exists(path: str):
    """
    Ensures that the directory for the given path exists.
    """
    if not os.path.exists(path):
        log.info(f"Creating directory: {path}")
        os.makedirs(path)


def is_in_notebook():
    try:
        from IPython import get_ipython

        if "IPKernelApp" not in get_ipython().config:  # Kernel not running
            return False
    except (ImportError, AttributeError):
        return False
    return True


def delete_files_with_ending(directory, ending):
    for filename in os.listdir(directory):
        if filename.endswith(ending):
            os.remove(os.path.join(directory, filename))


def get_current_user():
    """
    Returns the username of the current user.
    """
    return getpass.getuser()


# file path will be abs path to this dir then "exp_counter.txt"):
def get_next_experiment_number(
    file_path=f"{os.path.dirname(os.path.abspath(__file__))}/exp_counter.txt",
):
    """
    Returns the next experiment number to be used. Increments the number in the file by 1.
    """
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            exp_num = int(f.read().strip()) + 1
    else:
        exp_num = 1

    with open(file_path, "w") as f:
        f.write(str(exp_num))

    return exp_num


if __name__ == "__main__":
    print(get_current_user())
    # print(is_dir_empty("./a"))
