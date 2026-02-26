# file: metrics_funcs.py

# sklearn, and metrics like mcc, f1_score
import os
import sys

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from numpy.typing import NDArray  # N dimensional array
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    multilabel_confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from tabulate import tabulate

if __name__ == "__main__":
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root_dir)

from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


# For multilabel metrics: like articles, need 1 ROC graph that
# show a line for each disease, and legend with the area.
# -- also - can make a confusion matrix NxN where N=num of diseases.
# X is predicted label, and Y is true, so we can see between which
# diseases the model is confused the most.

# Match ratio - exact acc for multilabel, good pred iff predicted the precise class


##################################################Binary classification metrics ########################################################


def metrics_to_tabular_string(metrics, include_classification_report=False):
    # Format general metrics dynamically, excluding confusion matrix and classification report.
    formatted_metrics = "\nClassification Metrics\n"
    metrics_data = [
        [metric, value]
        for metric, value in metrics.items()
        if metric not in ["confusion_matrix", "classification_report"]
    ]
    formatted_metrics += tabulate(
        metrics_data, headers=["Metric", "Value"], tablefmt="grid"
    )

    if include_classification_report:
        # Reformat and append the classification report for tabulate.
        cr_dict = metrics["classification_report"]
        # Convert nested classification report dictionary into a flat table format.
        cr_table = []
        for class_name, class_metrics in cr_dict.items():
            if isinstance(
                class_metrics, dict
            ):  # Avoid summary rows that are not dictionaries.
                row = [class_name] + list(class_metrics.values())
                cr_table.append(row)

        formatted_metrics += "\n\nClassification Report\n"
        cr_headers = ["Class"] + list(
            cr_dict["0"].keys()
        )  # Assumes '0' is present and its keys represent all metric names.
        formatted_metrics += tabulate(cr_table, headers=cr_headers, tablefmt="grid")
        formatted_metrics += "\n"
    return formatted_metrics


def extract_confusion_matrix_components(cm):
    """
    Given a confusion matrix, return a dictionary with TP, TN, FP, and FN.

    Parameters:
    cm (array-like of shape (n_classes, n_classes)): Confusion matrix

    Returns:
    dict: Dictionary with TP, TN, FP, and FN values
    """
    TN, FP, FN, TP = cm.ravel()
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN}


def calculate_metrics(y_true, logits, threshold):
    y_pred = (logits > threshold).astype(int)

    auc = roc_auc_score(y_true, logits)  # AUC considers the logits directly
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    cr = classification_report(
        y_true, y_pred, target_names=["0", "1"], output_dict=True
    )
    cm_dict = extract_confusion_matrix_components(cm)
    metrics = {
        "threshold_used": threshold,  # Add the threshold to the metrics for reference
        "auc": auc,
        "mcc": mcc,
        "accuracy": acc,
        "f1_score": f1,
        # "confusion_matrix": cm, # instead- each alone, more readable
        "TP": cm_dict["TP"],
        "TN": cm_dict["TN"],
        "FP": cm_dict["FP"],
        "FN": cm_dict["FN"],
        "classification_report": cr,
    }

    return metrics


def assert_1D(arr, name):
    """
    Assert that the input is a 1D python list or a numpy array with shape (n_samples,) or (n_samples, 1).

    Args:
    arr: The input array to check
    name: The name of the array (for error messages)
    """
    assert isinstance(arr, (list, np.ndarray)), f"{name} must be a list or numpy array"

    if isinstance(arr, np.ndarray):
        assert arr.ndim in [1, 2], f"{name} must be 1D or 2D with shape (n_samples, 1)"
        if arr.ndim == 2:
            assert arr.shape[1] == 1, f"If 2D, {name} must have shape (n_samples, 1)"


def convert_1D_to_py_list(arr):
    """
    Convert a 1D numpy array or 2D numpy array with shape (n_samples, 1) to a 1D python list.
    If the input is already a python list, return it unchanged.

    Args:
    arr: The input array to convert

    Returns:
    A 1D python list
    """
    if isinstance(arr, np.ndarray):
        return arr.ravel().tolist()
    return arr


def find_best_threshold_for_mcc(y_true, logits, step_size=0.005):
    """
    Find the best threshold to maximize the Matthews correlation coefficient (MCC).
    This function calculates MCC for each threshold and identifies the median of the thresholds
    that achieve the highest MCC. This method is chosen because:
    A. With small test sets, there could be multiple thresholds yielding the same optimal MCC,
       hence taking the median helps in selecting a more robust threshold.
    B. In cases where class logits are extremely separated (e.g., positives > 0.9 and negatives < 0.1),
       a simple max or min could lead to edge thresholds like 0.1 or 0.9. Using the median of optimal
       thresholds(that are all thresholds between 0.1 and 0.9)
       aims to find a more central and potentially more generalizable threshold.

    Args:
        y_true (array-like): True binary labels.
        logits (array-like): Predicted logit values from the model.
        step_size (float): The increment between tested thresholds.

    Returns:
        float: The median threshold among those that provide the maximum MCC,
                and the maximum MCC value achieved.
    """
    # py list allowed, or numpy array with shape (n_samples,) or (n_samples, 1)
    assert_1D(y_true, "y_true")
    assert_1D(logits, "logits")

    # Convert to 1D python lists to ensure consistency in this function
    y_true = convert_1D_to_py_list(y_true)
    logits = convert_1D_to_py_list(logits)

    assert len(y_true) == len(logits), "y_true and logits must have the same length"
    # From now on, we can treat y_true and logits as 1D python lists with the same length
    thresholds = np.arange(0.0, 1.0 + step_size, step_size)
    num_thresholds_checked = len(thresholds)
    mcc_scores = [  # list of (threshold, mcc_using_thresh) tuples
        (threshold, matthews_corrcoef(y_true, (logits > threshold).astype(int)))
        for threshold in thresholds
    ]

    # Finding maximum MCC and extracting corresponding thresholds
    max_mcc = max([mcc for _, mcc in mcc_scores])
    optimal_thresholds = [thresh for thresh, mcc in mcc_scores if mcc == max_mcc]

    # Logging info
    # log.info(
    #     f"There are {len(optimal_thresholds)}/{num_thresholds_checked} optimal thresholds that give optimal={max_mcc} MCC, they are: {optimal_thresholds}"
    # )

    # Calculating median of the optimal thresholds
    median_optimal_thresh = np.median(optimal_thresholds)
    log.info(
        f"Returning the median of the optimal thresholds: {median_optimal_thresh} that gives MCC={max_mcc}"
    )

    # return median_optimal_thresh, max_mcc, optimal_thresholds
    return {
        "selected_optimal_threshold": median_optimal_thresh,
        "max_mcc": max_mcc,
        "optimal_thresholds": optimal_thresholds,
    }


def save_roc_curve(title, figure_path, y_true, logits):
    # if dir not exists, create it
    if not os.path.exists(os.path.dirname(figure_path)):
        os.makedirs(os.path.dirname(figure_path))
    # Calculate ROC curve and ROC area, read: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html
    fpr, tpr, thresholds = roc_curve(y_true, logits)
    roc_auc = auc(fpr, tpr)

    # Plotting the ROC curve
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, color="orange", lw=2, label=f"ROC curve")
    plt.plot([0, 1], [0, 1], color="grey", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.title(f"{title} (AUC = {roc_auc:.4f})", fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.tight_layout()

    # Saving the plot
    plt.savefig(figure_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()


################################################ multilabel metrics ########################################################
def metrics_to_tabular_string_multilabel(
    multilabel_metrics,
    per_class_metrics,
):
    formatted_metrics = "\nMultilabel Classification Metrics\n"
    metrics_data = [
        [metric, value]
        for metric, value in multilabel_metrics.items()
        if metric
        not in [
            # "thresholds_used",  # list so I think need to make it a string if want to show it.
            "confusion_matrix",
            "classification_report",
            "cm_normalized_for_flat_labels",
            # "multilabel_cm",
        ]
    ]
    # print("metrics_data", metrics_data)
    formatted_metrics += tabulate(
        metrics_data, headers=["Metric", "Value"], tablefmt="grid"
    )
    for class_name, class_metrics in per_class_metrics.items():
        formatted_metrics += f"\n\nMetrics for {class_name}\n"
        # use the binary metrics to tabular string:
        formatted_metrics += metrics_to_tabular_string(class_metrics)

    return formatted_metrics


def get_normalized_cm(cm):
    """Normalizes a confusion matrix by row."""
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = cm.astype("float") / row_sums
    return cm_normalized


def calculate_metrics_multilabel(
    y_true: NDArray[np.int_],
    logits: NDArray[np.float_],
    thresholds: list[float],
    sorted_mapped_labels_to_classify_list: list[str],
):
    """
    Calculate multilabel classification metrics.

    Args:
        y_true (np.array): Binary ground truth labels. Shape (n_samples, n_classes).
        logits (np.array): Predicted probabilities(logits). Shape (n_samples, n_classes).
        thresholds (python list): Classification thresholds for each class. Length n_classes.
        sorted_mapped_labels_to_classify_list (python list): Ordered list of class labels. Length n_classes.

    Returns:
        dict: Contains 'multilabel_metrics' and 'per_class_metrics'.
    """
    assert (
        len(thresholds) == logits.shape[1]
    ), "The number of thresholds must match the number of classes."
    y_pred = np.zeros_like(logits)
    for i, threshold in enumerate(thresholds):
        # for each class i, calculate the y_pred of all samples using the threshold for this class
        y_pred[:, i] = (logits[:, i] > threshold).astype(int)

    # Overall metrics
    flattened_y_true = y_true.flatten()
    flattened_y_pred = y_pred.flatten()

    # average macro will calculate metrics for each label, and then average them.
    auc = roc_auc_score(y_true, logits, average="macro")
    acc = accuracy_score(flattened_y_true, flattened_y_pred)
    f1 = f1_score(flattened_y_true, flattened_y_pred, average="macro")
    cm_for_flat_labels = confusion_matrix(flattened_y_true, flattened_y_pred)
    cm_for_flat_labels_dict = extract_confusion_matrix_components(cm_for_flat_labels)
    cm_normalized_for_flat_labels = get_normalized_cm(cm_for_flat_labels)
    # if was multiclass problem-we could show 1 conf matrix and the confusion between classes, but multilabel so must cm for each class.
    # multilabel_cm = multilabel_confusion_matrix(y_true, y_pred) # just cm for every class

    mcc = matthews_corrcoef(flattened_y_true, flattened_y_pred)
    cr = classification_report(flattened_y_true, flattened_y_pred, output_dict=True)

    multilabel_metrics = {
        "thresholds_used": thresholds,
        "auc": auc,
        "mcc": mcc,
        "accuracy": acc,
        "f1_score": f1,
        # "confusion_matrix": cm,
        "TP": cm_for_flat_labels_dict["TP"],
        "TN": cm_for_flat_labels_dict["TN"],
        "FP": cm_for_flat_labels_dict["FP"],
        "FN": cm_for_flat_labels_dict["FN"],
        "cm_normalized_for_flat_labels": cm_normalized_for_flat_labels,
        # "multilabel_cm": multilabel_cm,
        "classification_report": cr,
    }

    # Per class metrics using binary function calculate_metrics
    per_class_metrics = {}
    for i, label in enumerate(sorted_mapped_labels_to_classify_list):
        class_y_true = y_true[:, i]
        class_logits = logits[:, i]
        class_threshold = thresholds[i]
        per_class_metrics[label] = calculate_metrics(
            class_y_true,
            class_logits,
            class_threshold,
        )
    # print(f"per_class_metrics: {per_class_metrics}")
    return {
        "multilabel_metrics": multilabel_metrics,
        "per_class_metrics": per_class_metrics,
    }


def find_best_thresholds_for_mcc_multilabel(y_true, logits, step_size=0.005):
    # If want to calculate the best threshold when allowed only 1 threshold for all classes:
    # return find_best_threshold_for_mcc(y_true.flatten(), logits.flatten(), step_size)

    # If want to calculate the best threshold for each class separately:
    best_thresholds = []
    num_classes = logits.shape[1]
    log.info(f"Calculating best threshold for each of the {num_classes} classes:")
    for i in range(num_classes):
        class_y_true = y_true[:, i]
        class_logits = logits[:, i]
        # print(
        #     f"shape of class_y_true: {class_y_true.shape}, shape of class_logits: {class_logits.shape}"
        # )
        best_threshold = find_best_threshold_for_mcc(
            class_y_true, class_logits, step_size
        )["selected_optimal_threshold"]
        log.info(f"Best threshold for class {i}: {best_threshold}")
        best_thresholds.append(best_threshold)

    return best_thresholds


def save_roc_curve_multilabel(
    title, figure_path, y_true, logits, sorted_mapped_labels_to_classify_list
):
    if not os.path.exists(os.path.dirname(figure_path)):
        os.makedirs(os.path.dirname(figure_path))
    plt.figure(figsize=(10, 8))
    colors = plt.cm.viridis(
        np.linspace(0, 1, len(sorted_mapped_labels_to_classify_list))
    )
    for i, label, color in zip(
        range(len(sorted_mapped_labels_to_classify_list)),
        sorted_mapped_labels_to_classify_list,
        colors,
    ):
        fpr, tpr, _ = roc_curve(y_true[:, i], logits[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{title}")
    plt.grid(True)
    plt.legend(loc="lower right")
    plt.savefig(figure_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_per_class_scalar_metrics(
    title,
    figure_path,
    per_class_metrics,
    metrics_names,
    fmt=".2f",
    figsize=(12, 6),  # enlarge if many classes
    format="bars",  # or heatmap for matrix heatmap
):
    labels = list(per_class_metrics.keys())
    data = np.array(
        [
            [metrics[name] for name in metrics_names]
            for metrics in per_class_metrics.values()
        ]
    )

    fig, ax = plt.subplots(figsize=figsize)

    if format == "heatmap":
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap="RdBu",
            ax=ax,
            cbar=True,
            xticklabels=metrics_names,
            yticklabels=labels,
            linewidths=0.5,
            linecolor="black",
        )
        plt.ylabel("Class")
        plt.xlabel("Metrics")
    elif format == "bars":
        x = np.arange(len(labels))
        width = 0.8 / len(metrics_names)

        for i, metric in enumerate(metrics_names):
            values = data[:, i]
            ax.bar(x + i * width, values, width, label=metric)

        ax.set_xlabel("Class")
        ax.set_ylabel("Metric Value")
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.set_xticks(x + width * (len(metrics_names) - 1) / 2)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()
    else:
        raise ValueError("Invalid format. Choose 'heatmap' or 'bars'.")

    plt.title(title)
    plt.tight_layout()

    if not os.path.exists(os.path.dirname(figure_path)):
        os.makedirs(os.path.dirname(figure_path))
    plt.savefig(figure_path, format="png", dpi=300)
    plt.close()


def plot_per_class_cm(title, figure_path, per_class_metrics, format="heatmap"):
    plot_per_class_scalar_metrics(
        title,
        figure_path,
        per_class_metrics,
        ["TP", "TN", "FP", "FN"],
        fmt="d",
        format=format,
    )
