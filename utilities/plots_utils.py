import os
import shutil
import statistics
import sys
from typing import List

import numpy as np
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d

if __name__ == "__main__":
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root_dir)

import utilities.utils_classes as utils_classes
import utilities.utils_funcs as utils_funcs
from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


# Can use to plot test_losses etc
def plot_list(
    list_to_plot: List[float],
    title: str,
    x_label: str,
    y_label: str,
    save_path: str,
):
    """
    Plots a list of values.
    """
    # Ensure the directory exists
    utils_funcs.ensure_dir_exists(os.path.dirname(save_path))

    # Set the aesthetic style of the plots
    sns.set(style="whitegrid")

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(list_to_plot, marker="o", linestyle="-", color="b")
    plt.title(title, fontsize=16, weight="bold")
    plt.xlabel(x_label, fontsize=14)
    plt.ylabel(y_label, fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)

    # Save the plot
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_epoch_batch_losses(
    train_losses: List[float],
    val_losses: List[float],
    title: str,
    save_path: str,
):
    """
    Plots the train and val losses for each batch.
    """
    utils_funcs.ensure_dir_exists(os.path.dirname(save_path))
    plt.figure()
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.title(title)
    plt.xlabel("Batch Index")
    plt.ylabel("Mean Loss")
    plt.legend()
    plt.grid()
    plt.savefig(save_path)
    plt.close()


def plot_all_epochs_losses(loss_history, title, save_path):
    """
    Plots the train and val losses for each epoch, ensuring both start at each epoch's vertical line.
    """
    title += f" - Vertical lines seperate epochs"
    utils_funcs.ensure_dir_exists(os.path.dirname(save_path))
    all_train_losses = []
    all_val_losses = []
    epoch_changes = []
    current_index = 0

    for epoch in sorted(loss_history.train_loss.keys()):
        # to avoid KeyError(EpochStopped and then finalize training) so break if loss_history.train_loss[epoch] raise KeyError:
        try:
            loss_history.train_loss[epoch]
            loss_history.val_loss[epoch]  # can be trained but not validated
        except KeyError:
            break
        train_epoch_losses = loss_history.train_loss[epoch]
        val_epoch_losses = loss_history.val_loss[epoch]

        max_length = max(len(train_epoch_losses), len(val_epoch_losses))
        train_epoch_losses.extend([np.nan] * (max_length - len(train_epoch_losses)))
        val_epoch_losses.extend([np.nan] * (max_length - len(val_epoch_losses)))

        all_train_losses.extend(train_epoch_losses)
        all_val_losses.extend(val_epoch_losses)
        current_index += max_length
        epoch_changes.append(current_index - 1)

    # Apply Gaussian filter for smoothing
    smoothed_train_losses = gaussian_filter1d(
        [loss for loss in all_train_losses if not np.isnan(loss)], sigma=2
    )

    plt.figure(figsize=(12, 8))
    plt.plot(all_train_losses, label="Train batch mean loss", color="blue", alpha=0.6)
    plt.plot(all_val_losses, label="Val batch mean loss", color="red", alpha=0.6)
    plt.plot(
        range(len(smoothed_train_losses)),
        smoothed_train_losses,
        label="Train Trend",
        color="green",
        linestyle="--",
        linewidth=2,
    )

    for change, epoch in zip(epoch_changes, sorted(loss_history.train_loss.keys())):
        plt.axvline(x=change, color="purple", linestyle="--")
        val_avg = np.nanmean(loss_history.val_loss[epoch])
        plt.hlines(
            val_avg,
            change - len(loss_history.val_loss[epoch]),
            change,
            colors="red",
            linestyles="dotted",
            label=(
                "Val Avg" if epoch == sorted(loss_history.train_loss.keys())[0] else ""
            ),
        )

    plt.title(title)
    plt.xlabel("Batch Index")
    plt.ylabel("Mean Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix_progress(
    tp_values: List[float],
    tn_values: List[float],
    fp_values: List[float],
    fn_values: List[float],
    title: str,
    x_label: str,
    y_label: str,
    save_path: str,
):
    utils_funcs.ensure_dir_exists(os.path.dirname(save_path))
    plt.figure(figsize=(10, 6))

    plt.plot(
        tp_values,
        label="True Positives (TP)",
        color="blue",
        marker="o",
        linestyle="-",
        linewidth=2,
    )
    plt.plot(
        tn_values,
        label="True Negatives (TN)",
        color="green",
        marker="s",
        linestyle="-",
        linewidth=2,
    )
    plt.plot(
        fp_values,
        label="False Positives (FP)",
        color="red",
        marker="^",
        linestyle="--",
        linewidth=2,
    )
    plt.plot(
        fn_values,
        label="False Negatives (FN)",
        color="orange",
        marker="x",
        linestyle="--",
        linewidth=2,
    )

    plt.title(title, fontsize=16)
    plt.xlabel(x_label, fontsize=14)
    plt.ylabel(y_label, fontsize=14)
    plt.legend(loc="best", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_mean_losses(figure_path, loss_history):
    if not os.path.exists(os.path.dirname(figure_path)):
        os.makedirs(os.path.dirname(figure_path))
    mean_val_losses = loss_history.get_losses_by_epoch(
        loss_history.val_loss, return_with_epoch=True
    )
    mean_train_losses = loss_history.get_losses_by_epoch(
        loss_history.train_loss, return_with_epoch=True
    )
    mean_test_loss = loss_history.get_mean_test_loss()

    # val_epochs = [epoch for epoch, _ in mean_val_losses]
    # val_losses = [mean_loss for _, mean_loss in mean_val_losses]
    # iterate items:
    val_epochs = []
    val_losses = []
    for epoch_idx, mean_loss in mean_val_losses:
        val_epochs.append(epoch_idx)
        val_losses.append(mean_loss)

    train_epochs = []
    train_losses = []
    for epoch_idx, mean_loss in mean_train_losses:
        train_epochs.append(epoch_idx)
        train_losses.append(mean_loss)

    plt.figure(figsize=(10, 6))
    plt.plot(val_epochs, val_losses, marker="o", label="Mean Val Loss")
    plt.plot(train_epochs, train_losses, marker="o", label="Mean Train Loss")

    # for i in range(1, len(val_losses)):
    #     if val_losses[i] < val_losses[i - 1]:
    #         plt.plot(val_epochs[i], val_losses[i], "ro")  # Red marker for decrease
    #         plt.text(
    #             val_epochs[i],
    #             val_losses[i],
    #             f"{val_losses[i]:.2f}",
    #             color="red",
    #             weight="bold",
    #         )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(
        f"Mean Val and Train Loss per Epoch. Mean Test Loss: {mean_test_loss:.2f}"
        if mean_test_loss is not None
        else "Mean Validation and Training Loss per Epoch"
    )
    plt.legend()
    plt.grid(True)
    plt.savefig(figure_path)
    plt.close()


############################### Tests ###############################
def test_plot_mean_losses():
    cp_path = "./tests/test_plot_mean_losses.png"
    loss_history = utils_classes.LossHistory()
    # epoch 0:
    loss_history.add_train_loss(0, 10)  # 0
    loss_history.add_train_loss(0, 9.5)  # 1
    loss_history.add_train_loss(0, 8)  # 2
    loss_history.add_train_loss(0, 7)  # 3

    loss_history.add_val_loss(0, 12)  # 0
    loss_history.add_val_loss(0, 13)  # 1

    # epoch 1:
    loss_history.add_train_loss(1, 6)  # 4
    loss_history.add_train_loss(1, 5)  # 5
    loss_history.add_train_loss(1, 5.2)  # 6
    loss_history.add_train_loss(1, 4.8)  # 7

    loss_history.add_val_loss(1, 11)  # 4
    loss_history.add_val_loss(1, 10)  # 5

    # epoch 2:
    loss_history.add_train_loss(2, 4)
    loss_history.add_train_loss(2, 3)
    loss_history.add_train_loss(2, 2.5)
    loss_history.add_train_loss(2, 2)

    loss_history.add_val_loss(2, 9)
    loss_history.add_val_loss(2, 8)

    plot_mean_losses(cp_path, loss_history)


def test_plot_list():
    cp_path = "./tests/test_plot_list.png"
    list_to_plot = [0.1, 0.2, 3, -2, 0.4, 0.5]
    plot_list(list_to_plot, "Test Plot List", "X-Axis", "Y-Axis", cp_path)
    assert os.path.isfile(cp_path)
    print(f"Plot saved at {cp_path}")


def test_plot_epoch_batch_losses():
    cp_path = "./tests/test_plot_epoch_batch_losses.png"
    train_losses = [0.8, 0.6, 0.2, 0.001, 0.00004]
    val_losses = [0.15, 0.13, 0.18]
    plot_epoch_batch_losses(train_losses, val_losses, "Epoch Batch Losses", cp_path)
    assert os.path.isfile(cp_path)
    print(f"Plot saved at {cp_path}")


def test_plot_all_epochs_losses():
    cp_path = "./tests/test_plot_all_epochs_losses.png"
    loss_history = utils_classes.LossHistory()
    # epoch 0:
    loss_history.add_train_loss(0, 10)  # 0
    loss_history.add_train_loss(0, 9.5)  # 1
    loss_history.add_train_loss(0, 8)  # 2
    loss_history.add_train_loss(0, 7)  # 3

    loss_history.add_val_loss(0, 12)  # 0
    loss_history.add_val_loss(0, 13)  # 1

    # epoch 1:
    loss_history.add_train_loss(1, 6)  # 4
    loss_history.add_train_loss(1, 5)  # 5
    loss_history.add_train_loss(1, 5.2)  # 6
    loss_history.add_train_loss(1, 4.8)  # 7

    loss_history.add_val_loss(1, 11)  # 4
    loss_history.add_val_loss(1, 10)  # 5

    # epoch 2:
    loss_history.add_train_loss(2, 4)
    loss_history.add_train_loss(2, 3)
    loss_history.add_train_loss(2, 2.5)
    loss_history.add_train_loss(2, 2)

    loss_history.add_val_loss(2, 9)
    loss_history.add_val_loss(2, 8)

    plot_all_epochs_losses(loss_history, "All Epochs Losses", cp_path)
    assert os.path.isfile(cp_path)
    print(f"Plot saved at {cp_path}")


def test_plot_confusion_matrix_progress():
    cp_path = "./tests/test_plot_confusion_matrix_progress.png"
    tp_values = [0, 1, 2, 3, 4, 5]
    tn_values = [3, 5, 2, 1, 0, 0]
    fp_values = [5, 4, 3, 2, 1, 0]
    fn_values = [10, 12, 6, 9, 8, 7]
    plot_confusion_matrix_progress(
        tp_values,
        tn_values,
        fp_values,
        fn_values,
        "Confusion Matrix Progress",
        "X-Axis",
        "Y-Axis",
        cp_path,
    )
    assert os.path.isfile(cp_path)
    print(f"Plot saved at {cp_path}")


if __name__ == "__main__":
    # test_plot_list()
    # test_plot_epoch_batch_losses()
    # test_plot_all_epochs_losses()
    # test_plot_confusion_matrix_progress()
    test_plot_mean_losses()
    print("All tests passed!")
