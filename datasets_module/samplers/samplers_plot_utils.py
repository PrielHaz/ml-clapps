import os
import sys

if __name__ == "__main__":
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )


from collections import Counter

import numpy as np
from matplotlib import pyplot as plt

import datasets_module.samplers.samplers_utils as samplers_utils


def plot_p_vector(p, gamma, var_p, save_dir=None, title=None):
    plt.figure(figsize=(12, 6))
    x = np.arange(len(p))
    plt.bar(x, p)
    if title is None:
        title = f"P Vector (γ={gamma:.2e}, Σp={p.sum():.2f}, Var(p)={var_p:.2e})"
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Index")
    plt.ylabel("P value")
    plt.yscale("linear")
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, f"p_vector_gamma_{gamma}.png"), dpi=300)
    else:
        plt.show()
    plt.close()


def plot_d_vector(d, gamma, sorted_labels, save_dir=None, title=None):
    if title is None:
        title = f"Classes Probability to be Sampled (γ={gamma:.2e})"
    plt.figure(figsize=(14, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(d)))
    plt.bar(sorted_labels, d, color=colors)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("Class", fontsize=12)
    plt.ylabel("Probability of Class Being Sampled", fontsize=12)

    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    if save_dir:
        plt.savefig(
            os.path.join(save_dir, f"classes_prob_to_be_sampled_gamma_{gamma}.png"),
            dpi=300,
        )
    else:
        plt.show()
    plt.close()


def plot_weight_vector(weight_vector, sorted_labels, save_dir=None):
    if weight_vector is None:
        print("Weight vector is None. Nothing to plot.")
        return

    plt.figure(figsize=(14, 8))
    num_classes = len(sorted_labels)
    colors = plt.cm.viridis(np.linspace(0, 1, num_classes))
    plt.bar(sorted_labels, weight_vector, color=colors)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("Class", fontsize=12)
    plt.ylabel("Weight", fontsize=12)
    title = "Weight Vector"
    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()

    if save_dir is None:
        plt.show()
    else:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, "weight_vector.png"), dpi=300)
        plt.close()
        print(f"Weight vector plot saved in: {save_dir}")


def plot_sets_labels_counts(set_label_counts, title, figure_path=None, figsize=(12, 8)):
    """
    Takes dict with keys=sets names, values=dict with keys=labels, values=counts
    and plots a bar chart showing the counts of each label in each set.
    """
    labels = list(set_label_counts[next(iter(set_label_counts))].keys())
    sets = list(set_label_counts.keys())

    num_sets = len(sets)
    num_labels = len(labels)

    data = np.zeros((num_labels, num_sets))
    for i, label in enumerate(labels):
        for j, set_name in enumerate(sets):
            data[i, j] = set_label_counts[set_name][label]

    x = np.arange(num_sets)
    width = 0.8 / num_labels  # Width of each bar

    fig, ax = plt.subplots(figsize=figsize)

    for i, label in enumerate(labels):
        ax.bar(x + i * width, data[i], width, label=label)

    ax.set_xlabel("Sets")
    ax.set_ylabel("Counts")
    ax.set_title(title)
    ax.set_xticks(x + width * (num_labels - 1) / 2)
    ax.set_xticklabels(sets)
    ax.legend()
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--")
    plt.tight_layout()

    if figure_path:
        plt.savefig(figure_path)
    else:
        plt.show()
    plt.close()


def plot_labels_distribution(
    title,
    labels_statistics,
    # to specify indices that the labels distribution will counted according to them
    original_ds_indices_loaded=None,
    figure_path=None,
    xlabel="Classes Names",
    ylabel=None,
):
    # Ensure the directory for the figure exists if a path is provided
    if figure_path:
        directory = os.path.dirname(figure_path)
        os.makedirs(directory, exist_ok=True)
    if ylabel is None:
        if original_ds_indices_loaded is None:
            ylabel = "Dataset labels count"
        else:
            ylabel = "Epoch Occurrence Count"
    # Calculate labels count based on original_ds_indices_loaded if provided
    if original_ds_indices_loaded is not None:
        index_to_labels = samplers_utils.calc_index_to_labels(labels_statistics)
        # print(f"index to labels: {index_to_labels}")
        labels_count = Counter()
        for index in original_ds_indices_loaded:
            # print(f"look at the loaded index: {index}")
            if index not in index_to_labels:
                continue
            for label in index_to_labels[index]:
                labels_count[label] += 1
                # print(
                #     f"Label: {label} is in loaded index: {index} so {label} count is {labels_count[label]}"
                # )
        labels = list(labels_count.keys())
        counts = list(labels_count.values())
        # print(f"labels: {labels}")
        # print(f"counts: {counts}")
    else:
        # Use static counts from labels_statistics
        labels = [d["mapped_label"] for d in labels_statistics]
        counts = [d["Trues_in_ds"] for d in labels_statistics]
    # Plotting the histogram for label distribution
    plt.figure(figsize=(14, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(labels)))  # Add this line

    # Create a list of tuples where each tuple contains (label, count)
    label_count_pairs = list(zip(labels, counts))

    # Sort the list of tuples based on the labels (first element of each tuple)
    sorted_pairs = sorted(label_count_pairs, key=lambda x: x[0])

    # Unpack the sorted pairs back into separate lists
    sorted_labels = []
    counts_for_sorted_labels = []
    for label, count in sorted_pairs:
        sorted_labels.append(label)
        counts_for_sorted_labels.append(count)

    plt.bar(sorted_labels, counts_for_sorted_labels, color=colors)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    if figure_path is not None:
        plt.savefig(figure_path)
    else:
        plt.show()
    plt.close()
    # Plot the sorted labels distribution if figure_path is provided
    if figure_path is not None:
        sorted_figure_path = figure_path.replace(".png", "_sorted.png")
        sorted_counts_for_sorted_labels = sorted(counts_for_sorted_labels)
        sorted_labels_by_counts = [
            label for _, label in sorted(zip(counts_for_sorted_labels, sorted_labels))
        ]

        plt.figure(figsize=(14, 8))
        plt.bar(sorted_labels_by_counts, sorted_counts_for_sorted_labels, color=colors)
        plt.xticks(rotation=45, ha="right", fontsize=10)
        plt.yticks(fontsize=10)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.title(f"{title} (Sorted by Frequency)", fontsize=14, fontweight="bold")
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(sorted_figure_path)
        plt.close()


def plot_indices_distribution(
    original_ds_indices_loaded,
    train_original_ds_indices,
    ds_len,
    figure_path=None,
    title="dataset indices occurrence in epoch",
    figsize=(30, 6),  # make wider if don't see each index bar
):
    if figure_path is not None:
        # Ensure the directory for the figure exists
        directory = os.path.dirname(figure_path)
        os.makedirs(directory, exist_ok=True)

    # Prepare data for the histogram
    index_counts = Counter(original_ds_indices_loaded)
    indices = list(range(ds_len))
    frequencies = [
        index_counts[i] if i in train_original_ds_indices else -0.2 for i in indices
    ]

    # Plotting the histogram for sampling distribution
    plt.figure(figsize=figsize)
    non_train_indices_color = "red"
    plt.bar(
        indices,
        frequencies,
        color=[
            non_train_indices_color if i not in train_original_ds_indices else "green"
            for i in indices
        ],
        width=1.0,
    )
    plt.xlabel("Dataset Indices")
    plt.ylabel("Sampling Frequency")
    # add some notion that tells that non-train indices are in non_train_indices_color
    plt.text(
        0.1,
        0.96,
        f"Non-Train Indices are in {non_train_indices_color}",
        color=non_train_indices_color,
        fontsize=12,
        transform=plt.gca().transAxes,
    )
    plt.title(title)
    plt.xticks(rotation=90)  # Rotate x labels for better readability
    plt.grid(True, which="both", axis="y", linestyle="--", linewidth=0.5)

    if figure_path is not None:
        plt.savefig(figure_path)
    else:
        plt.show()
    plt.close()
