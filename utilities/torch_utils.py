import gc
import os
import sys
from enum import Enum

import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.utils.data import DataLoader

if __name__ == "__main__":
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root_dir)

from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


import torch


def flip_labels(
    labels: torch.Tensor, flip_each_class_label_prob: float
) -> tuple[torch.Tensor, list[bool]]:
    """
    Flip labels across the entire batch for each class with a given probability.

    Args:
    labels (torch.Tensor): A tensor of shape (batch_size, num_classes) containing binary labels.
    flip_each_class_label_prob (float): Probability of flipping each class label.

    Returns:
    tuple[torch.Tensor, list[bool]]: Modified labels tensor and a list of booleans indicating which classes were flipped.
    """

    assert (
        0 <= flip_each_class_label_prob <= 1
    ), "flip_each_class_label_prob must be between 0 and 1"

    batch_size, num_classes = labels.shape
    modified_labels = labels.clone()
    flipped_classes_indices = [False] * num_classes

    for class_idx in range(num_classes):
        if torch.rand(1).item() < flip_each_class_label_prob:
            log.info(f"Flipping class {class_idx} labels")
            modified_labels[:, class_idx] = 1 - modified_labels[:, class_idx]
            flipped_classes_indices[class_idx] = True

    return modified_labels, flipped_classes_indices


if __name__ == "__main__":
    # Example usage:
    labels = torch.randint(0, 2, (3, 4))  # 3 samples, 4 classes
    flip_prob = 0.5
    modified_labels, flipped_classes_indices = flip_labels(labels, flip_prob)
    print(
        f"Original labels:\n{labels},\n Modified labels:\n{modified_labels},\n Flipped indices: {flipped_indices}"
    )


def get_model_memory_usage(model: nn.Module, print_info=True):
    param_size = 0
    grad_size = 0
    buffer_size = 0

    # Calculate total size of parameters in bytes
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
        if param.grad is not None:
            grad_size += param.nelement() * param.element_size()

    # Calculate total size of buffers in bytes
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    # Convert bytes to gigabytes
    total_param_size_gb = param_size / (1024**3)
    total_grad_size_gb = grad_size / (1024**3)
    total_buffer_size_gb = buffer_size / (1024**3)

    if print_info:
        log.info(f"Total parameters size: {total_param_size_gb:.6f} GB")
        log.info(f"Total gradients size: {total_grad_size_gb:.6f} GB")
        log.info(f"Total buffers size: {total_buffer_size_gb:.6f} GB")

    return total_param_size_gb, total_grad_size_gb, total_buffer_size_gb


def calc_image_gradient(
    normalized_image,
    means,
    stds,
    model,
    device,
    optimizer=None,
    channels_reduce="abs_avg",
    entry_to_propagate=0,
    plot=True,
):
    """
    Calculate the gradient of the model output's entry_to_propagate entry with respect to the input image.
    Args:
    - normalized_image (torch.Tensor): The normalized input image tensor.
    - means (list): The means used for normalization. (can be drawn from the dataset object)
    - stds (list): The standard deviations used for normalization.
    - model (torch.nn.Module): The model to calculate the gradient for.
    - device (torch.device): The device to run the model on.
    - optimizer (torch.optim.Optimizer): To zero out grads. If None - will not zero out grads.
    - channels_reduce (str, optional): The method to reduce the gradient across channels.
        Options: 'abs_avg', 'abs_max'.
        Because we want pixels importance for class score(heatmap for AFIB only for example, from multilabel model),
        so regular average will fail if high positive grad for red, and low for blue. Pixel importance but will be 0!
        We want pixel importance, so must first activate abs on 3 channels, then max or avg.
    """
    # Make sure the image is trainable and zero out previous gradients
    normalized_image.requires_grad = True
    if optimizer is not None:
        optimizer.zero_grad()
    model.zero_grad()

    # Forward pass
    output = model(normalized_image.unsqueeze(0).to(device))
    if entry_to_propagate == 0:
        output.backward()
    else:
        output[0, entry_to_propagate].backward()
    # original_grad_to_return is a copy of the grad, but as numpy and on cpu
    original_grad_to_return = normalized_image.grad.detach().cpu().numpy().copy()
    # Plot the original image
    if plot:
        plt.imshow(
            unnormalize(means, stds, normalized_image)
            .detach()
            .cpu()
            .numpy()
            .transpose(1, 2, 0)
        )
        plt.title("Original Image")
        plt.show()

        # Show the distribution of original gradient values
        plt.hist(normalized_image.grad.detach().cpu().numpy().flatten(), bins=100)
        plt.title("Original Gradient Distribution")
        plt.show()

    # * Im not sure if need to normalize, maybe make them more spaced, maybe harm explainability
    # Normalize gradients to have zero mean and unit variance, to make them comparable
    grad_mean = normalized_image.grad.mean()
    grad_std = normalized_image.grad.std()
    grad_normalized = (normalized_image.grad - grad_mean) / grad_std

    # Scale to [0, 1] range
    grad_min, grad_max = grad_normalized.min(), grad_normalized.max()
    grad_scaled = (grad_normalized - grad_min) / (grad_max - grad_min)

    # Reduce the gradient across channels
    heatmap = None
    if channels_reduce == "abs_avg":
        heatmap = grad_scaled.abs().mean(dim=0)
    elif channels_reduce == "abs_max":
        heatmap = grad_scaled.abs().max(dim=0)[0]
    else:
        raise ValueError("Invalid channels_reduce method")

    # Visualize heatmap
    if plot:
        plt.imshow(heatmap.detach().cpu().numpy().transpose(1, 2, 0))
        plt.title("heatmap")
        plt.show()

        # Show the distribution of scaled gradient values
        plt.hist(heatmap.detach().cpu().numpy().flatten(), bins=100)
        plt.title("heatmap Distribution")
        plt.show()
        log.info(f"heatmap max: {heatmap.max()}, min: {heatmap.min()}")

    if optimizer is not None:
        optimizer.zero_grad()
    model.zero_grad()
    normalized_image.requires_grad = False
    return original_grad_to_return, heatmap


def unnormalize(means, stds, image_tensor, inplace=False):
    if not inplace:
        image_tensor = (
            image_tensor.clone()
        )  # Make a clone of the image_tensor if not modifying in place

    for i, (mean, std_dev) in enumerate(zip(means, stds)):
        if inplace:
            image_tensor[i].mul_(std_dev).add_(mean)
        else:
            image_tensor[i] = image_tensor[i] * std_dev + mean

    return image_tensor


def calc_optimizer_params(optimizer):
    # returns how much params it optimizes along all groups
    return sum(p.numel() for group in optimizer.param_groups for p in group["params"])


def scale_learning_rate(optimizer, scale):
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group["lr"] * scale


def set_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def print_param_groups(optimizer):
    for i, param_group in enumerate(optimizer.param_groups):
        num_params = sum(p.numel() for p in param_group["params"])
        print(
            f"Group {i}: LR: {param_group['lr']}, WD: {param_group.get('weight_decay', 'Not Set')}, NumParams: {num_params}"
        )


def get_all_group_lrs(optimizer):
    return [group["lr"] for group in optimizer.param_groups]


def get_other_params(model, exclude_parts):
    """
    Gather parameters that are not part of the excluded sub-models.
    :param model: The main model
    :param exclude_parts: A list of sub-models whose parameters are to be excluded
    :return: List of parameters not in any of the excluded sub-models
    """
    all_params = set(model.parameters())
    excluded_params = set(
        param for part in exclude_parts for param in part.parameters()
    )
    other_params = list(all_params - excluded_params)
    return other_params


def count_parameters(model):
    """Calculate both trainable and non-trainable parameters in a PyTorch model.

    Args:
        model (nn.Module): The model for which to count the parameters.

    Returns:
        dict: A dictionary containing counts of trainable and non-trainable parameters.
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )
    return {
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
    }


def clear_memory(device):
    if not torch.cuda.is_available():
        log.warning("CUDA is not available so can't clean memory, returning...")
        return
    # Get the total memory
    total_memory = torch.cuda.get_device_properties(device).total_memory / 1e9

    log.info(f"Total memory on {device}: {total_memory:.2f} GB")
    # Get initial memory stats
    initial_stats = torch.cuda.memory_stats(device)
    initial_used = initial_stats["allocated_bytes.all.peak"] / 1e9
    initial_free = total_memory - initial_used

    # Print memory usage before cleanup
    log.info(
        f"before cleanup: Memory on {device}: {initial_used:.2f} GB used, {initial_free:.2f} GB free, "
    )

    # Clearing cache and garbage collection
    torch.cuda.empty_cache()  # Clear PyTorch's CUDA cache
    gc.collect()  # Clear Python's garbage collection

    # Get memory stats after cleanup
    after_stats = torch.cuda.memory_stats(device)
    after_used = after_stats["allocated_bytes.all.peak"] / 1e9
    after_free = total_memory - after_used
    freed = initial_used - after_used

    # Print memory usage after cleanup
    log.info(
        f"after cleanup(freed {freed:.2f} GB): Memory on {device}: {after_used:.2f} GB used, {after_free:.2f} GB free, "
    )


def get_gpu_memory(device: torch.device, print_info=True):
    if "cuda" not in device.type:
        log.error("Memory information is only available for CUDA devices.")
        return

    # Total memory
    total_memory = torch.cuda.get_device_properties(device).total_memory / 1e9
    # This is the total amount of memory available on the GPU. It remains constant and cannot be altered by your program.

    # Allocated memory
    #  This is the amount of GPU memory currently in use by tensors, variables, or other allocations made directly through PyTorch. This memory is being actively used and cannot be freed without deleting the corresponding variables or tensors.
    allocated_memory = torch.cuda.memory_allocated(device) / 1e9

    # Cached (reserved) memory
    # This is the amount of GPU memory reserved by PyTorch's caching allocator. It includes the allocated memory and potentially some additional memory that PyTorch has reserved for future allocations to avoid frequent interactions with the GPU's memory manager. This reserved memory is faster to allocate from in subsequent operations than requesting memory from the GPU's memory manager.
    cached_memory = torch.cuda.memory_reserved(device) / 1e9

    # Freeable memory (cached but not allocated, so can free it)
    freeable_memory = (
        torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    ) / 1e9
    if print_info:
        log.info(f"Memory information for {device}:")
        log.info(f"Total memory: {total_memory:.2f} GB")
        log.info(f"Allocated memory: {allocated_memory:.2f} GB")
        log.info(f"Cached memory: {cached_memory:.2f} GB")
        log.info(
            f"Freeable memory: {freeable_memory:.2f} GB (This is memory reserved by PyTorch but not currently allocated. It can be freed by calling torch.cuda.empty_cache())"
        )
    return total_memory, allocated_memory, cached_memory, freeable_memory

    # The above freeable memory can be released with torch.cuda.empty_cache()
    # if you really need to free up this memory. However, it's usually better to let PyTorch manage this cache.


def create_description(phase, epoch_idx, batch_loss, lrs, no_improvement_epochs):
    lrs_string = ", ".join([f"{lr:.9f}" for lr in lrs])
    return f"{phase}: epoch_idx: {epoch_idx}, Loss: {batch_loss:.6f}, LRs: {lrs_string}, no_imp_epochs: {no_improvement_epochs}"


def get_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    train_sampler,
    batch_size=32,
    val_test_batch_size=128,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
):
    """
    Initializes dataloaders for training, validation, and testing.

    Args:
    - train_dataset (Dataset): The training dataset.
    - val_dataset (Dataset): The validation dataset.
    - test_dataset (Dataset): The testing dataset.
    - train_sampler (Sampler): The sampler used for the training dataset.
    - batch_size (int, optional): Batch size for train dataloader. Default is 32.
    - val_test_batch_size (int, optional): Batch size for val and test, cause gradients not used so a lot mem free.
    - num_workers (int, optional): Number of worker processes. Default is 2.
    - pin_memory (bool, optional): If True, the data loader will copy Tensors into CUDA pinned memory. Default is True.
    - persistent_workers (bool, optional): If True, the workers will not shutdown after the dataset has been consumed once. Default is True.
    - prefetch_factor (int, optional): Number of samples loaded in advance by each worker. Default is 2.

    Returns:
    - tuple: A tuple containing the train, validation, and test dataloaders.
    """
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=False,  # sampler with shuffle = True gives value error, as sampler responsible
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=val_test_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=val_test_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    # Log the number of batches and images in each loader
    log.info(f"Train loader: {len(train_loader)} batches, {len(train_dataset)} images")
    log.info(f"Val loader: {len(val_loader)} batches, {len(val_dataset)} images")
    log.info(f"Test loader: {len(test_loader)} batches, {len(test_dataset)} images")

    return train_loader, val_loader, test_loader
