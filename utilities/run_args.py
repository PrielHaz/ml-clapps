# File: run_args.py

import getpass
import os

import torch


class RunArgs:

    def __init__(
        self,
        mapped_labels_to_classify=None,
        results_root=None,
        seed=42,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        # * Training args:
        max_epochs=80,
        force_epochs=None,
        report_interval=20,  # num of batches to train before visulize things etc if want to, like explainability images that shows if we are converging.
        eval_each_steps=False,  # to evaluate each step, number if want to evaluate each x steps
        starting_lr=0.001,
        lr_decay_factor=0.8,
        weight_decay=0.0,
        early_stopping=4,
        resume_train=None,  # or: see next line
        pre_model_func=None,  # to activate on images before eval or train batch
        train_weight=0.7,
        val_weight=0.15,  # test weight is 1-train_weight-val_weight
        # * DataLoader args:
        batch_size=32,
        val_test_batch_size=128,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        verbose_mem_allocs=False,  # to show gpu\model mem during training
    ):
        self.mapped_labels_to_classify = mapped_labels_to_classify
        self.num_classes = len(mapped_labels_to_classify)
        this_files_dir_abs_path = os.path.dirname(os.path.abspath(__file__))
        # if checkpoints_path is None:
        #     checkpoints_path = os.path.join(this_files_dir_abs_path, "checkpoints")
        # self.checkpoints_path = checkpoints_path
        if results_root is None:
            results_root = os.path.join(this_files_dir_abs_path, "results")

        self.results_root = results_root
        self.seed = seed
        self.device = device
        # Training args:
        self.max_epochs = max_epochs
        self.force_epochs = force_epochs
        self.report_interval = report_interval
        self.eval_each_steps = eval_each_steps
        self.starting_lr = starting_lr
        self.lr_decay_factor = lr_decay_factor
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.resume_train = resume_train
        self.pre_model_func = pre_model_func
        # Dataset args:
        self.train_weight = train_weight
        self.val_weight = val_weight
        # DataLoader args:
        self.batch_size = batch_size
        self.val_test_batch_size = val_test_batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        # More args:
        self.verbose_mem_allocs = verbose_mem_allocs

    def __str__(self):
        attrs = vars(self)
        return "\n".join(
            f"{k.replace('_', ' ').capitalize()}: {v}" for k, v in attrs.items()
        )


if __name__ == "__main__":
    args = RunArgs()
    print(args)
