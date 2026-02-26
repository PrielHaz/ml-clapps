# File: generic_trainer.py
import gc
import os
import shutil
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pickle
import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb
from tqdm import tqdm

import datasets_module.samplers.samplers_plot_utils as samplers_plot_utils
import datasets_module.samplers.samplers_utils as samplers_utils
import utilities
import utilities.metrics_funcs as metrics_funcs
import utilities.plots_utils as plot_utils
import utilities.torch_utils as torch_utils
import utilities.utils_funcs as utils_funcs
from datasets_module.images_dataset import ImagesDataset
from datasets_module.mobile_dataset import MobileDataset
from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


class GenericTrainer:

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        ds,
        ds_name,
        sorted_mapped_labels_to_classify_list,
        sets_new_to_original_indices,
        train_loader,
        val_loader,
        test_loader,
        run_args,
        exp_num,
        experiment_dir,
        figures_dir,
    ):
        # save init args:
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.ds = ds
        self.ds_name = ds_name
        # list that have at ith index the ith disease name the model logits output:
        self.sorted_mapped_labels_to_classify_list = (
            sorted_mapped_labels_to_classify_list
        )
        self.sets_new_to_original_indices = sets_new_to_original_indices
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.run_args = run_args
        self.exp_num = exp_num
        self.experiment_dir = experiment_dir
        self.figures_dir = figures_dir

        self.input_shape_trained_on = self.train_loader.dataset[0][0].shape
        log.info(f"Model will train on shape: {self.input_shape_trained_on}")

        self.labels_statistics = self.ds.get_dataset_labels_statistics()
        self.training_finished_without_manual_stop = False

        # Vars for managing trainer
        self.best_val_mean_loss = (
            1000000  # init with high value. Inf might cause problems
        )
        self.best_checkpoint_pt_path = None
        self.no_improvement_epochs = 0
        self.loss_history = utilities.utils_classes.LossHistory()
        self.metrics_history = utilities.utils_classes.MetricsHistory(
            self.run_args.eval_each_steps
        )

        # Holds epochs. Will be deleted at end of training, only best epoch copied.
        self.epochs_dir = os.path.join(self.experiment_dir, "epochs")
        os.makedirs(self.epochs_dir, exist_ok=True)
        self.epoch_dir = None  # will be setted every start of epoch
        self.epochs_figures_dir = os.path.join(self.figures_dir, "epochs_figures")
        self.epoch_figures_dir = None
        os.makedirs(self.epochs_figures_dir, exist_ok=True)

    def train_batch(self, batch):
        self.optimizer.zero_grad()  # release grads mem before loading batch to mem
        inputs, labels = batch
        if self.run_args.pre_model_func is not None:
            inputs = self.run_args.pre_model_func(inputs)
        if self.run_args.verbose_mem_allocs:
            log.info(f"Memory before moving batch shape={inputs.shape} to device:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        inputs, labels = inputs.to(self.run_args.device), labels.to(
            self.run_args.device  # seems before & after this move-gpu mem stays almost the same so maybe clear prev batch
        )  # took ~0.3GB for batch_size=16
        if self.run_args.verbose_mem_allocs:
            log.info("Memory after moving batch to device and before forward:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        forward_kwargs = {}
        # if self.flip_each_class_label_prob is not None:
        #     forward_kwargs["flipped_classes_indices"] = flipped_classes_indices
        outputs = self.model(inputs, **forward_kwargs)
        # log.info(
        #     f"model 3 first outputs: {outputs[0, :3]}, max output: {outputs.max()}, min output: {outputs.min()}"
        # )
        # torch.cuda.empty_cache()  # frees moderate amount from cached
        if self.run_args.verbose_mem_allocs:
            log.info("Memory after forward and empty cache and before criterion calc:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        # Maybe add it here, slower probably but less memory

        loss = self.criterion(outputs, labels.float())  # not impact the mem
        if self.run_args.verbose_mem_allocs:
            log.info("Memory after criterion calc and before backward:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        # after backward: gpu allocated freed(probably computation graph activations etc)
        #      and also added little memory(model size exactly) to store mean grad across batch to each param(1 grad float to each param float)
        loss.backward()
        if self.run_args.verbose_mem_allocs:
            log.info("Memory after backward and before optimizer step:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        self.optimizer.step()  # not impact mem of gpu/model

        # log.info(f"Norm of bert params diff after update: {norm}")
        if self.run_args.verbose_mem_allocs:
            log.info("Memory after optimizer step and before zero grad:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        # zero grads, as saw in mem_utils it will free grads mem so more gpu mem
        self.optimizer.zero_grad()  #
        # torch.cuda.empty_cache() # empty almost all cache, lots of memory freed.
        if self.run_args.verbose_mem_allocs:
            log.info("Memory after zero grad(end train batch) and empty cache:")
            torch_utils.get_gpu_memory(self.run_args.device, print_info=True)
            torch_utils.get_model_memory_usage(self.model, print_info=True)
        return loss.item()

    def evaluate_batch(self, batch):
        with torch.no_grad():
            inputs, labels = batch
            if self.run_args.pre_model_func is not None:
                inputs = self.run_args.pre_model_func(inputs)
            inputs, labels = inputs.to(self.run_args.device), labels.to(
                self.run_args.device
            )
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels.float())

        return loss.item(), outputs, labels

    def eval_each_step(self, epoch_idx, step_idx):
        torch_utils.clear_memory(self.run_args.device)
        self.model.eval()

        val_logits = []
        val_y_true = []

        progress_bar = tqdm(
            enumerate(self.val_loader),
            total=len(self.val_loader),
            desc=f"Eval Step {step_idx} Progress",
        )

        for batch_idx, batch in progress_bar:
            val_loss, outputs, labels = self.evaluate_batch(batch)
            val_logits.append(outputs.detach().cpu().numpy())
            val_y_true.append(labels.cpu().numpy())

        progress_bar.close()

        val_logits = np.vstack(val_logits)
        val_y_true = np.vstack(val_y_true)

        thresholds = [0.5] * val_logits.shape[1]

        val_metrics = metrics_funcs.calculate_metrics_multilabel(
            val_y_true,
            val_logits,
            thresholds,
            self.sorted_mapped_labels_to_classify_list,
        )

        self.metrics_history.add_eval_each_steps_metrics(val_metrics)
        self.model.train()  # Switch back to training mode

    def train_epoch(self, epoch_idx):
        if hasattr(self.model, "pre_train_epoch"):
            self.model.pre_train_epoch(
                self.run_args, epoch_idx, self.epoch_figures_dir, self.figures_dir
            )

        torch_utils.clear_memory(self.run_args.device)
        self.model.train()
        self.loss_history.reset_train_loss(
            epoch_idx
        )  # to avoid adding to existing list if continued after preemption
        lrs_in_epoch = torch_utils.get_all_group_lrs(self.optimizer)
        log.info(
            f"\n\n\n\n$$$$$$$ Start train epoch_idx={epoch_idx}, with lrs_in_epoch: {lrs_in_epoch} $$$$$$$\n"
        )

        progress_bar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc="Train Progress",
        )

        for batch_idx, batch in progress_bar:
            # if batch_idx == 5:
            #     break # for debugging val_epoch/test epoch
            train_loss = self.train_batch(batch)
            self.loss_history.add_train_loss(epoch_idx, train_loss)
            progress_bar.set_description(
                torch_utils.create_description(
                    "Train",
                    epoch_idx,
                    train_loss,
                    torch_utils.get_all_group_lrs(self.optimizer),
                    self.no_improvement_epochs,
                )
            )
            progress_bar.update(1)
            if self.run_args.eval_each_steps:
                if batch_idx % self.run_args.eval_each_steps == 0:
                    self.eval_each_step(epoch_idx, batch_idx)
                    self.model.train()  # Switch back to training mode

        progress_bar.close()
        # samplers_utils.get_original_ds_indices
        # Now can save plots for this sampler epoch.

        original_ds_indices_loaded_in_epoch = samplers_utils.get_original_ds_indices(
            self.train_loader.sampler.get_last_indices_loaded(),
            self.sets_new_to_original_indices["train"],
        )
        samplers_plot_utils.plot_labels_distribution(
            f"Labels Distribution in epoch {epoch_idx}",
            self.labels_statistics,
            original_ds_indices_loaded_in_epoch,
            figure_path=os.path.join(
                self.epoch_figures_dir,
                "epoch_labels_dist.png",
            ),
        )
        samplers_plot_utils.plot_indices_distribution(
            original_ds_indices_loaded_in_epoch,
            self.sets_new_to_original_indices["train"],
            len(self.ds),
            figure_path=os.path.join(
                self.epoch_figures_dir,
                "epoch_indices_dist.png",
            ),
            title=f"Epoch {epoch_idx} Indices Distribution",
        )
        if hasattr(self.model, "post_train_epoch"):
            self.model.post_train_epoch(
                self.run_args, epoch_idx, self.epoch_figures_dir, self.figures_dir
            )

    def val_epoch(self, epoch_idx):
        torch_utils.clear_memory(self.run_args.device)
        self.model.eval()
        self.loss_history.reset_val_loss(epoch_idx)
        self.metrics_history.reset_val_metrics(epoch_idx)

        val_logits = []
        val_y_true = []
        progress_bar = tqdm(
            enumerate(self.val_loader),
            total=len(self.val_loader),
            desc="Validation Progress",
        )
        log.info(f"\n\n\n\n******* Start val epoch_idx={epoch_idx} *******\n")
        for batch_idx, batch in progress_bar:
            val_loss, outputs, labels = self.evaluate_batch(batch)
            self.loss_history.add_val_loss(epoch_idx, val_loss)
            log.info(f"outputs shape: {outputs.shape}, labels shape: {labels.shape}")
            val_logits.append(outputs.detach().cpu().numpy())
            val_y_true.append(labels.cpu().numpy())
            progress_bar.set_description(
                torch_utils.create_description(
                    "Val",
                    epoch_idx,
                    val_loss,
                    torch_utils.get_all_group_lrs(self.optimizer),
                    self.no_improvement_epochs,
                )
            )
            progress_bar.update(1)
        progress_bar.close()

        val_logits = np.vstack(
            val_logits
        )  # vertical stack all (N, num_classes) to (ValSize, num_classes)
        val_y_true = np.vstack(val_y_true)
        log.info(
            f"After vstack: val_logits shape: {val_logits.shape}, val_y_true shape: {val_y_true.shape}"
        )

        (
            mean_val_loss,
            val_optimal_thresholds,
            val_metrics,
        ) = self.handle_val_metrics(epoch_idx, val_y_true, val_logits)
        self.check_for_improvement(
            epoch_idx,
            mean_val_loss,
            val_optimal_thresholds,
            val_metrics,
        )

    def handle_val_metrics(self, epoch_idx, val_y_true, val_logits):
        metrics_funcs.save_roc_curve_multilabel(
            f"ROC Epoch {epoch_idx} on val set size={len(self.val_loader.dataset)}",
            os.path.join(
                self.figures_dir,
                "val_roc_curves",
                f"val_roc_curve_epoch_{epoch_idx}.png",
            ),
            val_y_true,
            val_logits,
            self.sorted_mapped_labels_to_classify_list,
        )

        val_optimal_thresholds = metrics_funcs.find_best_thresholds_for_mcc_multilabel(
            val_y_true, val_logits
        )

        val_metrics = metrics_funcs.calculate_metrics_multilabel(
            val_y_true,
            val_logits,
            val_optimal_thresholds,
            self.sorted_mapped_labels_to_classify_list,
        )

        self.metrics_history.set_val_metrics(epoch_idx, val_metrics)
        log.info(
            f"Validation metrics:\n {metrics_funcs.metrics_to_tabular_string_multilabel(val_metrics['multilabel_metrics'], val_metrics['per_class_metrics'])}"
        )

        mean_val_loss = statistics.mean(self.loss_history.val_loss[epoch_idx])
        plot_utils.plot_epoch_batch_losses(
            self.loss_history.train_loss[epoch_idx],
            self.loss_history.val_loss[epoch_idx],
            f"Epoch {epoch_idx} Losses, val_mean_loss: {mean_val_loss:.4f}",
            os.path.join(
                self.figures_dir,
                "train_val_losses_per_epoch",
                f"epoch_{epoch_idx}_losses.png",
            ),
        )
        return mean_val_loss, val_optimal_thresholds, val_metrics

    def check_for_improvement(
        self,
        epoch_idx,
        mean_val_loss,
        val_optimal_thresholds,
        val_metrics,
    ):
        # force_epochs_counter
        improved = mean_val_loss < self.best_val_mean_loss
        # If force epochs we always take the last epoch as the best
        update_current_as_best = improved or (self.run_args.force_epochs is not None)

        if update_current_as_best:
            if improved:
                log.info(
                    f"Hooray! new mean Val loss: {mean_val_loss:.4f} is better than best val loss: {self.best_val_mean_loss:.4f}, so update best_val_mean_loss"
                )
            if self.run_args.force_epochs is not None:
                log.info(
                    f"Using Force epochs mode, so best cp will be updated to last epoch: {epoch_idx}"
                )
            self.best_val_mean_loss = mean_val_loss
            self.no_improvement_epochs = 0
            self.best_checkpoint_pt_path = os.path.join(
                self.epoch_dir, f"cp_epoch_{epoch_idx}.pt"
            )
            torch.save(
                {
                    "epoch_idx": epoch_idx,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "best_val_mean_loss": self.best_val_mean_loss,
                    "loss_history": self.loss_history,
                    "metrics_history": self.metrics_history,
                    "path_during_training_before_best_copied": self.best_checkpoint_pt_path,
                    "run_args": self.run_args,
                    "sorted_mapped_labels_to_classify_list": self.sorted_mapped_labels_to_classify_list,
                    "val_optimal_thresholds": val_optimal_thresholds,
                    "val_metrics": val_metrics,
                    "ds_name": self.ds_name,
                    "input_shape_trained_on": self.input_shape_trained_on,
                },
                self.best_checkpoint_pt_path,
            )
            log.info(
                f"*** Saved best checkpoint at epoch {epoch_idx} with val loss: {mean_val_loss:.4f} in: {self.best_checkpoint_pt_path}  ***"
            )
        else:  # no improvement
            self.no_improvement_epochs += 1
            log.info(
                f":( new mean Val loss: {mean_val_loss:.4f} is not better than best val loss: {self.best_val_mean_loss:.4f}, so update: new no_improvement_epochs={self.no_improvement_epochs}"
            )

    def test(self):
        torch_utils.clear_memory(self.run_args.device)
        best_cp = torch.load(self.best_checkpoint_pt_path)
        self.model.load_state_dict(best_cp["model_state_dict"])
        self.optimizer.load_state_dict(best_cp["optimizer_state_dict"])
        best_cp_val_optimal_thresholds = best_cp["val_optimal_thresholds"]

        self.model.eval()
        self.loss_history.reset_test_loss()

        test_logits = []
        test_y_true = []

        progress_bar = tqdm(
            enumerate(self.test_loader),
            total=len(self.test_loader),
            desc="Test Progress",
        )
        log.info(
            f"\n\n\n\n%%%%%%% Start test epoch using best epoch in {self.best_checkpoint_pt_path} %%%%%%%\n"
        )
        for batch_idx, batch in progress_bar:
            test_loss, outputs, labels = self.evaluate_batch(batch)
            self.loss_history.add_test_loss(test_loss)

            test_logits.append(outputs.detach().cpu().numpy())
            test_y_true.append(labels.cpu().numpy())
            progress_bar.set_description(
                torch_utils.create_description(
                    "Test",
                    "NA",
                    test_loss,
                    torch_utils.get_all_group_lrs(self.optimizer),
                    "NA",
                )
            )
            progress_bar.update(1)
        progress_bar.close()

        test_logits = np.vstack(test_logits)
        test_y_true = np.vstack(test_y_true)

        test_metrics = metrics_funcs.calculate_metrics_multilabel(
            test_y_true,
            test_logits,
            best_cp_val_optimal_thresholds,
            self.sorted_mapped_labels_to_classify_list,
        )
        test_metrics_string = metrics_funcs.metrics_to_tabular_string_multilabel(
            test_metrics["multilabel_metrics"], test_metrics["per_class_metrics"]
        )
        log.info(f"Test metrics using optimal val thresholds:\n {test_metrics_string}")

        test_results_dir = os.path.join(self.experiment_dir, "test_results")
        os.makedirs(test_results_dir, exist_ok=True)

        metrics_funcs.save_roc_curve_multilabel(
            f"ROC on test set size={len(self.test_loader.dataset)}",
            os.path.join(test_results_dir, "best_cp_roc_curve_test_set.png"),
            test_y_true,
            test_logits,
            self.sorted_mapped_labels_to_classify_list,
        )

        with open(
            os.path.join(test_results_dir, "tabulated_test_metrics.txt"), "w"
        ) as f:
            f.write(test_metrics_string)

        with open(os.path.join(test_results_dir, "test_metrics.pkl"), "wb") as f:
            # use rb mode and pickle.load to load and compare all experiments
            pickle.dump(test_metrics, f)

        log.info("Test metrics have been saved.")
        # Tested, torch.load returns regular dict so all operations are valid
        best_cp["test_metrics"] = test_metrics
        best_cp["test_set_tested_size"] = len(self.test_loader.dataset)
        if "path_during_training_before_best_copied" in best_cp:
            del best_cp["path_during_training_before_best_copied"]
        torch.save(best_cp, self.best_checkpoint_pt_path)
        log.info(
            f"Updated best cp in {self.best_checkpoint_pt_path} with test metrics etc"
        )

        # Plot per-class metrics
        metrics_funcs.plot_per_class_cm(
            "Confusion Matrix for Each Class (Test Set)",
            os.path.join(test_results_dir, "TestSet_per_class_cm.png"),
            test_metrics["per_class_metrics"],
            format="heatmap",
        )
        metrics_names_to_plot = ["accuracy", "f1_score", "mcc"]  # maybe add more
        metrics_funcs.plot_per_class_scalar_metrics(
            "Scalar Metrics for Each Class (Test Set)",
            os.path.join(test_results_dir, "TestSet_per_class_scalar_metrics.png"),
            test_metrics["per_class_metrics"],
            metrics_names_to_plot,
        )
        # if model class have a method named: post_test, call it.
        # def post_test(self, run_args, experiment_dir, figures_dir):
        if hasattr(self.model, "post_test"):
            self.model.post_test(self.run_args, self.experiment_dir, self.figures_dir)

    def init_resume_training(self, cp_path, load_weights_only):
        starting_epoch_idx = 0
        cp = torch.load(self.cp_path)
        self.model.load_state_dict(cp["model_state_dict"])
        if not load_weights_only:  # enter this if to continue preemption run.
            self.optimizer.load_state_dict(cp["optimizer_state_dict"])
            self.scheduler.load_state_dict(cp["scheduler_state_dict"])
            starting_epoch_idx = (
                cp["epoch_idx"] + 1
            )  # cause curr model saved after epoch_idx epoch
            self.best_val_mean_loss = cp["best_val_mean_loss"]
            self.loss_history = cp["loss_history"]
            self.metrics_history = cp["metrics_history"]
            # preemption mode, so best_cp path in some epoch dir, still path not deleted.
            # We instantiate best cp pt path so that if experinent not improve-model from
            # this past experiment will be copied to new exp and generate graphs.
            self.best_checkpoint_pt_path = cp["path_during_training_before_best_copied"]
            # nonsense to load no_improvement_epochs as cp saved when improved so=0.
            # Also val_optimal_mcc_threshold not need, saved and loaded in test from best cp pt path
            log.info(
                f"Loaded checkpoint from: {cp_path}, with all training info, starting_epoch_idx={starting_epoch_idx}, best_val_mean_loss={self.best_val_mean_loss}"
            )
        else:
            # finetune mode, want start training from begining
            log.info(
                f"Loaded model weights only from: {cp_path}, it's fine-tune mode, so starting_epoch_idx=0"
            )
        with open(os.path.join(self.experiment_dir, "loaded_cp.txt"), "w") as f:
            f.write(
                f"Loaded checkpoint from: {self.run_args.resume_train['cp_path']} with load_weights_only: {load_weights_only}"
            )
        del cp
        gc.collect()
        return starting_epoch_idx

    def save_run_args(self):
        # will create exist=ok the dir: run_args under the exp dir,
        # and inside will save run_args.pkl and run_args.txt (the __str__)
        run_args_dir = os.path.join(self.experiment_dir, "run_args")
        os.makedirs(run_args_dir, exist_ok=True)
        with open(os.path.join(run_args_dir, "run_args.pkl"), "wb") as f:
            pickle.dump(self.run_args, f)
        with open(os.path.join(run_args_dir, "run_args.txt"), "w") as f:
            f.write(self.run_args.__str__())

    def fit(self):
        self.save_run_args()
        starting_epoch_idx = 0
        if self.run_args.resume_train is not None:
            starting_epoch_idx = self.resume_training(
                self.run_args.resume_train["cp_path"],
                self.run_args.resume_train["load_weights_only"],
            )
        else:
            log.info("Start Fit without resuming any cp...")
        self.before_fit_loop()
        epochs_range = range(starting_epoch_idx, self.run_args.max_epochs)
        if self.run_args.force_epochs is not None:
            epochs_range = range(
                starting_epoch_idx,
                starting_epoch_idx + self.run_args.force_epochs,
            )
        # Check for optimal threshold for mcc, on validation set. Will be used for test set and production.
        for epoch_idx in epochs_range:
            # in epoch dir we will save cp if val improved, and epochs dir deleted at end of train, only best epoch saved.
            self.epoch_dir = os.path.join(self.epochs_dir, f"epoch_{epoch_idx}")
            self.epoch_figures_dir = os.path.join(
                self.epochs_figures_dir, f"ep{epoch_idx}"
            )
            os.makedirs(self.epoch_dir, exist_ok=True)
            self.train_epoch(epoch_idx)
            self.scheduler.step()
            self.val_epoch(epoch_idx)
            # if epoch dir is empty - delete it (cause no improve):
            if utils_funcs.is_dir_empty(self.epoch_dir):
                os.rmdir(self.epoch_dir)
            if self.run_args.force_epochs is not None:
                log.info(f"Using Force epochs mode, so early stopping not checked.")
            elif self.no_improvement_epochs >= self.run_args.early_stopping:
                early_stop_msg = f"Early stopped after ending {epoch_idx=}, early_stop={self.run_args.early_stopping}"
                log.info(early_stop_msg)
                with open(
                    os.path.join(self.experiment_dir, "early_stop.txt"), "w"
                ) as f:
                    f.write(early_stop_msg)
                break
            else:
                log.info(
                    f"Continue to next epoch after ending {epoch_idx=} cause {self.no_improvement_epochs=} < {self.run_args.early_stopping=}"
                )
        if self.run_args.force_epochs is not None:
            log.info(
                f"!!!! ForceEpochs mode so training ended after {self.run_args.force_epochs} epochs !!!!"
            )
        self.training_finished_without_manual_stop = True
        self.finalize_training()

    def before_fit_loop(self):
        samplers_plot_utils.plot_labels_distribution(
            "Labels Distribution",
            self.labels_statistics,
            figure_path=os.path.join(self.figures_dir, "labels_distribution.png"),
        )

    def finalize_training(self):
        """
        Finalize all post-training tasks such as testing, copying best checkpoint,
        cleaning up directories, and plotting training/validation results.
        """
        self.test()
        self.copy_best_cp()
        self.delete_epochs_dir()  # not need other epochs anymore, lot of mem, only best cp.
        self.plot_train_and_val_plots()
        log.info("Training finalized successfully.")

    def copy_best_cp(self):
        # Copy best checkpoint to best_cp directory
        best_cp_dir = os.path.join(self.experiment_dir, "best_cp")
        os.makedirs(best_cp_dir, exist_ok=True)
        shutil.copy(
            self.best_checkpoint_pt_path,
            os.path.join(best_cp_dir, os.path.basename(self.best_checkpoint_pt_path)),
        )

    def delete_epochs_dir(self):
        for item in os.listdir(self.epochs_dir):
            item_path = os.path.join(self.epochs_dir, item)
            if os.path.isdir(item_path) and "epoch" in item:
                log.info(f"Deleting epoch dir: {item_path}")
                shutil.rmtree(item_path)  # delete only dirs with epoch in name
        if utils_funcs.is_dir_empty(self.epochs_dir):
            log.info("Deleting epochs dir cause empty...")
            os.rmdir(self.epochs_dir)

    def plot_train_and_val_plots(self):
        plot_utils.plot_all_epochs_losses(
            self.loss_history,
            "Training and Validation Losses during all epochs",
            os.path.join(self.figures_dir, "all_epochs_losses.png"),
        )
        key_metrics_to_plot_list = ["auc", "accuracy", "f1_score", "mcc"]

        for metric in key_metrics_to_plot_list:
            metric_values = self.metrics_history.get_val_metric_list_sorted_by_epoch(
                metric
            )
            plot_utils.plot_list(
                metric_values,
                f"Validation {metric}",
                "Epoch Idx",
                metric,
                os.path.join(
                    self.figures_dir,
                    "val_scalar_metrics_opt_thresh",
                    f"val_{metric.lower()}.png",
                ),
            )

        tp_values = self.metrics_history.get_val_metric_list_sorted_by_epoch("TP")
        tn_values = self.metrics_history.get_val_metric_list_sorted_by_epoch("TN")
        fp_values = self.metrics_history.get_val_metric_list_sorted_by_epoch("FP")
        fn_values = self.metrics_history.get_val_metric_list_sorted_by_epoch("FN")

        plot_utils.plot_confusion_matrix_progress(
            tp_values,
            tn_values,
            fp_values,
            fn_values,
            "Confusion Matrix Progress",
            "Epoch Idx",
            "Values",
            os.path.join(
                self.figures_dir, "val_confusion_matrix_progress_opt_thresh.png"
            ),
        )

        plot_utils.plot_mean_losses(
            os.path.join(self.figures_dir, "mean_losses_per_epoch_train_val_test.png"),
            self.loss_history,
        )
