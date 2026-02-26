import os
import statistics
import sys
from enum import Enum

if __name__ == "__main__":
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root_dir)

from utilities.logging_preferences import LoggingManager

log = LoggingManager.get_logger()


class LogitsMethod(Enum):
    # for defining the substraction of the positive and negative desc logits:
    POS_NEG_DESCRIPTIONS_LOGITS_SUBSTRACTION = 1
    POS_DESCRIPTION_LOGITS = 2


class LossHistory:
    def __init__(self):
        self.train_loss = {}
        self.val_loss = {}
        self.test_loss = []

    def add_train_loss(self, epoch_idx, loss):
        if loss is not None:
            if epoch_idx not in self.train_loss:
                self.train_loss[epoch_idx] = []
            self.train_loss[epoch_idx].append(loss)
        else:
            log.error("Tried to add None loss to train_loss")

    def add_val_loss(self, epoch_idx, loss):
        if loss is not None:
            if epoch_idx not in self.val_loss:
                self.val_loss[epoch_idx] = []
            self.val_loss[epoch_idx].append(loss)
        else:
            log.error("Tried to add None loss to val_loss")

    def add_test_loss(self, loss):
        if loss is not None:
            self.test_loss.append(loss)
        else:
            log.error("Tried to add None loss to test_loss")

    def reset_train_loss(self, epoch_idx):
        self.train_loss[epoch_idx] = []

    def reset_val_loss(self, epoch_idx):
        self.val_loss[epoch_idx] = []

    def reset_test_loss(self):
        self.test_loss = []

    def reset_all(self):
        self.train_loss = {}
        self.val_loss = {}
        self.test_loss = []

    def get_losses_by_epoch(self, loss_dict, return_with_epoch=False):
        mean_losses = []
        for epoch_idx, losses in loss_dict.items():
            mean_loss = statistics.mean(losses)
            mean_losses.append((epoch_idx, mean_loss))
        mean_losses = sorted(mean_losses, key=lambda x: x[0])
        if not return_with_epoch:
            return [loss for _, loss in mean_losses]
        return mean_losses

    def get_mean_test_loss(self):
        return statistics.mean(self.test_loss) if self.test_loss else None


class MetricsHistory:
    """
    A class to store metrics history for each epoch.
    Train can't have metrics as there is no threshold.
    Val is pretty small so we can get optimal MCC threshold and go with it.
    Test metrics calculated at the end and immediately stored so don't need to store.
    """

    def __init__(self, eval_each_steps=False):
        self.val_metrics = {}
        self.eval_each_steps = eval_each_steps
        if eval_each_steps:
            self.eval_each_steps_metrics = []  # list of dicts

    def add_eval_each_steps_metrics(self, metrics):
        self.eval_each_steps_metrics.append(metrics)

    def set_val_metrics(self, epoch_idx, metrics):
        if epoch_idx not in self.val_metrics:
            self.val_metrics[epoch_idx] = {}
        self.val_metrics[epoch_idx] = metrics

    def reset_val_metrics(self, epoch_idx):
        self.val_metrics[epoch_idx] = {}

    def get_val_metric_list_sorted_by_epoch(
        self, metric_name, ascending_by_epoch=True, return_with_epoch=False
    ):
        epoch_metric_pairs = []
        for epoch, metrics in self.val_metrics.items():
            if "multilabel_metrics" in metrics:
                metric = metrics["multilabel_metrics"][metric_name]
            else:
                metric = metrics[metric_name]
            epoch_metric_pairs.append((epoch, metric))
        ascending_epoch_metric_pairs = sorted(
            epoch_metric_pairs,
            key=lambda x: x[0],
            reverse=not ascending_by_epoch,
        )
        if not return_with_epoch:
            return [metric for _, metric in ascending_epoch_metric_pairs]
        else:
            return ascending_epoch_metric_pairs


def test_get_val_metric_list_sorted_by_epoch():

    # Initialize the MetricsHistory instance
    metrics_history = MetricsHistory()

    # Add some validation metrics
    metrics_history.add_val_metrics(2, {"ACC": 0.88, "MCC": 0.7})  # improved
    metrics_history.add_val_metrics(0, {"ACC": 0.85, "MCC": 0.5})
    metrics_history.add_val_metrics(3, {"ACC": 0.90, "MCC": 0.2})  # overfitted

    # Test get_metric_list_sorted_by_epoch for "ACC"
    sorted_acc_metrics = metrics_history.get_val_metric_list_sorted_by_epoch(
        "ACC", ascending_by_epoch=True, return_with_epoch=True
    )
    expected_acc = [(0, 0.85), (2, 0.88), (3, 0.90)]
    print(
        "ACC Test Passed!"
        if sorted_acc_metrics == expected_acc
        else f"ACC Test Failed, got: {sorted_acc_metrics}"
    )

    # Test get_metric_list_sorted_by_epoch for "MCC"
    sorted_mcc_metrics = metrics_history.get_val_metric_list_sorted_by_epoch(
        "MCC", ascending_by_epoch=True, return_with_epoch=True
    )
    expected_mcc = [(0, 0.5), (2, 0.7), (3, 0.2)]
    print(
        "MCC Test Passed!"
        if sorted_mcc_metrics == expected_mcc
        else f"MCC Test Failed, got: {sorted_mcc_metrics}"
    )
