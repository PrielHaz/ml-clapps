import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class LogitsModel(nn.Module):
    """
    Wrapper for model that outputs logits, will also output logits but
    add a linear layer. Outputs logits so that BCEwithLogitsLoss can be used.
    """

    def __init__(self, model_outputs_logits, logits_len, num_classes=1):
        super(LogitsModel, self).__init__()
        self.model_outputs_logits = model_outputs_logits
        self.logits_len = logits_len
        self.fc = nn.Linear(self.logits_len, num_classes)

    def forward(self, x):
        x = self.model_outputs_logits(x)
        x = self.fc(x)
        return x  # logits


class TimmFeatureExtractor(nn.Module):
    def __init__(self, model_name, pretrained=True):
        super(TimmFeatureExtractor, self).__init__()
        self.model = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, global_pool="avg"
        )

    def forward(self, x):
        return self.model(x)

    def get_latent_size(self):
        return self.model.num_features


class ResNet18(nn.Module):
    def __init__(self):
        super(ResNet18, self).__init__()
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Identity()  # Modify the final layer

    def forward(self, x):
        return self.model(x)

    def get_latent_size(self):
        return 512


from transformers import SwinConfig, SwinForImageClassification


class SymmetricBCEWithLogitsLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce_with_logits = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, labels):
        """
        Args:
            logits: Tensor of shape (batch_size, num_labels)
            labels: Binary tensor of shape (batch_size, num_labels)
        """
        # Vision- Image-to-text loss
        loss_v = self.bce_with_logits(logits, labels).mean()

        # Text-to-image loss (transpose logits and labels)
        loss_t = self.bce_with_logits(logits.t(), labels.t()).mean()
        # loss_t *= 0.3  # not helps converging, not also for 4 instead of 0.3
        # Average both losses
        loss = (loss_v + loss_t) / 2
        # print(f"loss_vision: {loss_v}, loss_text: {loss_t}")

        return loss
