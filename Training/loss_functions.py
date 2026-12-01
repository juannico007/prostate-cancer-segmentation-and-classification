import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_square_class_weights(class_counts, power=2.0):
    if power <= 0:
        raise ValueError("class_weight_power must be greater than zero.")
    counts = torch.as_tensor(class_counts, dtype=torch.float64)
    present = counts > 0
    if not present.any():
        raise ValueError("Cannot compute class weights when all class counts are zero.")
    frequencies = counts[present] / counts[present].sum()
    weights = torch.zeros_like(counts)
    weights[present] = frequencies.pow(-power)
    weights[present] /= weights[present].mean()
    return weights.float()


class TrainingLosses(nn.Module):
    def __init__(
        self,
        segmentation_classes,
        loss_weights=None,
        class_weight_power=2.0,
        binary_segmentation=False,
    ):
        super().__init__()
        if class_weight_power is not None and class_weight_power <= 0:
            raise ValueError("class_weight_power must be greater than zero or None.")
        if binary_segmentation and segmentation_classes != 1:
            raise ValueError("Binary segmentation requires exactly one output channel.")

        loss_weights = loss_weights or {}
        self.segmentation_classes = segmentation_classes
        self.binary_segmentation = binary_segmentation
        self.segmentation_weight = float(loss_weights.get("segmentation", 1.0))

    def _segmentation_loss(self, logits, targets, valid):
        if not valid.any():
            zero_loss = logits.sum() * 0
            return zero_loss, zero_loss.detach(), zero_loss.detach(), {}

        valid_logits = logits[valid]
        valid_targets = targets[valid]
        if self.binary_segmentation:
            binary_targets = valid_targets.to(dtype=valid_logits.dtype)
            binary_cross_entropy = F.binary_cross_entropy_with_logits(
                valid_logits,
                binary_targets,
            )
            probabilities = torch.sigmoid(valid_logits)
            intersection = (probabilities * binary_targets).sum()
            denominator = probabilities.sum() + binary_targets.sum()
            dice = (2 * intersection + 1e-5) / (denominator + 1e-5)
            return binary_cross_entropy + (1 - dice), dice, dice.detach(), {1: dice.detach()}

        cross_entropy = F.cross_entropy(
            valid_logits,
            valid_targets,
        )
        probabilities = torch.softmax(valid_logits, dim=1)
        dice_scores = []
        per_class_dice = {}
        for class_index in range(1, self.segmentation_classes):
            class_targets = valid_targets == class_index
            if class_targets.any():
                class_probabilities = probabilities[:, class_index]
                intersection = (class_probabilities * class_targets).sum()
                denominator = class_probabilities.sum() + class_targets.sum()
                class_dice = (2 * intersection + 1e-5) / (denominator + 1e-5)
                dice_scores.append(class_dice)
                per_class_dice[class_index] = class_dice.detach()
        dice = torch.stack(dice_scores).mean() if dice_scores else cross_entropy.new_tensor(1.0)
        # Binary lesion-vs-background Dice, ignoring which lesion class was predicted.
        with torch.no_grad():
            foreground_probabilities = 1 - probabilities[:, 0]
            foreground_targets = valid_targets > 0
            intersection = (foreground_probabilities * foreground_targets).sum()
            denominator = foreground_probabilities.sum() + foreground_targets.sum()
            foreground_dice = (2 * intersection + 1e-5) / (denominator + 1e-5)
        return cross_entropy + (1 - dice), dice, foreground_dice, per_class_dice

    def forward(self, outputs, batch):
        segmentation_logits = outputs["segmentation_logits"].float()
        segmentation_targets = batch["segmentation"].to(
            segmentation_logits.device,
            non_blocking=True,
        )
        segmentation_valid = batch["segmentation_valid"].to(
            segmentation_logits.device,
            non_blocking=True,
        )
        segmentation_loss, dice, foreground_dice, per_class_dice = self._segmentation_loss(
            segmentation_logits,
            segmentation_targets,
            segmentation_valid,
        )
        total_loss = self.segmentation_weight * segmentation_loss
        return {
            "total": total_loss,
            "segmentation": segmentation_loss,
            "dice": dice,
            "foreground_dice": foreground_dice,
            "per_class_dice": per_class_dice,
        }