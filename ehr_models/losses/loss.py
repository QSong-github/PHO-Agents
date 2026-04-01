import torch
from torch import nn
import torch.nn.functional as F

class TimeAwareLoss(nn.Module):
    def __init__(self, decay_rate=0.1, reward_factor=0.1):
        super(TimeAwareLoss, self).__init__()
        self.bce = nn.BCELoss(reduction='none')
        self.decay_rate = decay_rate
        self.reward_factor = reward_factor

    def forward(self, outcome_pred, outcome_true, los_true):
        los_weights = torch.exp(-self.decay_rate * los_true)  # Exponential decay
        loss_unreduced = self.bce(outcome_pred, outcome_true)

        reward_term = (los_true * torch.abs(outcome_true - outcome_pred)).mean()  # Reward term
        loss = (loss_unreduced * los_weights).mean() - self.reward_factor * reward_term  # Weighted loss
        
        return torch.clamp(loss, min=0)

def get_time_aware_loss(outcome_pred, outcome_true, los_true):
    time_aware_loss = TimeAwareLoss()
    return time_aware_loss(outcome_pred, outcome_true, los_true)


def get_loss(y_pred, y_true, task, time_aware=False):
    if task in ["outcome"]:
        loss = F.binary_cross_entropy(y_pred, y_true[:, 0]) if len(y_true.shape) > 1 else F.binary_cross_entropy(y_pred, y_true)
    elif task == "los":
        loss = F.mse_loss(y_pred, y_true[:, 1])

    # If use time aware loss:
    if task == "outcome" and time_aware:
        loss = get_time_aware_loss(y_pred, y_true[:, 0], y_true[:, 1])
        
    return loss