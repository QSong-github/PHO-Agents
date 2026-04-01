import torch
from .binary_classification_metrics import get_binary_metrics
from .utils import check_metric_is_better

def get_all_metrics(preds, labels, task, los_info=None):
    # convert preds and labels to tensor if they are ndarray type
    if isinstance(preds, torch.Tensor) == False:
        preds = torch.tensor(preds)
    if isinstance(labels, torch.Tensor) == False:
        labels = torch.tensor(labels)

    if task == "outcome":
        return get_binary_metrics(preds, labels[:, 0]) if len(labels.shape) > 1 else get_binary_metrics(preds, labels)
    else:
        raise ValueError(f"Task not supported: {task}!")