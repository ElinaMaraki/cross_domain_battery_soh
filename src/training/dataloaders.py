import torch
from torch.utils.data import Dataset

class SourceDataset(Dataset):
    """
    Labeled source samples.
    x_source shape: [N, C, L]
    y_source shape: [N, 1]
    """
    def __init__(self, x_source: torch.Tensor, y_source: torch.Tensor):
        if len(x_source) != len(y_source):
            raise ValueError("x_source and y_source must have the same number of samples")

        self.x_source = x_source.float()
        self.y_source = y_source.float()

    def __len__(self):
        return len(self.x_source)

    def __getitem__(self, idx):
        return self.x_source[idx], self.y_source[idx]

class TargetDataset(Dataset):
    """
    Unlabeled target samples plus a first-cycle mask.
    x_target shape: [N, C, L]
    first_cycle_mask shape: [N] or [N, 1]
        True means that sample belongs to the first cycle and should be forced toward label 1 in f3.
    """
    def __init__(self, x_target: torch.Tensor, first_cycle_mask: torch.Tensor):
        if len(x_target) != len(first_cycle_mask):
            raise ValueError("x_target and first_cycle_mask must have the same number of samples")

        self.x_target = x_target.float()
        self.first_cycle_mask = first_cycle_mask.bool().view(-1)

    def __len__(self):
        return len(self.x_target)

    def __getitem__(self, idx):
        return self.x_target[idx], self.first_cycle_mask[idx]

def split_source_train_val(
        x_source: torch.Tensor,
        y_source: torch.Tensor,
        train_ratio: float = 2.0 / 3.0,
        seed: int = 42,
):
    """
    Paper says two-thirds of source samples are used for training,
    the rest for validation.
    """
    if len(x_source) != len(y_source):
        raise ValueError("x_source and y_source must have the same number of samples")

    n = len(x_source)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)

    n_train = int(n * train_ratio)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    x_train = x_source[train_idx]
    y_train = y_source[train_idx]
    x_val = x_source[val_idx]
    y_val = y_source[val_idx]

    return x_train, y_train, x_val, y_val

class StudentTargetDataset(Dataset):
    """
    Target samples used for student knowledge distillation.

    teacher_mean is the retained swarm prediction,
    NOT the true target SOH.
    Teacher prediction permanently attached to its corresponding charging curve.

    Data loader will use shuffle = True
    """

    def __init__(
        self,
        x_target: torch.Tensor,
        first_cycle_mask: torch.Tensor,
        teacher_mean: torch.Tensor,
    ):
        if len(x_target) != len(first_cycle_mask):
            raise ValueError(
                "x_target and first_cycle_mask must have "
                "the same number of samples"
            )

        if len(x_target) != len(teacher_mean):
            raise ValueError(
                "x_target and teacher_mean must have "
                "the same number of samples"
            )

        self.x_target = x_target.float()

        self.first_cycle_mask = (
            first_cycle_mask
            .bool()
            .view(-1)
        )

        self.teacher_mean = (
            teacher_mean
            .float()
            .view(-1, 1)
        )

    def __len__(self):
        return len(self.x_target)

    def __getitem__(self, idx):
        return (
            self.x_target[idx],
            self.first_cycle_mask[idx],
            self.teacher_mean[idx],
        )
