import torch
import torch.nn as nn

class TinyAdaptStudent(nn.Module):
    """
    Lightweight student model.

    Source:
        x -> CNN -> global pooling -> SOH head

    Target:
        x -> CNN -> global pooling -> small adapter -> SOH head

    The returned dictionary intentionally resembles SimpleAdaptDNN
    so the existing MMD training logic can be reused.

    Same logic as teacher model but making feature space dramatically smaller
    """

    def __init__(
        self,
        in_channels: int = 1,
        feature_dim: int = 32,
        adapter_hidden_dim: int = 16,
    ):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(
                in_channels,
                8,
                kernel_size=5,
                stride=1,
                padding=0,
            ),
            nn.LeakyReLU(negative_slope=0.01),

            nn.Conv1d(
                8,
                16,
                kernel_size=3,
                stride=2,
                padding=0,
            ),
            nn.LeakyReLU(negative_slope=0.01),

            nn.Conv1d(
                16,
                feature_dim,
                kernel_size=3,
                stride=2,
                padding=0,
            ),
            nn.LeakyReLU(negative_slope=0.01),
        )

        # [B, feature_dim, L] -> [B, feature_dim, 1]
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Small target-domain transformation.
        self.mfc = nn.Sequential(
            nn.Linear(feature_dim, adapter_hidden_dim),
            nn.LeakyReLU(negative_slope=0.01),

            nn.Linear(adapter_hidden_dim, feature_dim),
            nn.LeakyReLU(negative_slope=0.01),
        )

        self.tfc = nn.Linear(feature_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, domain: str):

        if x.ndim != 3:
            raise ValueError(
                f"Expected [batch, channels, length], "
                f"got {tuple(x.shape)}"
            )

        features = self.feature_extractor(x)

        # [B, C, L] -> [B, C]
        """!! flatten in teacher !!"""
        pooled = self.global_pool(features).squeeze(-1)

        if domain == "S":
            # Source representation goes directly to SOH head.
            mfc_output = None
            tfc_input = pooled

        elif domain == "T":
            # Target representation is adapted first.
            mfc_output = self.mfc(pooled)
            tfc_input = mfc_output

        else:
            raise ValueError("domain must be 'S' or 'T'")

        tfc_linear = self.tfc(tfc_input)
        soh_hat = self.sigmoid(tfc_linear)

        return {
            "soh_hat": soh_hat,
            "features": features,

            # Name same as swarm so existing MMD can use it.
            "flat": pooled,

            "mfc_output": mfc_output,
            "tfc_input": tfc_input,
            "tfc_linear": tfc_linear,
        }

def count_trainable_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
