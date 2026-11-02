import torch
import torch.nn as nn

class SimpleAdaptDNN(nn.Module):
    """
    Single DNN

    Source branch:
        x^S -> shared 1D CNN stack -> flatten -> shared TFC -> sigmoid

    Target branch:
        x^T -> shared 1D CNN stack -> flatten -> target-only MFC -> shared TFC -> sigmoid

    Feature vector size:
        [batch_size, final_channels, final_length]

    Flattened vector size:
        [batch_size, final_channels * final_length]
    """

    def __init__(
        self,
        in_channels: int,
        input_length: int,
        conv_channels=(32, 32, 32,32),
        kernel_sizes=(5, 5, 3, 3),
        strides=(1, 1, 1, 1),
    ):
        super().__init__()

        if not (len(conv_channels) == len(kernel_sizes) == len(strides)):
            raise ValueError("conv_channels, kernel_sizes, and strides must have the same length")

        layers = []
        current_channels = in_channels
        current_length = input_length

        # stacked 1D CNN layers
        for out_channels, kernel_size, stride in zip(conv_channels, kernel_sizes, strides):
            if current_length < kernel_size:
                raise ValueError(
                    f"Kernel size {kernel_size} is too large for current sequence length {current_length}"
                )

            layers.append(
                nn.Conv1d(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=0,   # valid cross-correlation, matches paper
                    bias=True,
                )
            )
            layers.append(nn.LeakyReLU(negative_slope=0.01))

            current_length = (current_length - kernel_size) // stride + 1
            current_channels = out_channels

        self.feature_extractor = nn.Sequential(*layers)

        """
        SAVE SIZES 
        """

        # num of out channels from last conv layer
        self.final_channels = current_channels
        # sequence length after all conv operations
        self.final_length = current_length
        #  size after flattening
        self.flat_dim = self.final_channels * self.final_length

        self.mfc = nn.Linear(self.flat_dim, self.flat_dim)
        self.tfc = nn.Linear(self.flat_dim, 1)

        self.relu = nn.LeakyReLU(negative_slope=0.01)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, domain: str):
        """
        x shape: [batch, channels, length]
        domain: 'S' or 'T'
        """
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, channels, length], got {tuple(x.shape)}")

        # Shared CNN stack (Eq(5))
        features = self.feature_extractor(x)              # [B, C_final, L_final] [batch_size, final_channels, final_length]
        flat = torch.flatten(features, start_dim=1)       # [B, flat_dim]

        if domain == "S":
            tfc_input = flat
            mfc_output = None
        elif domain == "T":
            mfc_output = self.relu(self.mfc(flat)) # Eq(6)
            tfc_input = mfc_output
        else:
            raise ValueError("domain must be 'S' or 'T'")

        # Shared TFC output layer + sigmoid
        tfc_linear = self.tfc(tfc_input)                  # [B, 1]
        # tfc_relu = self.relu(tfc_linear)
        soh_hat = self.sigmoid(tfc_linear)

        return {
            "soh_hat": soh_hat,
            "features": features,
            "flat": flat,
            "mfc_output": mfc_output,
            "tfc_input": tfc_input,
            "tfc_linear": tfc_linear,
        }
