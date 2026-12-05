"""
RadarCNN: a small neural network that classifies radar targets.

Inputs:
    image    : micro-Doppler spectrogram  (batch, 1, 128, 128), values 0..1
    features : track features             (batch, n_features), e.g. [speed, RCS] (optional)
Output:
    one score per class (batch, n_classes) -> softmax -> probabilities

Modes:
    "image"    : spectrogram only (version 1)
    "features" : speed + RCS only (no spectrogram), for comparison
    "both"     : spectrogram + features combined (version 2)

Architecture (deliberately small):
    Image branch   : 4 x [Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2] -> global average pool -> 128 values
    Feature branch : Linear -> ReLU -> Linear -> ReLU                    -> 16 values
    Classifier     : concatenate -> Dropout -> Linear                    -> class scores

Modality dropout (optional, "both" mode, training only):
    For a random share of the training samples, one branch is switched off (its output set to 0):
    half of them lose the image, the other half lose the features. The network must then
    decide from speed + RCS alone, or from the image alone. Without this, the image branch
    dominates: at very low SNR a noisy helicopter image "looks like" a fighter and the
    network overrules a speed of 20 m/s that no fighter can fly.

Why small?
  - It trains on a laptop CPU in minutes (no GPU needed for the demo).
  - The final system must run on board an aircraft (Xeon / FPGA, see the sketch).
    About 100k parameters and only standard layers (conv, BN, ReLU, pool, linear)
    can be exported to ONNX and mapped to FPGA tools (Xilinx Vitis AI) later.
"""

import torch
from torch import nn

MODES = ("image", "features", "both")


class ConvBlock(nn.Module):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2 (halves the image size)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class RadarCNN(nn.Module):
    def __init__(self, n_classes: int = 4, mode: str = "image", n_features: int = 2,
                 in_channels: int = 1, widths: tuple[int, ...] = (16, 32, 64, 128),
                 feature_dim: int = 16, dropout: float = 0.3, modality_dropout: float = 0.0):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.modality_dropout = modality_dropout     # share of training samples with one branch switched off
        head_in = 0

        if mode in ("image", "both"):
            layers, ch = [], in_channels
            for w in widths:
                layers.append(ConvBlock(ch, w))
                ch = w
            self.features = nn.Sequential(*layers)       # learns lines, flashes, bands...
            self.pool = nn.AdaptiveAvgPool2d(1)          # works for any input size
            head_in += ch

        if mode in ("features", "both"):
            self.track = nn.Sequential(                  # learns from speed and RCS
                nn.Linear(n_features, feature_dim), nn.ReLU(inplace=True),
                nn.Linear(feature_dim, feature_dim), nn.ReLU(inplace=True),
            )
            head_in += feature_dim

        self.classifier = nn.Sequential(
            nn.Flatten(),                                # (kept so version-1 model files still load)
            nn.Dropout(dropout),                         # reduces overfitting
            nn.Linear(head_in, n_classes),
        )

    def forward(self, image: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        parts = []
        if self.mode in ("image", "both"):
            parts.append(torch.flatten(self.pool(self.features(image)), 1))
        if self.mode in ("features", "both"):
            parts.append(self.track(features))
        if self.mode == "both" and self.training and self.modality_dropout > 0:
            parts = self._drop_one_branch(parts)
        return self.classifier(torch.cat(parts, dim=1))

    def _drop_one_branch(self, parts: list[torch.Tensor]) -> list[torch.Tensor]:
        """Per sample: with probability modality_dropout switch off the image OR the feature branch."""
        n = parts[0].shape[0]
        r = torch.rand(n, device=parts[0].device)
        drop_image = (r < self.modality_dropout / 2).float()[:, None]
        drop_feats = ((r >= self.modality_dropout / 2) & (r < self.modality_dropout)).float()[:, None]
        return [parts[0] * (1 - drop_image), parts[1] * (1 - drop_feats)]

    @torch.no_grad()
    def predict_proba(self, image: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        """Class probabilities (each row sums to 1)."""
        self.eval()
        return torch.softmax(self(image, features), dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import time

    x = torch.rand(8, 1, 128, 128)
    f = torch.rand(8, 2)
    for mode in MODES:
        model = RadarCNN(n_classes=4, mode=mode)
        out = model(x, f)
        model.eval()
        with torch.no_grad():
            for _ in range(5):
                model(x[:1], f[:1])
            t0 = time.perf_counter()
            for _ in range(50):
                model(x[:1], f[:1])
        ms = (time.perf_counter() - t0) / 50 * 1e3
        print(f"mode={mode:<9} parameters={count_parameters(model):>7,}  output={tuple(out.shape)}  "
              f"inference={ms:5.2f} ms/target")
