"""
models/cnn.py
─────────────
CNN Architecture for Intel Image Classification.

Input  : 3 × 150 × 150  RGB images
Output : 6 classes  (buildings, forest, glacier, mountain, sea, street)

Architecture
────────────
Block 1 : Conv(3→32)   → BN → ReLU → Conv(32→32)   → BN → ReLU → MaxPool(2) → Dropout2d
Block 2 : Conv(32→64)  → BN → ReLU → Conv(64→64)   → BN → ReLU → MaxPool(2) → Dropout2d
Block 3 : Conv(64→128) → BN → ReLU → Conv(128→128) → BN → ReLU → MaxPool(2) → Dropout2d
Head    : Flatten → FC(128×18×18 → 512) → ReLU → Dropout → FC(512 → 6)

Spatial reduction after 3 × MaxPool(2,2) :  150 → 75 → 37 → 18
"""

import torch
import torch.nn as nn


class IntelCNN(nn.Module):

    def __init__(self, num_classes: int = 6, dropout: float = 0.4):
        super().__init__()

        self.block1 = self._conv_block(3,   32,  dropout)
        self.block2 = self._conv_block(32,  64,  dropout)
        self.block3 = self._conv_block(64,  128, dropout)

        # After 3 × MaxPool(2,2) : 150 → 75 → 37 → 18
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 18 * 18, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    # ── Building block ────────────────────────────────────────────────────
    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout / 2),   # spatial dropout — drops entire feature maps
        )

    # ── Weight initialisation ─────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ── Forward pass ──────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)   # [B, 32,  75,  75]
        x = self.block2(x)   # [B, 64,  37,  37]
        x = self.block3(x)   # [B, 128, 18,  18]
        x = self.classifier(x)  # [B, 6]
        return x


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = IntelCNN(num_classes=6)
    dummy = torch.zeros(4, 3, 150, 150)
    out   = model(dummy)
    print(f"Output shape        : {out.shape}")          # torch.Size([4, 6])
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params    : {total:,}")