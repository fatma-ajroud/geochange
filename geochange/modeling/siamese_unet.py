"""The Siamese U-Net of baseline B3: one shared encoder reads both dates, a U-Net decoder
turns what differs into a map of new buildings.

Shape of the network, for patches of rows x columns pixels:

    encoder (one set of weights, used for both dates)
        stage 1   `base` channels, full size       <- stays at full size for tiny buildings
        stage 2   2 x base channels, half size
        stage 3   4 x base channels, quarter size
        stage 4   8 x base channels, eighth size   <- the bottleneck
    fusion at every stage: the features of the two dates are combined
    decoder: from the bottleneck back up to full size, joining the fused features of each
             stage on the way (the skip connections), then one score per pixel.

The encoder is a ResNet-style network (He et al., 2016): each stage is made of residual blocks,
which add their input back to their output so that deep networks train easily. It is trained
from scratch. The decoder and the skip connections follow U-Net (Ronneberger et al., 2015).
Fusion by concatenation or by absolute difference of the features of the two dates follows
Daudt et al. (2018), who call them FC-Siam-conc and FC-Siam-diff.

Our choices, none of them tested yet: the number of stages (four, three shrinking steps instead
of five, so that tiny buildings survive), `base` and `blocks` (small, for a first baseline),
bilinear upsampling in the decoder, batch normalisation, and "both" as the default fusion.

The network gives one score per pixel before the sigmoid (a "logit"). Its last layer starts so
that every pixel gets p = 0.01, the prior of Lin et al. (2017) for rare positives.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

FUSIONS = ("concat", "diff", "both")
STAGES = 4
MULTIPLE = 2 ** (STAGES - 1)  # the patch size must be a multiple of this: three halvings


class ResidualBlock(nn.Module):
    """Two 3 x 3 convolutions whose result is added to the input (the shortcut)."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:  # the shortcut must fit the new shape
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ConvBlock(nn.Sequential):
    """Two 3 x 3 convolutions, each followed by batch normalisation and a ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Encoder(nn.Module):
    """Four stages of residual blocks. Returns the features of every stage, finest first."""

    def __init__(self, base, blocks):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        stages, channels = [], base
        for number in range(STAGES):
            out_channels = base * 2**number
            stride = 1 if number == 0 else 2  # only the first stage keeps the full size
            layers = [ResidualBlock(channels, out_channels, stride)]
            layers += [ResidualBlock(out_channels, out_channels) for _ in range(blocks - 1)]
            stages.append(nn.Sequential(*layers))
            channels = out_channels
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


def fuse(features_a, features_b, fusion):
    """Combine the features of the two dates: stacked, subtracted, or both."""
    difference = torch.abs(features_a - features_b)
    if fusion == "concat":
        return torch.cat([features_a, features_b], dim=1)
    if fusion == "diff":
        return difference
    return torch.cat([features_a, features_b, difference], dim=1)


def fused_channels(channels, fusion):
    return channels * {"concat": 2, "diff": 1, "both": 3}[fusion]


class SiameseUNet(nn.Module):
    """Predict, for two images of the same place, a score per pixel for "a new building here".

    `base` is the number of channels of the first stage (the next ones double it). `blocks` is
    the number of residual blocks per stage. `fusion` is "concat", "diff" or "both". `prior` is
    the probability every pixel gets before any training.
    """

    def __init__(self, base=16, blocks=1, fusion="both", prior=0.01):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        if base < 1 or blocks < 1:
            raise ValueError(f"base and blocks must be at least 1, got {base} and {blocks}")
        if not 0 < prior < 1:
            raise ValueError(f"prior must be between 0 and 1, got {prior}")
        self.base, self.blocks, self.fusion, self.prior = base, blocks, fusion, prior
        channels = [base * 2**number for number in range(STAGES)]
        self.encoder = Encoder(base, blocks)
        self.bottleneck = ConvBlock(fused_channels(channels[-1], fusion), channels[-1])
        self.decoder = nn.ModuleList(
            ConvBlock(
                channels[level + 1] + fused_channels(channels[level], fusion), channels[level]
            )
            for level in reversed(range(STAGES - 1))  # from the stage next to the bottleneck up
        )
        self.head = nn.Conv2d(channels[0], 1, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, math.log(prior / (1 - prior)))

    @property
    def config(self):
        """The settings that rebuild this network: `SiameseUNet(**model.config)`."""
        return {
            "base": self.base,
            "blocks": self.blocks,
            "fusion": self.fusion,
            "prior": self.prior,
        }

    def encode(self, images):
        """Return the features of every encoder stage for a batch of images (batch, 3, rows, cols)."""
        return self.encoder(images)

    def forward(self, image_a, image_b):
        if image_a.shape != image_b.shape:
            raise ValueError(
                f"the two images must have the same shape, got {tuple(image_a.shape)} "
                f"and {tuple(image_b.shape)}"
            )
        rows, columns = image_a.shape[-2:]
        if rows % MULTIPLE or columns % MULTIPLE:
            raise ValueError(
                f"the image size must be a multiple of {MULTIPLE}, got {rows} x {columns}"
            )
        # One pass over both dates stacked in a batch: the same weights, and the same batch
        # statistics in the normalisation layers, for the two dates.
        features = self.encode(torch.cat([image_a, image_b]))
        fused = [fuse(*f.chunk(2), self.fusion) for f in features]
        x = self.bottleneck(fused[-1])
        for block, skip in zip(self.decoder, reversed(fused[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)
