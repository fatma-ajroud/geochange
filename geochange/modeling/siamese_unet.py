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

The hybrid: with `transformer_layers` above 0, the deepest features of the two dates go through
a Transformer (`JointTransformer`) before they are fused. Every position of both dates looks at
every position of both dates, so the network can compare a spot with the same spot at the other
date and with the rest of the image, which convolutions of a few pixels cannot. The two dates
are put in one sequence, as in BIT (Chen et al., 2021, arXiv 2103.00208); BIT shortens each
date to a few tokens first, here every position of the deepest stage is a token (1,024 per date
for a 256 x 256 patch). With 0 layers nothing is added and the network is exactly baseline B3.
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


def sinusoidal_positions(rows, columns, dim, temperature=10000.0):
    """A fixed code for every position of a grid: (rows * columns, dim), read row by row.

    The sines and cosines of Vaswani et al. (2017), applied twice as in DETR (Carion et al.,
    2020): the first half of the channels codes the row, the second half the column. The code
    of a position does not depend on the size of the grid, so the same code serves a 32 x 32
    grid and the 64 x 64 grid of an image enlarged twice. Sines first, then cosines, in each
    half (Vaswani interleaves them; it is the same code with the channels in another order).
    """
    if dim % 4:
        raise ValueError(
            f"the width must be a multiple of 4 (a half for rows and a half for columns, each "
            f"in sines and cosines), got {dim}"
        )
    quarter = dim // 4
    frequencies = temperature ** (-torch.arange(quarter) / quarter)

    def code(count):
        angles = torch.arange(count)[:, None] * frequencies[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=1)  # (count, dim // 2)

    by_row = code(rows)[:, None, :].expand(rows, columns, dim // 2)
    by_column = code(columns)[None, :, :].expand(rows, columns, dim // 2)
    return torch.cat([by_row, by_column], dim=-1).reshape(rows * columns, dim)


class JointTransformer(nn.Module):
    """Let every position of both dates look at every position of both dates.

    Takes the feature maps of the two dates, (batch, dim, rows, columns) each, and gives back
    two maps of the same shape. Each position becomes a token: its features plus a code for
    where it is (`sinusoidal_positions`) plus a learned vector for which date it comes from.
    The tokens of both dates form one sequence, which goes through `layers` Transformer layers
    (self-attention, then a small network applied to each token, each with a shortcut that adds
    its input back). Layers are "pre-norm": normalisation comes before each step, not after
    (Xiong et al., 2020), as in ViT (Dosovitskiy et al., 2021), which also gives the feed-forward
    width of 4 x dim and the GELU. The codes stay in the tokens, as in ViT.

    Choices of ours, none of them tested: no dropout (baseline B3 has none either), the date
    vectors starting at the scale of the position code (a normal law, standard deviation 1),
    no final normalisation (the output stays at the scale of the convolutional features).
    """

    def __init__(self, dim, layers, heads):
        super().__init__()
        if layers < 1:
            raise ValueError(f"a Transformer needs at least 1 layer, got {layers}")
        if heads < 1:
            raise ValueError(f"a Transformer needs at least 1 head, got {heads}")
        if dim % heads:
            raise ValueError(f"the number of heads must divide the width {dim}, got {heads}")
        self.dates = nn.Embedding(2, dim)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim,
                heads,
                dim_feedforward=4 * dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )

    def forward(self, features_a, features_b):
        batch, dim, rows, columns = features_a.shape
        positions = sinusoidal_positions(rows, columns, dim).to(features_a)
        tokens = [
            maps.flatten(2).transpose(1, 2) + positions + self.dates.weight[date].to(maps)
            for date, maps in enumerate((features_a, features_b))
        ]  # (batch, rows * columns, dim) each, read row by row
        x = torch.cat(tokens, dim=1)
        for layer in self.layers:
            x = layer(x)
        return [
            half.transpose(1, 2).reshape(batch, dim, rows, columns) for half in x.chunk(2, dim=1)
        ]


class SiameseUNet(nn.Module):
    """Predict, for two images of the same place, a score per pixel for "a new building here".

    `base` is the number of channels of the first stage (the next ones double it). `blocks` is
    the number of residual blocks per stage. `fusion` is "concat", "diff" or "both". `prior` is
    the probability every pixel gets before any training. `transformer_layers` is the number of
    Transformer layers at the deepest stage (0: none, baseline B3) and `transformer_heads` the
    number of attention heads of each; the Transformer is as wide as the deepest stage, 8 x base.
    """

    def __init__(
        self,
        base=16,
        blocks=1,
        fusion="both",
        prior=0.01,
        transformer_layers=0,
        transformer_heads=4,
    ):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        if base < 1 or blocks < 1:
            raise ValueError(f"base and blocks must be at least 1, got {base} and {blocks}")
        if not 0 < prior < 1:
            raise ValueError(f"prior must be between 0 and 1, got {prior}")
        if transformer_layers < 0:
            raise ValueError(f"transformer_layers must be at least 0, got {transformer_layers}")
        if transformer_heads < 1:
            raise ValueError(f"transformer_heads must be at least 1, got {transformer_heads}")
        self.base, self.blocks, self.fusion, self.prior = base, blocks, fusion, prior
        self.transformer_layers, self.transformer_heads = transformer_layers, transformer_heads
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
        # Built last, so that the convolutional part draws the same starting weights with or
        # without the Transformer for the same seed.
        self.transformer = (
            JointTransformer(channels[-1], transformer_layers, transformer_heads)
            if transformer_layers
            else None
        )

    @property
    def config(self):
        """The settings that rebuild this network: `SiameseUNet(**model.config)`.

        A network without the Transformer has the settings it had before the Transformer
        existed, so that checkpoints and run settings of baseline B3 stay comparable.
        """
        config = {
            "base": self.base,
            "blocks": self.blocks,
            "fusion": self.fusion,
            "prior": self.prior,
        }
        if self.transformer_layers:
            config["transformer_layers"] = self.transformer_layers
            config["transformer_heads"] = self.transformer_heads
        return config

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
        if self.transformer is not None:  # only the deepest stage, where the grid is smallest
            deepest_a, deepest_b = self.transformer(*features[-1].chunk(2))
            features[-1] = torch.cat([deepest_a, deepest_b])
        fused = [fuse(*f.chunk(2), self.fusion) for f in features]
        x = self.bottleneck(fused[-1])
        for block, skip in zip(self.decoder, reversed(fused[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)
