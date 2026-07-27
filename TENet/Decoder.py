import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class StarBottleneck(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        return x + self.proj(self.fc1(x) * self.fc2(x))

class CMUNeXtBlock(nn.Module):
    def __init__(self, dim, kernel_size=7):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.norm = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 2, dim, 1, bias=False)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.norm(self.dwconv(x)))))

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels=0, upsample=True):
        super().__init__()
        self.up = nn.UpsamplingBilinear2d(scale_factor=2) if upsample else nn.Identity()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.block1 = CMUNeXtBlock(out_channels)
        self.block2 = CMUNeXtBlock(out_channels)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.reduce(x)
        return self.block2(self.block1(x))

class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_skip = config.decoder.n_skip
        head_channels = config.decoder.head_channels
        decoder_channels = config.decoder.decoder_channels
        in_channels = [head_channels] + list(decoder_channels[:-1])
        skip_channels = list(config.decoder.skip_channels)
        if self.n_skip != 0:
            for i in range(4 - self.n_skip):
                skip_channels[3 - i] = 0
        else:
            skip_channels = [0, 0, 0, 0]
        self.conv_more = StarBottleneck(head_channels)
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(in_ch, out_ch, sk_ch)
                for i, (in_ch, out_ch, sk_ch) in enumerate(
                    zip(in_channels, decoder_channels, skip_channels)
                )
            ]
        )
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=2)
        self.out_conv = nn.Conv2d(
            decoder_channels[-1], config.num_classes, kernel_size=1
        )

    def forward(self, x, features=None):
        de_features = []
        x = self.conv_more(x)
        for i, decoder_block in enumerate(self.blocks):
            skip = features[i] if (features is not None and i < self.n_skip) else None
            x = decoder_block(x, skip=skip)
            de_features.append(x)
        out = self.out_conv(self.upsample(x))
        return out, de_features
