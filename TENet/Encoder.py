import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, trunc_normal_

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

class CNNStage(nn.Module):
    def __init__(self, in_ch, out_ch, num_blocks, kernel_size=7, stride=2):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.blocks = nn.Sequential(
            *[CMUNeXtBlock(out_ch, kernel_size) for _ in range(num_blocks)]
        )

    def forward(self, x):
        return self.blocks(self.downsample(x))

class StarFusion(nn.Module):
    def __init__(self, swin_ch, cnn_ch):
        super().__init__()
        self.align = nn.Conv2d(swin_ch, cnn_ch, 1, bias=False)
        self.norm = nn.BatchNorm2d(cnn_ch)
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, trans_fea, conv_fea):
        t = self.align(trans_fea)
        gate = torch.sigmoid(self.norm(t * conv_fea))
        return conv_fea * (1 + gate) + self.gamma * t

class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=7, stride=4, in_chans=3, embed_dim=48):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W

class SRAttention(nn.Module):
    def __init__(self, dim, num_heads=1, sr_ratio=1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.sr_norm(x_)
            kv = self.kv(x_)
        else:
            kv = self.kv(x)
        kv = kv.reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)

class MixFFN(nn.Module):
    def __init__(self, dim, mlp_ratio=2):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x, H, W):
        x = self.fc1(x)
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.dwconv(x)
        x = x.reshape(B, C, N).transpose(1, 2)
        x = self.act(x)
        x = self.fc2(x)
        return x

class MiTBlock(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio, mlp_ratio=2, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SRAttention(dim, num_heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, mlp_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.ffn(self.norm2(x), H, W))
        return x

class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mode = getattr(config, "encoder_mode", "dual")
        self.num_layers = len(config.trans.depths)
        embed_dims = [
            int(config.trans.embed_dim * 2**i) for i in range(self.num_layers)
        ]
        sr_ratios = config.trans.sr_ratios
        dpr = [
            x.item()
            for x in torch.linspace(
                0, config.trans.drop_path_rate, sum(config.trans.depths)
            )
        ]
        self.patch_embeds = nn.ModuleList()
        self.mit_stages = nn.ModuleList()
        self.mit_norms = nn.ModuleList()
        for i in range(self.num_layers):
            in_ch = config.data.in_chans if i == 0 else embed_dims[i - 1]
            ps = 7 if i == 0 else 3
            stride = 4 if i == 0 else 2
            self.patch_embeds.append(
                OverlapPatchEmbed(ps, stride, in_ch, embed_dims[i])
            )
            self.mit_stages.append(
                nn.ModuleList(
                    [
                        MiTBlock(
                            embed_dims[i],
                            config.trans.num_heads[i],
                            sr_ratios[i],
                            config.trans.mlp_ratio,
                            dpr[sum(config.trans.depths[:i]) + j],
                        )
                        for j in range(config.trans.depths[i])
                    ]
                )
            )
            self.mit_norms.append(nn.LayerNorm(embed_dims[i]))
        in_chans = config.data.in_chans
        width = int(64 * config.resnet.width_factor)
        self.root = nn.Sequential(
            nn.Conv2d(in_chans, width * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            CMUNeXtBlock(width * 2),
        )
        ch = [width * 2, width * 4, width * 8, width * 16, width * 32]
        cnn_strides = [2, 2, 2, 2]
        cnn_kernels = [7, 5, 3, 3]
        self.stages = nn.ModuleList(
            [
                CNNStage(
                    ch[i],
                    ch[i + 1],
                    config.resnet.block_units[i],
                    kernel_size=cnn_kernels[i],
                    stride=cnn_strides[i],
                )
                for i in range(4)
            ]
        )
        swin_chs = [
            int(config.trans.embed_dim * 2**i) for i in range(self.num_layers)
        ]
        cnn_fuse_chs = [ch[1], ch[2], ch[3]]
        mit_fuse_chs = [swin_chs[0], swin_chs[1], swin_chs[2]]
        self.fusions = nn.ModuleList(
            [StarFusion(mit_fuse_chs[i], cnn_fuse_chs[i]) for i in range(3)]
        )

    def forward(self, x):
        Trans_features = [None] * self.num_layers
        if self.mode != "cnn":
            trans_x = x
            for i in range(self.num_layers):
                trans_x, H, W = self.patch_embeds[i](trans_x)
                for blk in self.mit_stages[i]:
                    trans_x = blk(trans_x, H, W)
                trans_x = self.mit_norms[i](trans_x)
                B, _, C = trans_x.shape
                trans_x = trans_x.permute(0, 2, 1).reshape(B, C, H, W)
                Trans_features[i] = trans_x
        conv_x = self.root(x)
        en_features = [conv_x]
        conv_x = self.stages[0](conv_x)
        if self.mode == "dual":
            conv_x = self.fusions[0](Trans_features[0], conv_x)
        elif self.mode == "swin":
            conv_x = F.relu(self.fusions[0].align(Trans_features[0]))
        en_features.append(conv_x)
        conv_x = self.stages[1](conv_x)
        if self.mode == "dual":
            conv_x = self.fusions[1](Trans_features[1], conv_x)
        elif self.mode == "swin":
            conv_x = F.relu(self.fusions[1].align(Trans_features[1]))
        en_features.append(conv_x)
        conv_x = self.stages[2](conv_x)
        if self.mode == "dual":
            conv_x = self.fusions[2](Trans_features[2], conv_x)
        elif self.mode == "swin":
            conv_x = F.relu(self.fusions[2].align(Trans_features[2]))
        en_features.append(conv_x)
        conv_x = self.stages[3](conv_x)
        return conv_x, en_features[::-1]
