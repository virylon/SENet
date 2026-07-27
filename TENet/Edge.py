import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.utils import _pair
import numpy as np
import math

class GatedSpatialConv2d(_ConvNd):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=False,
    ):
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        super(GatedSpatialConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            False,
            _pair(0),
            groups,
            bias,
            "zeros",
        )
        self._gate_conv = nn.Sequential(
            nn.BatchNorm2d(in_channels + 1),
            nn.Conv2d(in_channels + 1, in_channels + 1, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels + 1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, input_features, gating_features):
        alphas = self._gate_conv(torch.cat([input_features, gating_features], dim=1))
        input_features = input_features * (alphas + 1)
        return F.conv2d(
            input_features,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class Edge(nn.Module):
    def __init__(self, config):
        super(Edge, self).__init__()
        self.skip_channels = config.decoder.skip_channels
        self.n_skip = config.decoder.n_skip
        self.gate_layers = nn.ModuleList()
        self.upsample_layers = nn.ModuleList()
        self.conv1x1_layers = nn.ModuleList()
        self.convto1_layers = nn.ModuleList()
        for i in range(self.n_skip):
            upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            conv1x1 = nn.Conv2d(
                self.skip_channels[i], int(self.skip_channels[i] / 2), kernel_size=1
            )
            convto1 = nn.Conv2d(self.skip_channels[i], 1, kernel_size=1)
            gate = GatedSpatialConv2d(
                int(self.skip_channels[i] / 2), int(self.skip_channels[i] / 2)
            )
            self.upsample_layers.append(upsample)
            self.conv1x1_layers.append(conv1x1)
            self.convto1_layers.append(convto1)
            self.gate_layers.append(gate)
        self.fuse = nn.Conv2d(int(self.skip_channels[-1] / 2), 1, kernel_size=1)

    def forward(self, en_features, de_features):
        features = [de_features[0]] + en_features
        edge_features = []
        for i in range(self.n_skip):
            f_deep = self.upsample_layers[i](features[i])
            f_shallow = self.upsample_layers[i](features[i + 1])
            f_deep = self.convto1_layers[i](f_deep)
            f_shallow = self.conv1x1_layers[i](f_shallow)
            f_edge = self.gate_layers[i](f_shallow, f_deep)
            features[i + 1] = f_edge
            edge_features.append(f_edge)
        edge = self.fuse(f_edge)
        return edge

class MFPO(nn.Module):
    def __init__(self, config):
        super(MFPO, self).__init__()
        self.skip_channels = list(config.decoder.skip_channels)[::-1]
        self.n_skip = config.decoder.n_skip
        self.downsample_layers = nn.ModuleList()
        self.expand_layers = nn.ModuleList()
        self.reduce_layers = nn.ModuleList()
        self.out_layers = nn.ModuleList()
        self.out_upsample_layers = nn.ModuleList()
        for i in range(self.n_skip):
            downsample = nn.AvgPool2d(kernel_size=2, stride=2)
            expand = nn.Conv2d(1, int(self.skip_channels[i] / 2), kernel_size=1)
            reduce = nn.Conv2d(
                self.skip_channels[i], int(self.skip_channels[i] / 2), kernel_size=1
            )
            out = nn.Conv2d(self.skip_channels[i], 1, kernel_size=1)
            out_upsample = nn.Upsample(
                config.data.img_size, mode="bilinear", align_corners=True
            )
            self.downsample_layers.append(downsample)
            self.expand_layers.append(expand)
            self.reduce_layers.append(reduce)
            self.out_layers.append(out)
            self.out_upsample_layers.append(out_upsample)

    def forward(self, de_features, edge):
        features = de_features + [edge]
        features.reverse()
        out_features = []
        mfpo_features = []
        for i in range(self.n_skip):
            f_edge = features[i]
            f_edge_rev = torch.ones_like(f_edge) - torch.sigmoid(f_edge)
            f_edge_rev = self.expand_layers[i](f_edge_rev)
            f_edge_rev = self.downsample_layers[i](f_edge_rev)
            f_decoder = features[i + 1]
            f_decoder = self.reduce_layers[i](f_decoder)
            f_cat = torch.cat([f_edge_rev, f_decoder], dim=1)
            f_out = self.out_layers[i](f_cat)
            features[i + 1] = f_out
            mfpo_features.append(f_out)
            f_out_upsample = self.out_upsample_layers[i](f_out)
            out_features.append(f_out_upsample)
        return out_features
