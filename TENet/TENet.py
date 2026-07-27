import torch
import torch.nn as nn
import ml_collections
from timm.layers import trunc_normal_
import math
from .Encoder import Encoder
from .Decoder import Decoder
from .Edge import Edge, MFPO

def get_config():
    config = ml_collections.ConfigDict()
    config.num_classes = 1
    config.data = ml_collections.ConfigDict()
    config.data.img_size = 128
    config.data.in_chans = 3
    config.resnet = ml_collections.ConfigDict()
    config.resnet.width_factor = 0.25
    config.resnet.block_units = (2, 2, 4, 2)
    config.trans = ml_collections.ConfigDict()
    config.trans.embed_dim = 48
    config.trans.depths = [2, 2, 2, 2]
    config.trans.num_heads = [1, 2, 4, 8]
    config.trans.sr_ratios = [4, 4, 2, 1]
    config.trans.mlp_ratio = 2.0
    config.trans.drop_path_rate = 0.2
    config.decoder = ml_collections.ConfigDict()
    config.decoder.head_channels = 512
    config.decoder.decoder_channels = (256, 128, 64, 32)
    config.decoder.skip_channels = [256, 128, 64, 32]
    config.decoder.n_skip = 4
    return config

class TENet(nn.Module):
    def __init__(self, in_chans=3, num_classes=1, encoder_mode="dual"):
        super(TENet, self).__init__()
        self.name = "TENet"
        self.config = get_config()
        self.config.data.in_chans = in_chans
        self.config.num_classes = num_classes
        self.config.encoder_mode = encoder_mode
        self.encoders = Encoder(self.config)
        self.decoders = Decoder(self.config)
        self.edge = Edge(self.config)
        self.mfpo = MFPO(self.config)
        self.apply(self._init_weights)

    def forward(self, x):
        en_out_feature, en_features = self.encoders(x)
        de_out_feature, de_features = self.decoders(en_out_feature, en_features)
        edge_feature = self.edge(en_features, de_features)
        mp_out_features = self.mfpo(de_features, edge_feature)
        return de_out_feature, mp_out_features, edge_feature

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
