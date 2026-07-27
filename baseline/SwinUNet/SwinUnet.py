from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import copy
import logging
import math
import torch
import torch.nn as nn
import numpy as np
from .SwinTransformer import SwinTransformerSys

logger = logging.getLogger(__name__)
PATCH_SIZE = 4
IN_CHANS = 3
EMBED_DIM = 96
DEPTHS = [2, 2, 6, 2]
DECODER_DEPTHS = [2, 2, 6, 2]
NUM_HEADS = [3, 6, 12, 24]
WINDOW_SIZE = 4
MLP_RATIO = 4.0
QKV_BIAS = True
QK_SCALE = None
APE = False
PATCH_NORM = True
DROP_RATE = 0.0
DROP_PATH_RATE = 0.1
USE_CHECKPOINT = False
PRETRAIN_CKPT = ""

class SwinUnet(nn.Module):
    def __init__(self, img_size=128, num_classes=2, zero_head=False, vis=False):
        super(SwinUnet, self).__init__()
        self.name = "SwinUnet"
        self.img_size = img_size
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.swin_unet = SwinTransformerSys(
            img_size=self.img_size,
            patch_size=PATCH_SIZE,
            in_chans=IN_CHANS,
            num_classes=self.num_classes,
            embed_dim=EMBED_DIM,
            depths=DEPTHS,
            num_heads=NUM_HEADS,
            window_size=WINDOW_SIZE,
            mlp_ratio=MLP_RATIO,
            qkv_bias=QKV_BIAS,
            qk_scale=QK_SCALE,
            drop_rate=DROP_RATE,
            drop_path_rate=DROP_PATH_RATE,
            ape=APE,
            patch_norm=PATCH_NORM,
            use_checkpoint=USE_CHECKPOINT,
        )

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        logits = self.swin_unet(x)
        return logits

    def load_from(self):
        pretrained_path = PRETRAIN_CKPT
        if pretrained_path is not None:
            print("pretrained_path:{}".format(pretrained_path))
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            if "model" not in pretrained_dict:
                print("---start load pretrained modle by splitting---")
                pretrained_dict = {k[17:]: v for k, v in pretrained_dict.items()}
                for k in list(pretrained_dict.keys()):
                    if "output" in k:
                        print("delete key:{}".format(k))
                        del pretrained_dict[k]
                msg = self.swin_unet.load_state_dict(pretrained_dict, strict=False)
                return
            pretrained_dict = pretrained_dict["model"]
            print("---start load pretrained modle of swin encoder---")
            model_dict = self.swin_unet.state_dict()
            full_dict = copy.deepcopy(pretrained_dict)
            for k, v in pretrained_dict.items():
                if "layers." in k:
                    current_layer_num = 3 - int(k[7:8])
                    current_k = "layers_up." + str(current_layer_num) + k[8:]
                    full_dict.update({current_k: v})
            for k in list(full_dict.keys()):
                if k in model_dict:
                    if full_dict[k].shape != model_dict[k].shape:
                        print(
                            "delete:{};shape pretrain:{};shape model:{}".format(
                                k, v.shape, model_dict[k].shape
                            )
                        )
                        del full_dict[k]
            msg = self.swin_unet.load_state_dict(full_dict, strict=False)
        else:
            print("none pretrain")
