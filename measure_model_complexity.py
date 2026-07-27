import segmentation_models_pytorch as smp
from TENet.TENet import TENet
import gc
import warnings
import csv
import numpy as np
import torch.nn as nn
import torch
from pathlib import Path
import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
IMG_SIZE = 128
IN_CHANS = 3
OUTPUT_CSV = str(ROOT / "results" / "model_complexity.csv")
TENET_CNN_EXCLUDE = [
    "encoders.patch_embeds.",
    "encoders.mit_stages.",
    "encoders.mit_norms.",
    "encoders.fusions.",
]

def build_model(model_name, in_chans=3, num_classes=2):
    smp_models = [
        "Unet",
        "UnetPlusPlus",
        "MAnet",
        "Linknet",
        "FPN",
        "PSPNet",
        "DeepLabV3",
        "DeepLabV3Plus",
        "PAN",
    ]
    if model_name in smp_models:
        return getattr(smp, model_name)(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=in_chans,
            classes=num_classes,
        )
    if model_name == "SwinUnet":
        from baseline.SwinUNet.SwinUnet import SwinUnet
        model = SwinUnet(img_size=IMG_SIZE, num_classes=num_classes)
        try:
            p = model.swin_unet.patch_embed.proj
            if p.in_channels != in_chans:
                model.swin_unet.patch_embed.proj = nn.Conv2d(
                    in_chans,
                    p.out_channels,
                    kernel_size=p.kernel_size,
                    stride=p.stride,
                    padding=p.padding,
                    bias=p.bias is not None,
                )
        except BaseException:
            pass
        return model
    if model_name == "TransUNet":
        from baseline.TransUNet.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
        from baseline.TransUNet.vit_seg_modeling import VisionTransformer
        cfg = CONFIGS_ViT_seg["R50-ViT-B_16"]
        cfg.patches.grid = (IMG_SIZE // 16, IMG_SIZE // 16)
        model = VisionTransformer(cfg, img_size=IMG_SIZE, num_classes=num_classes)
        try:
            c = model.transformer.embeddings.hybrid_model.root.conv
            if c.in_channels != in_chans:
                model.transformer.embeddings.hybrid_model.root.conv = nn.Conv2d(
                    in_chans,
                    c.out_channels,
                    kernel_size=c.kernel_size,
                    stride=c.stride,
                    padding=c.padding,
                    bias=c.bias is not None,
                )
        except BaseException:
            pass
        return model
    if model_name == "UCTransNet":
        from baseline.UCTrans.UCTransNet import UCTransNet, get_CTranS_config
        return UCTransNet(
            get_CTranS_config(),
            n_channels=in_chans,
            n_classes=num_classes,
            img_size=IMG_SIZE,
        )
    if model_name == "UNext":
        from baseline.UNext import UNext
        return UNext(num_classes=num_classes, input_channels=in_chans)
    if model_name == "DSTransUNet":
        from einops import rearrange
        import baseline.DSTransUNet.module as ds_module
        ds_module.rearrange = rearrange
        from baseline.DSTransUNet.DS_TransUNet import DSTransUNet
        return DSTransUNet(dim=128, n_class=num_classes, in_ch=in_chans)
    if model_name == "MAUnet":
        from baseline.MAUnet import MAUnet
        return MAUnet(n_channels=in_chans, n_classes=num_classes)
    if model_name == "AttUnet":
        from baseline.AttUnet import AttUnet
        return AttUnet(n_channels=in_chans, n_classes=num_classes)
    if model_name == "CMUNeXt":
        from baseline.CMUNeXt import CMUNeXt
        return CMUNeXt(input_channel=in_chans, num_classes=num_classes)
    if model_name in ("TENet", "TENet_Dual"):
        return TENet(in_chans=in_chans, num_classes=1, encoder_mode="dual")
    if model_name == "TENet_CNN":
        return TENet(in_chans=in_chans, num_classes=1, encoder_mode="cnn")
    if model_name == "TENet_Trans":
        return TENet(in_chans=in_chans, num_classes=1, encoder_mode="swin")
    raise ValueError(f"Unknown model: {model_name}")

def count_effective_params(model, exclude_prefixes=None):
    total = 0
    excluded = 0
    for name, param in model.named_parameters():
        n = param.numel()
        if exclude_prefixes and any(name.startswith(p) for p in exclude_prefixes):
            excluded += n
        else:
            total += n
    return total, excluded

def measure(model, in_chans=3, img_size=128, device="cuda", exclude_prefixes=None):
    dummy = torch.randn(1, in_chans, img_size, img_size).to(device)
    effective_params, excluded_params = count_effective_params(model, exclude_prefixes)
    params_m = effective_params / 1e6
    flops_g = 0.0
    try:
        from thop import profile
        old_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        sys.stdout = old_stdout
        flops_g = flops / 1e9
    except BaseException:
        pass
    model.eval()
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy)
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        timings = np.zeros(100)
        for i in range(100):
            starter.record()
            _ = model(dummy)
            ender.record()
            torch.cuda.synchronize()
            timings[i] = starter.elapsed_time(ender)
    lat = timings.mean()
    fps = 1000.0 / lat if lat > 0 else 0
    return (
        round(params_m, 2),
        round(flops_g, 2),
        round(lat, 2),
        round(fps, 2),
        excluded_params,
    )

def main():
    ALL_MODELS = [
        "TENet",
        "TENet_CNN",
        "TENet_Trans",
        "TENet_Dual",
        "Unet",
        "UnetPlusPlus",
        "MAnet",
        "Linknet",
        "FPN",
        "PSPNet",
        "DeepLabV3",
        "DeepLabV3Plus",
        "PAN",
        "SwinUnet",
        "TransUNet",
        "UCTransNet",
        "UNext",
        "DSTransUNet",
        "MAUnet",
        "AttUnet",
        "CMUNeXt",
    ]
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    results = []
    print(
        f"{'Model':<20} {'Params_M':>10} {'FLOPs_G':>10} {'Latency_ms':>12} {'FPS':>8} {'Excluded':>12}"
    )
    print("-" * 75)
    for model_name in ALL_MODELS:
        try:
            model = build_model(model_name, in_chans=IN_CHANS).cuda()
            exclude = TENET_CNN_EXCLUDE if model_name == "TENet_CNN" else None
            pm, fg, lt, fp, excl = measure(
                model, IN_CHANS, IMG_SIZE, exclude_prefixes=exclude
            )
            results.append(
                {
                    "Model": model_name,
                    "Params_M": pm,
                    "FLOPs_G": fg,
                    "Latency_ms": lt,
                    "FPS": fp,
                }
            )
            excl_str = f"{excl/1e6:.2f}M" if excl > 0 else "-"
            print(
                f"{model_name:<20} {pm:>10.2f} {fg:>10.2f} {lt:>12.2f} {fp:>8.2f} {excl_str:>12}"
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"{model_name:<20} ERROR: {e}")
    if results:
        headers = ["Model", "Params_M", "FLOPs_G", "Latency_ms", "FPS"]
        results.sort(key=lambda x: x["Params_M"])
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(results)
        print(f"\n{'='*75}")
        print(f"Done! {len(results)} models -> {OUTPUT_CSV}")
        print(f"{'='*75}")
if __name__ == "__main__":
    main()
