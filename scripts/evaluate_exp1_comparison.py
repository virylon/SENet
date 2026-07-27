import segmentation_models_pytorch as smp
from TENet.TENet import TENet
from dataset_edge import BasicDataset
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
import torch
import numpy as np
import warnings
import gc
import shutil
import csv
import re
from pathlib import Path
import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
DATASETS_CONFIG = {
    "UAV": str(ROOT / "data" / "RGB_Norm" / "UAV"),
    "Planet": str(ROOT / "data" / "RGB_Norm" / "Planet"),
    "Sentinel": str(ROOT / "data" / "RGB_Norm" / "Sentinel"),
}
ALL_DATASETS = ["UAV", "Planet", "Sentinel"]
CKPT_SOURCES = [
    str(ROOT / "best_checkpoints_cross"),
    str(ROOT / "checkpoints_cross"),
    str(ROOT / "checkpoints_baseline_cross"),
    str(ROOT / "checkpoints_benchmark"),
]
BEST_WEIGHTS_DIR = str(ROOT / "best_checkpoints_exp1")
OUTPUT_CSV = str(ROOT / "results" / "exp1_comparison.csv")
IMG_SIZE = 128
THRESHOLD = 0.5
EXPERIMENTS = {}
for name in ALL_DATASETS:
    EXPERIMENTS[f"Single_{name}"] = [name]
EXPERIMENTS["Mixed_All"] = ALL_DATASETS
for test_name in ALL_DATASETS:
    train_names = [n for n in ALL_DATASETS if n != test_name]
    EXPERIMENTS[f"ZeroShot_{'_'.join(train_names)}_test_{test_name}"] = [test_name]
PAT_TENET_VARIANT = re.compile(
    r"(TENet_(?:CNN|Trans|Dual))"
    r"_(Single_\w+|Mixed_All|ZeroShot_.+?)"
    r"_mIoU_(\d+)\.pth"
)
PAT_TENET = re.compile(r"TENet_(Single_\w+|Mixed_All|ZeroShot_.+?)_mIoU_(\d+)\.pth")
PAT_BASELINE_CROSS = re.compile(
    r"([A-Za-z0-9_]+?)_(Single_\w+|Mixed_All|ZeroShot_.+?)_mIoU_(\d+)\.pth"
)
PAT_BENCHMARK = re.compile(
    r"Baseline_([A-Za-z0-9_]+?)_(UAV|Planet|Sentinel)_Epoch\d+_mIoU_(\d+)\.pth"
)

def parse_pth(filename, src_dir):
    src_name = os.path.basename(src_dir)
    if src_name == "best_checkpoints_cross":
        m = PAT_TENET_VARIANT.match(filename)
        if m:
            return m.group(1), m.group(2), int(m.group(3))
        m = PAT_TENET.match(filename)
        if m:
            return "TENet", m.group(1), int(m.group(2))
        m = PAT_BASELINE_CROSS.match(filename)
        if m:
            return m.group(1), m.group(2), int(m.group(3))
    elif src_name == "checkpoints_cross":
        m = PAT_TENET.match(filename)
        if m:
            return "TENet", m.group(1), int(m.group(2))
    elif src_name == "checkpoints_baseline_cross":
        m = PAT_BASELINE_CROSS.match(filename)
        if m:
            return m.group(1), m.group(2), int(m.group(3))
    elif src_name == "checkpoints_benchmark":
        m = PAT_BENCHMARK.match(filename)
        if m:
            return m.group(1), f"Single_{m.group(2)}", int(m.group(3))
    return None

def build_baseline(model_name, in_chans=3, num_classes=2):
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
                    p.kernel_size,
                    p.stride,
                    p.padding,
                    bias=p.bias is not None,
                )
        except BaseException:
            pass
        return model
    if model_name == "TransUNet":
        from baseline.TransUNet.vit_seg_modeling import (
            CONFIGS as ViTCFG,
            VisionTransformer,
        )
        cfg = ViTCFG["R50-ViT-B_16"]
        cfg.patches.grid = (IMG_SIZE // 16, IMG_SIZE // 16)
        model = VisionTransformer(cfg, img_size=IMG_SIZE, num_classes=num_classes)
        try:
            c = model.transformer.embeddings.hybrid_model.root.conv
            if c.in_channels != in_chans:
                model.transformer.embeddings.hybrid_model.root.conv = nn.Conv2d(
                    in_chans,
                    c.out_channels,
                    c.kernel_size,
                    c.stride,
                    c.padding,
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
    raise ValueError(f"Unknown model: {model_name}")

def calculate_metrics(cm):
    TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    eps = 1e-8
    OA = (TP + TN) / (TP + TN + FP + FN + eps)
    P = TP / (TP + FP + eps)
    R = TP / (TP + FN + eps)
    F1 = 2 * P * R / (P + R + eps)
    IoU1 = TP / (TP + FP + FN + eps)
    IoU0 = TN / (TN + FP + FN + eps)
    mIoU = (IoU1 + IoU0) / 2.0
    return {
        "OA": OA * 100,
        "Precision": P * 100,
        "Recall": R * 100,
        "F1_Score": F1 * 100,
        "Landslide_IoU": IoU1 * 100,
        "mIoU": mIoU * 100,
    }

def measure_complexity(
    model, in_chans=3, img_size=128, device="cuda", exclude_prefixes=None
):
    dummy = torch.randn(1, in_chans, img_size, img_size).to(device)
    params_m = (
        sum(
            p.numel()
            for n, p in model.named_parameters()
            if not (
                exclude_prefixes and any(n.startswith(pf) for pf in exclude_prefixes)
            )
        )
        / 1e6
    )
    flops_g = 0.0
    try:
        from thop import profile
        old = sys.stdout
        sys.stdout = open(os.devnull, "w")
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        sys.stdout = old
        flops_g = flops / 1e9
    except BaseException:
        pass
    model.eval()
    with torch.no_grad():
        for _ in range(50):
            model(dummy)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        t = np.zeros(100)
        for i in range(100):
            s.record()
            model(dummy)
            e.record()
            torch.cuda.synchronize()
            t[i] = s.elapsed_time(e)
    lat = t.mean()
    fps = 1000.0 / lat if lat > 0 else 0
    return round(params_m, 2), round(flops_g, 2), round(lat, 2), round(fps, 2)

def step1_extract():
    print("=" * 80)
    print("Step 1: extract best checkpoints")
    print("=" * 80)
    os.makedirs(BEST_WEIGHTS_DIR, exist_ok=True)
    best = {}
    for src_dir in CKPT_SOURCES:
        if not os.path.exists(src_dir):
            print(f"  [skip] {src_dir}/ not found")
            continue
        n = 0
        for f in os.listdir(src_dir):
            if not f.endswith(".pth"):
                continue
            parsed = parse_pth(f, src_dir)
            if not parsed:
                continue
            model, exp, score = parsed
            key = (model, exp)
            if key not in best or score > best[key]["score"]:
                best[key] = {"score": score, "src_dir": src_dir, "src_file": f}
                n += 1
        print(f"  scanned {src_dir}/: {n} updates")
    count = 0
    for model in sorted(set(k[0] for k in best)):
        entries = {k: v for k, v in best.items() if k[0] == model}
        print(message)
        for (m, exp), info in sorted(entries.items()):
            src = os.path.join(info["src_dir"], info["src_file"])
            save_name = f"{m}_{exp}_mIoU_{info['score']}.pth"
            shutil.copy2(src, os.path.join(BEST_WEIGHTS_DIR, save_name))
            count += 1
            print(f"    {exp:<55} mIoU={info['score']/10000:.4f}")
    print(message)
    print("=" * 80)

def step2_evaluate():
    print("\n" + "=" * 80)
    print(message)
    print("=" * 80)
    if not os.path.exists(BEST_WEIGHTS_DIR):
        print(f"  [error] {BEST_WEIGHTS_DIR}/ not found")
        return
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    PAT_BEST = re.compile(r"(.+?)_(Single_\w+|Mixed_All|ZeroShot_.+?)_mIoU_(\d+)\.pth")
    all_weights = {}
    for f in os.listdir(BEST_WEIGHTS_DIR):
        if not f.endswith(".pth"):
            continue
        m = PAT_BEST.match(f)
        if not m:
            continue
        model, exp, score = m.group(1), m.group(2), int(m.group(3))
        key = (model, exp)
        if key not in all_weights or score > all_weights[key][1]:
            all_weights[key] = (os.path.join(BEST_WEIGHTS_DIR, f), score)
    TENET_ENC_MODE = {
        "TENet": "dual",
        "TENet_CNN": "cnn",
        "TENet_Trans": "swin",
        "TENet_Dual": "dual",
    }
    TENET_CNN_EXCLUDE = [
        "encoders.patch_embeds.",
        "encoders.mit_stages.",
        "encoders.mit_norms.",
        "encoders.fusions.",
    ]
    tenet_weights = {k: v for k, v in all_weights.items() if k[0] in TENET_ENC_MODE}
    baseline_weights = {
        k: v for k, v in all_weights.items() if k[0] not in TENET_ENC_MODE
    }
    results = []
    complexity_cache = {}
    if tenet_weights:
        print(f"\nTENet models: {len(tenet_weights)} checkpoints")
        for variant, enc_mode in TENET_ENC_MODE.items():
            if not any(k[0] == variant for k in tenet_weights):
                continue
            excl = TENET_CNN_EXCLUDE if variant == "TENet_CNN" else None
            tmp = TENet(in_chans=3, num_classes=1, encoder_mode=enc_mode).cuda()
            complexity_cache[variant] = measure_complexity(
                tmp, 3, IMG_SIZE, exclude_prefixes=excl
            )
            del tmp
            torch.cuda.empty_cache()
            pm, fg, lt, fp = complexity_cache[variant]
            print(f"  {variant}: Params={pm}M  FLOPs={fg}G  Lat={lt}ms  FPS={fp}")
        for (variant, exp_name), (wpath, _) in sorted(tenet_weights.items()):
            if exp_name not in EXPERIMENTS:
                print(f"  [skip] {exp_name}")
                continue
            enc_mode = TENET_ENC_MODE[variant]
            test_ds = EXPERIMENTS[exp_name]
            print(f"\n  {variant} | {exp_name} | test={test_ds}")
            model = TENet(in_chans=3, num_classes=1, encoder_mode=enc_mode).cuda()
            sd = torch.load(wpath, map_location="cpu")
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=True)
            model.eval()
            pm, fg, lt, fp = complexity_cache.get(
                variant, complexity_cache.get("TENet", (0, 0, 0, 0))
            )
            for ds in test_ds:
                tdir = os.path.join(DATASETS_CONFIG[ds], "samples_test")
                if not os.path.exists(tdir):
                    continue
                loader = DataLoader(
                    BasicDataset(tdir), batch_size=32, shuffle=False, num_workers=4
                )
                cm = np.zeros((2, 2))
                with torch.no_grad():
                    for b in loader:
                        img = b["image"].cuda()
                        mask = (b["mask"] > 0).long().cpu().numpy().flatten()
                        out, _, _ = model(img)
                        pred = (
                            (torch.sigmoid(out) > THRESHOLD)
                            .long()
                            .cpu()
                            .numpy()
                            .flatten()
                        )
                        cm += confusion_matrix(mask, pred, labels=[0, 1])
                met = calculate_metrics(cm)
                results.append(
                    {
                        "Model": variant,
                        "Experiment": exp_name,
                        "Test_Dataset": ds,
                        "Params (M)": pm,
                        "FLOPs (G)": fg,
                        "Latency (ms)": lt,
                        "FPS": fp,
                        "OA (%)": round(met["OA"], 2),
                        "Precision (%)": round(met["Precision"], 2),
                        "Recall (%)": round(met["Recall"], 2),
                        "F1-Score (%)": round(met["F1_Score"], 2),
                        "Landslide_IoU (%)": round(met["Landslide_IoU"], 2),
                        "mIoU (%)": round(met["mIoU"], 2),
                    }
                )
                print(f"    {ds}: mIoU={met['mIoU']:.2f}%  F1={met['F1_Score']:.2f}%")
            del model
            gc.collect()
            torch.cuda.empty_cache()
    if baseline_weights:
        print(f"\nBaselines: {len(baseline_weights)} checkpoints")
        for (model_name, exp_name), (wpath, _) in sorted(baseline_weights.items()):
            if exp_name not in EXPERIMENTS:
                print(f"  [skip] {model_name}/{exp_name}")
                continue
            test_ds = EXPERIMENTS[exp_name]
            print(f"\n  {model_name} | {exp_name} | test={test_ds}")
            try:
                model = build_baseline(model_name, in_chans=3, num_classes=2)
                sd = torch.load(wpath, map_location="cpu")
                sd = {k.replace("module.", ""): v for k, v in sd.items()}
                model.load_state_dict(sd, strict=True)
                model.cuda()
                if model_name not in complexity_cache:
                    complexity_cache[model_name] = measure_complexity(
                        model, 3, IMG_SIZE
                    )
                    pm, fg, lt, fp = complexity_cache[model_name]
                    print(f"    Params={pm}M  FLOPs={fg}G  Lat={lt}ms  FPS={fp}")
                pm, fg, lt, fp = complexity_cache[model_name]
                model.eval()
                for ds in test_ds:
                    tdir = os.path.join(DATASETS_CONFIG[ds], "samples_test")
                    if not os.path.exists(tdir):
                        continue
                    loader = DataLoader(
                        BasicDataset(tdir), batch_size=32, shuffle=False, num_workers=4
                    )
                    cm = np.zeros((2, 2))
                    with torch.no_grad():
                        for b in loader:
                            img = b["image"].cuda()
                            mask = (b["mask"] > 0).long().cpu().numpy().flatten()
                            out = model(img)
                            pred = (
                                torch.argmax(F.softmax(out, dim=1), dim=1)
                                .cpu()
                                .numpy()
                                .flatten()
                            )
                            cm += confusion_matrix(mask, pred, labels=[0, 1])
                    met = calculate_metrics(cm)
                    results.append(
                        {
                            "Model": model_name,
                            "Experiment": exp_name,
                            "Test_Dataset": ds,
                            "Params (M)": pm,
                            "FLOPs (G)": fg,
                            "Latency (ms)": lt,
                            "FPS": fp,
                            "OA (%)": round(met["OA"], 2),
                            "Precision (%)": round(met["Precision"], 2),
                            "Recall (%)": round(met["Recall"], 2),
                            "F1-Score (%)": round(met["F1_Score"], 2),
                            "Landslide_IoU (%)": round(met["Landslide_IoU"], 2),
                            "mIoU (%)": round(met["mIoU"], 2),
                        }
                    )
                    print(
                        f"    {ds}: mIoU={met['mIoU']:.2f}%  F1={met['F1_Score']:.2f}%"
                    )
                del model
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                import traceback
                print(f"    ERROR: {e}")
                traceback.print_exc()
    if not results:
        print("\nNo evaluation results generated.")
        return
    headers = [
        "Model",
        "Experiment",
        "Test_Dataset",
        "Params (M)",
        "FLOPs (G)",
        "Latency (ms)",
        "FPS",
        "OA (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)",
        "Landslide_IoU (%)",
        "mIoU (%)",
    ]
    results.sort(key=lambda x: (x["Model"], x["Experiment"], x["Test_Dataset"]))
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=headers).writeheader()
        csv.DictWriter(f, fieldnames=headers).writerows(results)
    print(f"\n{'='*80}")
    print(message)
    print(f"{'='*80}")
    print(f"\n{'Model':<20} {'Experiment':<55} {'Test':<10} {'mIoU':>8} {'F1':>8}")
    print("-" * 105)
    for r in results:
        print(
            f"{r['Model']:<20} {r['Experiment']:<55} {r['Test_Dataset']:<10} "
            f"{r['mIoU (%)']:>7.2f}% {r['F1-Score (%)']:>7.2f}%"
        )
    mixed = [r for r in results if r["Experiment"] == "Mixed_All"]
    if mixed:
        models_m = sorted(set(r["Model"] for r in mixed))
        ds_cols = sorted(set(r["Test_Dataset"] for r in mixed))
        print(f"\n{'='*80}")
        print(message)
        print(f"{'='*80}")
        table = []
        for mn in models_m:
            row = {"Model": mn}
            vals = []
            for ds in ds_cols:
                hit = [
                    r["mIoU (%)"]
                    for r in mixed
                    if r["Model"] == mn and r["Test_Dataset"] == ds
                ]
                v = hit[0] if hit else float("nan")
                row[ds] = v
                if not np.isnan(v):
                    vals.append(v)
            row["Avg"] = sum(vals) / len(vals) if vals else float("nan")
            table.append(row)
        table.sort(key=lambda x: -x["Avg"])
        col_w = 10
        hdr = (
            f"{'Model':<22}"
            + "".join(f"{ds:>{col_w}}" for ds in ds_cols)
            + f"{'Avg':>{col_w}}  Rank"
        )
        print(hdr)
        print("-" * len(hdr))
        for rank, row in enumerate(table, 1):
            flag = " *" if "TENet" in row["Model"] else ""
            vals_str = "".join(
                f"{row[ds]:>{col_w}.2f}"
                if not np.isnan(row[ds])
                else f"{'--':>{col_w}}"
                for ds in ds_cols
            )
            avg_str = (
                f"{row['Avg']:>{col_w}.2f}"
                if not np.isnan(row["Avg"])
                else f"{'--':>{col_w}}"
            )
            print(f"{row['Model']:<22}{vals_str}{avg_str}  #{rank}{flag}")
        print(f"\n{'='*80}")
        print("Mixed_All dataset ranking (mIoU %)")
        print(f"{'='*80}")
        for ds in ds_cols:
            ds_rows = sorted(
                [(r["Model"], r["mIoU (%)"]) for r in mixed if r["Test_Dataset"] == ds],
                key=lambda x: -x[1],
            )
            print(f"\n  {ds}:")
            for rank, (mn, v) in enumerate(ds_rows, 1):
                flag = " *" if "TENet" in mn else ""
                bar = "#" * int(v / 5)
                print(f"    #{rank:<3} {mn:<22} {v:>6.2f}%  {bar}{flag}")
    print(f"\n{'='*80}")
    print(message)
    for mn in sorted(set(r["Model"] for r in results)):
        vals = [r["mIoU (%)"] for r in results if r["Model"] == mn]
        print(f"  {mn:<22}: {sum(vals)/len(vals):.2f}%  (n={len(vals)})")
    print(f"\n{'='*80}")
    print("Zero-Shot Avg mIoU:")
    for mn in sorted(set(r["Model"] for r in results)):
        zs = [
            r["mIoU (%)"]
            for r in results
            if r["Model"] == mn and r["Experiment"].startswith("ZeroShot")
        ]
        if zs:
            print(f"  {mn:<22}: {sum(zs)/len(zs):.2f}%  (n={len(zs)})")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step", type=int, default=0, help="0=all, 1=extract, 2=evaluate"
    )
    run_args = parser.parse_args()
    if run_args.step in (0, 1):
        step1_extract()
    if run_args.step in (0, 2):
        step2_evaluate()
if __name__ == "__main__":
    main()
