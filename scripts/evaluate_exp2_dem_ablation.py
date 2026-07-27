from TENet.TENet import TENet
from dataset_edge import BasicDataset
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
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
ABLATION_GROUPS = {
    "RGB_only": {"channels": [1, 2, 3], "in_chans": 3, "desc": "RGB (3ch)"},
    "Spectral_only": {
        "channels": list(range(12)),
        "in_chans": 12,
        "desc": "Spectral (12ch)",
    },
    "Spectral_Slope": {
        "channels": list(range(12)) + [12],
        "in_chans": 13,
        "desc": "Spectral + Slope (13ch)",
    },
    "Spectral_DEM": {
        "channels": list(range(12)) + [13],
        "in_chans": 13,
        "desc": "Spectral + DEM (13ch)",
    },
    "Spectral_Slope_DEM": {
        "channels": list(range(14)),
        "in_chans": 14,
        "desc": "Spectral + Slope + DEM (14ch)",
    },
}
SENTINEL_DIR = str(ROOT / "data" / "sentinel")
CKPT_SOURCE = str(ROOT / "checkpoints_dem_ablation")
BEST_WEIGHTS_DIR = str(ROOT / "best_checkpoints_exp2")
OUTPUT_CSV = str(ROOT / "results" / "exp2_dem_ablation.csv")
IMG_SIZE = 128
THRESHOLD = 0.5

class ChannelSelectDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, channel_indices):
        self.base = base_dataset
        self.ch_idx = channel_indices

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        s["image"] = s["image"][self.ch_idx]
        return s
_GPAT = "|".join(ABLATION_GROUPS.keys())
PAT_DEM = re.compile(rf"TENet_Sentinel_({_GPAT})_mIoU_(\d+)\.pth")

def parse_pth(filename):
    m = PAT_DEM.match(filename)
    return (m.group(1), int(m.group(2))) if m else None

def calculate_metrics(cm):
    TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    eps = 1e-8
    OA = (TP + TN) / (TP + TN + FP + FN + eps)
    P = TP / (TP + FP + eps)
    R = TP / (TP + FN + eps)
    F1 = 2 * P * R / (P + R + eps)
    IoU1 = TP / (TP + FP + FN + eps)
    IoU0 = TN / (TN + FP + FN + eps)
    return {
        "OA": OA * 100,
        "Precision": P * 100,
        "Recall": R * 100,
        "F1_Score": F1 * 100,
        "Landslide_IoU": IoU1 * 100,
        "mIoU": (IoU1 + IoU0) / 2 * 100,
    }

def measure_complexity(model, in_chans, img_size=128, device="cuda"):
    dummy = torch.randn(1, in_chans, img_size, img_size).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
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
    if not os.path.exists(CKPT_SOURCE):
        print(f"  [error] {CKPT_SOURCE}/ not found")
        return
    os.makedirs(BEST_WEIGHTS_DIR, exist_ok=True)
    best = {}
    for f in os.listdir(CKPT_SOURCE):
        if not f.endswith(".pth"):
            continue
        parsed = parse_pth(f)
        if not parsed:
            continue
        group, score = parsed
        if group not in best or score > best[group]["score"]:
            best[group] = {"score": score, "src_file": f}
    if not best:
        print(message)
        return
    print()
    for group in ABLATION_GROUPS:
        if group not in best:
            print(message)
            continue
        info = best[group]
        shutil.copy2(
            os.path.join(CKPT_SOURCE, info["src_file"]),
            os.path.join(BEST_WEIGHTS_DIR, info["src_file"]),
        )
        print(
            f"  [{group:<22}] {ABLATION_GROUPS[group]['desc']:<38} mIoU={info['score']/10000:.4f}"
        )
    print(message)
    print("=" * 80)

def step2_evaluate():
    print("\n" + "=" * 80)
    print(message)
    print("=" * 80)
    if not os.path.exists(BEST_WEIGHTS_DIR):
        print(f"  [error] {BEST_WEIGHTS_DIR}/ not found")
        return
    test_dir = os.path.join(SENTINEL_DIR, "samples_test")
    if not os.path.exists(test_dir):
        print(message)
        return
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    best_weights = {}
    for f in os.listdir(BEST_WEIGHTS_DIR):
        if not f.endswith(".pth"):
            continue
        parsed = parse_pth(f)
        if not parsed:
            continue
        group, score = parsed
        if group not in best_weights or score > best_weights[group][1]:
            best_weights[group] = (os.path.join(BEST_WEIGHTS_DIR, f), score)
    results = []
    complexity_cache = {}
    for group in ABLATION_GROUPS:
        if group not in best_weights:
            print(message)
            continue
        wpath, _ = best_weights[group]
        cfg = ABLATION_GROUPS[group]
        in_chans = cfg["in_chans"]
        ch_idx = cfg["channels"]
        print(message)
        print(f"[{group}]  {cfg['desc']}")
        if in_chans not in complexity_cache:
            tmp = TENet(in_chans=in_chans, num_classes=1, encoder_mode="dual").cuda()
            complexity_cache[in_chans] = measure_complexity(tmp, in_chans, IMG_SIZE)
            del tmp
            torch.cuda.empty_cache()
            pm, fg, lt, fp = complexity_cache[in_chans]
            print(f"  Params={pm}M  FLOPs={fg}G  Lat={lt}ms  FPS={fp}")
        pm, fg, lt, fp = complexity_cache[in_chans]
        try:
            model = TENet(in_chans=in_chans, num_classes=1, encoder_mode="dual").cuda()
            sd = torch.load(wpath, map_location="cpu")
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=True)
            model.eval()
            loader = DataLoader(
                ChannelSelectDataset(BasicDataset(test_dir), ch_idx),
                batch_size=32,
                shuffle=False,
                num_workers=4,
            )
            cm = np.zeros((2, 2))
            with torch.no_grad():
                for b in loader:
                    img = b["image"].cuda()
                    mask = (b["mask"] > 0).long().cpu().numpy().flatten()
                    out, _, _ = model(img)
                    pred = (
                        (torch.sigmoid(out) > THRESHOLD).long().cpu().numpy().flatten()
                    )
                    cm += confusion_matrix(mask, pred, labels=[0, 1])
            met = calculate_metrics(cm)
            results.append(
                {
                    "Group": group,
                    "Description": cfg["desc"],
                    "In_Channels": in_chans,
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
                f"  mIoU={met['mIoU']:.2f}%  F1={met['F1_Score']:.2f}%  "
                f"Precision={met['Precision']:.2f}%  Recall={met['Recall']:.2f}%"
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()
    if not results:
        print("\nNo evaluation results generated.")
        return
    order = {g: i for i, g in enumerate(ABLATION_GROUPS)}
    results.sort(key=lambda x: order.get(x["Group"], 99))
    headers = [
        "Group",
        "Description",
        "In_Channels",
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
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(results)
    print(f"\n{'='*80}")
    print(message)
    print(f"{'='*80}")
    print(f"\n{'Group':<22} {'Ch':>3} {'mIoU':>8} {'F1':>8} {'Params':>8}")
    print("-" * 60)
    for r in results:
        print(
            f"{r['Group']:<22} {r['In_Channels']:>3} "
            f"{r['mIoU (%)']:>7.2f}% {r['F1-Score (%)']:>7.2f}% {r['Params (M)']:>6.2f}M"
        )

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
