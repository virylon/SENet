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

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASETS_CONFIG = {
    "UAV": str(ROOT / "data" / "RGB_Norm" / "UAV"),
    "Planet": str(ROOT / "data" / "RGB_Norm" / "Planet"),
    "Sentinel": str(ROOT / "data" / "RGB_Norm" / "Sentinel"),
}
ALL_DATASETS = ["UAV", "Planet", "Sentinel"]
ENCODER_VARIANTS = {
    "CNN": "cnn",
    "Trans": "swin",
    "Dual": "dual",
}
DECODER_TAGS = ["Full", "NoMFPO", "NoEdge", "NoME"]
CKPT_ENCODER = str(ROOT / "checkpoints_tenet_cross")
CKPT_DECODER = str(ROOT / "checkpoints_decoder_ablation")
BEST_WEIGHTS_DIR = str(ROOT / "best_checkpoints_exp3")
OUTPUT_CSV = str(ROOT / "results" / "exp3_arch_ablation.csv")
IMG_SIZE = 128
THRESHOLD = 0.5
EXPERIMENTS = {}
for name in ALL_DATASETS:
    EXPERIMENTS[f"Single_{name}"] = [name]
EXPERIMENTS["Mixed_All"] = ALL_DATASETS
for test_name in ALL_DATASETS:
    train_names = [n for n in ALL_DATASETS if n != test_name]
    EXPERIMENTS[f"ZeroShot_{'_'.join(train_names)}_test_{test_name}"] = [test_name]
TENET_CNN_EXCLUDE = [
    "encoders.patch_embeds.",
    "encoders.mit_stages.",
    "encoders.mit_norms.",
    "encoders.fusions.",
]
_VAR_PAT = "|".join(ENCODER_VARIANTS.keys())
PAT_ENC = re.compile(
    rf"TENet_({_VAR_PAT})"
    r"_(Single_\w+|Mixed_All|ZeroShot_.+?)"
    r"_(AdamW|Adam)_(Cosine|Plateau)"
    r"_mIoU_(\d+)\.pth"
)
_TAG_PAT = "|".join(DECODER_TAGS)
PAT_DEC = re.compile(
    rf"TENet_({_TAG_PAT})" r"_(Single_\w+|Mixed_All|ZeroShot_.+?)" r"_mIoU_(\d+)\.pth"
)

def parse_enc(filename):
    m = PAT_ENC.match(filename)
    return (m.group(1), m.group(2), int(m.group(5))) if m else None

def parse_dec(filename):
    m = PAT_DEC.match(filename)
    return (m.group(1), m.group(2), int(m.group(3))) if m else None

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
    enc_best = {}
    if os.path.exists(CKPT_ENCODER):
        for f in os.listdir(CKPT_ENCODER):
            if not f.endswith(".pth"):
                continue
            parsed = parse_enc(f)
            if not parsed:
                continue
            variant, exp, score = parsed
            key = (variant, exp)
            if key not in enc_best or score > enc_best[key]["score"]:
                enc_best[key] = {"score": score, "src_file": f}
        print(
            f"\n  [encoder] found {len(enc_best)} best checkpoints from {CKPT_ENCODER}/"
        )
        for variant in ENCODER_VARIANTS:
            entries = {k: v for k, v in enc_best.items() if k[0] == variant}
            print(f"    TENet_{variant}: {len(entries)} experiments")
            for (var, exp), info in sorted(entries.items()):
                src = os.path.join(CKPT_ENCODER, info["src_file"])
                dst_name = f"Enc_{var}_{exp}_mIoU_{info['score']}.pth"
                shutil.copy2(src, os.path.join(BEST_WEIGHTS_DIR, dst_name))
                print(f"      {exp:<55} mIoU={info['score']/10000:.4f}")
    else:
        print(f"  [skip] {CKPT_ENCODER}/ not found")
    dec_best = {}
    if os.path.exists(CKPT_DECODER):
        for f in os.listdir(CKPT_DECODER):
            if not f.endswith(".pth"):
                continue
            parsed = parse_dec(f)
            if not parsed:
                continue
            tag, exp, score = parsed
            key = (tag, exp)
            if key not in dec_best or score > dec_best[key]["score"]:
                dec_best[key] = {"score": score, "src_file": f}
        print(
            f"\n  [decoder] found {len(dec_best)} best checkpoints from {CKPT_DECODER}/"
        )
        for tag in DECODER_TAGS:
            entries = {k: v for k, v in dec_best.items() if k[0] == tag}
            if not entries:
                continue
            print(f"    {tag}: {len(entries)} experiments")
            for (t, exp), info in sorted(entries.items()):
                src = os.path.join(CKPT_DECODER, info["src_file"])
                dst_name = f"Dec_{t}_{exp}_mIoU_{info['score']}.pth"
                shutil.copy2(src, os.path.join(BEST_WEIGHTS_DIR, dst_name))
                print(f"      {exp:<55} mIoU={info['score']/10000:.4f}")
    else:
        print(f"  [skip] {CKPT_DECODER}/ not found")
    total = len(enc_best) + len(dec_best)
    print(f"\nCopied {total} best checkpoints -> {BEST_WEIGHTS_DIR}/")
    print("=" * 80)

def step2_evaluate():
    print("\n" + "=" * 80)
    print("Step 2: evaluate accuracy and complexity")
    print("=" * 80)
    if not os.path.exists(BEST_WEIGHTS_DIR):
        print(f"  [error] {BEST_WEIGHTS_DIR}/ not found")
        return
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    PAT_ENC_BEST = re.compile(
        rf"Enc_({'|'.join(ENCODER_VARIANTS.keys())})"
        r"_(Single_\w+|Mixed_All|ZeroShot_.+?)_mIoU_(\d+)\.pth"
    )
    PAT_DEC_BEST = re.compile(
        rf"Dec_({'|'.join(DECODER_TAGS)})"
        r"_(Single_\w+|Mixed_All|ZeroShot_.+?)_mIoU_(\d+)\.pth"
    )
    enc_weights = {}
    dec_weights = {}
    for f in os.listdir(BEST_WEIGHTS_DIR):
        if not f.endswith(".pth"):
            continue
        m = PAT_ENC_BEST.match(f)
        if m:
            var, exp, score = m.group(1), m.group(2), int(m.group(3))
            key = (var, exp)
            if key not in enc_weights or score > enc_weights[key][1]:
                enc_weights[key] = (os.path.join(BEST_WEIGHTS_DIR, f), score)
            continue
        m = PAT_DEC_BEST.match(f)
        if m:
            tag, exp, score = m.group(1), m.group(2), int(m.group(3))
            key = (tag, exp)
            if key not in dec_weights or score > dec_weights[key][1]:
                dec_weights[key] = (os.path.join(BEST_WEIGHTS_DIR, f), score)
    results = []
    complexity_cache = {}
    if enc_weights:
        print(f"\nEncoder ablation: {len(enc_weights)} checkpoints")
        for variant, enc_mode in ENCODER_VARIANTS.items():
            tmp = TENet(in_chans=3, num_classes=1, encoder_mode=enc_mode).cuda()
            excl = TENET_CNN_EXCLUDE if variant == "CNN" else None
            complexity_cache[f"Enc_{variant}"] = measure_complexity(
                tmp, 3, IMG_SIZE, exclude_prefixes=excl
            )
            del tmp
            torch.cuda.empty_cache()
            pm, fg, lt, fp = complexity_cache[f"Enc_{variant}"]
            print(f"  TENet_{variant}: Params={pm}M  FLOPs={fg}G  Lat={lt}ms  FPS={fp}")
        for (variant, exp_name), (wpath, _) in sorted(enc_weights.items()):
            if exp_name not in EXPERIMENTS:
                print(f"  [skip] {variant}/{exp_name}")
                continue
            enc_mode = ENCODER_VARIANTS[variant]
            test_ds = EXPERIMENTS[exp_name]
            print(f"\n  Enc-{variant} | {exp_name} | test={test_ds}")
            try:
                model = TENet(in_chans=3, num_classes=1, encoder_mode=enc_mode).cuda()
                sd = torch.load(wpath, map_location="cpu")
                sd = {k.replace("module.", ""): v for k, v in sd.items()}
                model.load_state_dict(sd, strict=True)
                model.eval()
                pm, fg, lt, fp = complexity_cache[f"Enc_{variant}"]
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
                            "Ablation_Type": "Encoder",
                            "Variant": f"TENet_{variant}",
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
    if dec_weights:
        print(f"\nDecoder ablation: {len(dec_weights)} checkpoints")
        tmp = TENet(in_chans=3, num_classes=1, encoder_mode="dual").cuda()
        complexity_cache["Dec"] = measure_complexity(tmp, 3, IMG_SIZE)
        del tmp
        torch.cuda.empty_cache()
        pm, fg, lt, fp = complexity_cache["Dec"]
        print(
            f"  TENet (dual, shared): Params={pm}M  FLOPs={fg}G  Lat={lt}ms  FPS={fp}"
        )
        for (tag, exp_name), (wpath, _) in sorted(dec_weights.items()):
            if exp_name not in EXPERIMENTS:
                print(f"  [skip] {tag}/{exp_name}")
                continue
            test_ds = EXPERIMENTS[exp_name]
            print(f"\n  Dec-{tag} | {exp_name} | test={test_ds}")
            try:
                model = TENet(in_chans=3, num_classes=1, encoder_mode="dual").cuda()
                sd = torch.load(wpath, map_location="cpu")
                sd = {k.replace("module.", ""): v for k, v in sd.items()}
                model.load_state_dict(sd, strict=True)
                model.eval()
                pm, fg, lt, fp = complexity_cache["Dec"]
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
                            "Ablation_Type": "Decoder",
                            "Variant": f"Dec_{tag}",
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
        "Ablation_Type",
        "Variant",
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
    results.sort(
        key=lambda x: (
            x["Ablation_Type"],
            x["Variant"],
            x["Experiment"],
            x["Test_Dataset"],
        )
    )
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(results)
    print(f"\n{'='*80}")
    print(f"Evaluation complete. {len(results)} records -> {OUTPUT_CSV}")
    print(f"{'='*80}")
    print(
        f"\n{'Type':<10} {'Variant':<18} {'Experiment':<50} {'Test':<10} {'mIoU':>8} {'F1':>8}"
    )
    print("-" * 110)
    for r in results:
        print(
            f"{r['Ablation_Type']:<10} {r['Variant']:<18} {r['Experiment']:<50} "
            f"{r['Test_Dataset']:<10} {r['mIoU (%)']:>7.2f}% {r['F1-Score (%)']:>7.2f}%"
        )
    print(f"\n{'='*80}")
    print("Average mIoU (per Variant):")
    for v in sorted(set(r["Variant"] for r in results)):
        vals = [r["mIoU (%)"] for r in results if r["Variant"] == v]
        t = next(r["Ablation_Type"] for r in results if r["Variant"] == v)
        print(f"  [{t}] {v:<20}: {sum(vals)/len(vals):.2f}%  (n={len(vals)})")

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
