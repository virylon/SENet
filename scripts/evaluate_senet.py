from TENet.TENet import TENet
from dataset_edge import BasicDataset
import argparse
import csv
import os
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def calculate_metrics(cm):
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    eps = 1e-8
    oa = (tp + tn) / (tp + tn + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou_fg = tp / (tp + fp + fn + eps)
    iou_bg = tn / (tn + fp + fn + eps)
    miou = (iou_fg + iou_bg) / 2.0
    return {
        "OA": oa * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1_Score": f1 * 100,
        "Landslide_IoU": iou_fg * 100,
        "mIoU": miou * 100,
    }

def load_state_dict(path, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return {k.replace("module.", ""): v for k, v in state.items()}

def evaluate(args):
    device = torch.device(
        args.device
        if torch.cuda.is_available() and args.device.startswith("cuda")
        else "cpu"
    )
    dataset = BasicDataset(args.data_dir)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    model = TENet(
        in_chans=args.in_chans, num_classes=1, encoder_mode=args.encoder_mode
    ).to(device)
    model.load_state_dict(load_state_dict(args.checkpoint, device), strict=True)
    model.eval()
    cm_total = np.zeros((2, 2), dtype=np.float64)
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = (batch["mask"] > 0).long().cpu().numpy().reshape(-1)
            logits, _, _ = model(images)
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            preds = (probs > args.threshold).astype(np.int64)
            cm_total += confusion_matrix(labels, preds, labels=[0, 1])
    metrics = calculate_metrics(cm_total)
    print({k: round(v, 4) for k, v in metrics.items()})
    if args.output_csv:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            writer.writeheader()
            writer.writerow({k: round(v, 4) for k, v in metrics.items()})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", required=True, help="Directory containing samples_test .mat files"
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Path to a SENet .pth checkpoint"
    )
    parser.add_argument("--in-chans", type=int, default=3)
    parser.add_argument(
        "--encoder-mode", default="dual", choices=["dual", "cnn", "swin"]
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output-csv", default=str(ROOT / "results" / "senet_evaluation.csv")
    )
    args = parser.parse_args()
    evaluate(args)
if __name__ == "__main__":
    main()
