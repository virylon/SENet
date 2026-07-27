# SENet Inference and Evaluation Code

This repository contains the model definition and inference/evaluation scripts for SENet.

Training scripts and intermediate experiment logs are not included. The released code is intended to support model inspection, checkpoint loading, prediction, metric calculation, and manuscript-result verification using pretrained checkpoints.

## Main Files

- `TENet/`: SENet model implementation.
- `dataset_edge.py`: dataset loader for `.mat` samples.
- `DiceLoss.py`: loss and metric-related utilities used by the model code.
- `scripts/evaluate_senet.py`: minimal SENet checkpoint evaluation script.
- `scripts/evaluate_exp1_comparison.py`: evaluation script for the main comparison experiment.
- `scripts/evaluate_exp2_dem_ablation.py`: evaluation script for spectral/DEM ablation.
- `scripts/evaluate_exp3_arch_ablation.py`: evaluation script for architecture/supervision ablation.
- `measure_model_complexity.py`: parameter, FLOPs, latency, and FPS evaluation.

## Expected Data Layout

Place datasets and checkpoints under the repository root, for example:

```text
data/
  RGB_Norm/
    UAV/samples_test/
    Planet/samples_test/
    Sentinel/samples_test/
best_checkpoints_exp1/
best_checkpoints_exp2/
best_checkpoints_exp3/
results/
```

## Minimal SENet Evaluation

```bash
python scripts/evaluate_senet.py \
  --data-dir data/RGB_Norm/UAV/samples_test \
  --checkpoint best_checkpoints_exp1/TENet_Dual_Single_UAV_mIoU_6625.pth \
  --in-chans 3 \
  --encoder-mode dual
```

## Notes

Large datasets and pretrained checkpoints should be downloaded separately from the links provided in the manuscript or repository release.
