# M²oE²-mLoRA for SMART-DS Load Forecasting

Training and evaluation code for the SMART-DS 590-profile experiments, including the M²oE² base model, **M²oE²-mLoRA**, ablation studies, and forecasting benchmarks.

The mLoRA configuration uses 15 adapter groups, rank 512, alpha 512, and a frozen M²oE² backbone.

## Table 1. Forecasting performance and computational cost

Results reported in Table I of the paper.

| Model | MSE (10⁻³) | RMSE | MAE | WAPE (%) | CRPS | QS | WS₉₀ | WS₅₀ | Time (ms/forecast) | Storage (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARIMA + Fourier | 5.47 | 8.79 | 3.26 | 8.19 | 2.45 | 1.10 | 20.96 | 11.16 | 6.86* | **0.18** |
| CNN-GRU | 3.92 | 6.58 | 2.37 | 5.95 | 1.75 | 0.79 | 15.52 | 7.79 | **0.04** | 0.33 |
| TimesFM-2.5 zero shot | 3.74 | 7.22 | 2.35 | 5.91 | 1.80 | 0.83 | 17.72 | 8.03 | 4.92 | 882.30 |
| iTransformer | 3.69 | 6.22 | 2.14 | 5.37 | 1.67 | 0.77 | 16.99 | 7.42 | 0.06 | 18.77 |
| LSTM | 3.51 | 4.90 | 1.77 | 4.45 | 1.31 | 0.59 | 11.88 | 5.84 | 0.10 | 0.79 |
| GRU | 3.49 | 5.44 | 1.98 | 4.97 | 1.48 | 0.68 | 14.26 | 6.57 | 0.06 | 0.60 |
| PatchTST | 3.35 | 5.43 | 1.87 | 4.68 | 1.45 | 0.68 | 15.36 | 6.44 | **0.04** | 2.32 |
| Chronos-2 zero shot | 3.21 | 6.16 | 2.02 | 5.07 | 1.48 | 0.67 | 12.59 | 6.61 | 10.15 | 455.77 |
| DeepAR | 3.18 | 5.08 | 1.71 | 4.28 | 1.45 | 0.72 | 12.78 | 6.98 | 11.62 | 0.77 |
| TimesFM-2.5 + LoRA | 3.15 | 5.32 | 1.73 | 4.35 | 1.37 | 0.64 | 14.99 | 6.07 | 4.93 | 882.30 |
| M²oE² | 2.98 | 4.87 | 1.79 | 4.49 | 1.32 | 0.59 | 11.29 | 5.90 | 0.08 | 0.40 |
| M²oE²-mLoRA | **2.72** | **4.50** | **1.60** | **4.16** | **1.18** | **0.48** | **11.01** | **5.54** | 0.11 | 0.58 |

MSE uses each customer's training load range and is reported in units of 10⁻³. RMSE, MAE, CRPS, QS, WS₉₀, and WS₅₀ are in kW; WAPE is reported in percent. Time is in ms/forecast and storage is in MiB. Bold formatting follows the paper.

Accuracy is evaluated on the full December test set. Time is the median processing time divided by 4,130 daily forecasts from December 3–9, with each forecast covering 24 hours. Neural models are evaluated on an NVIDIA Tesla T4. \*ARIMA is evaluated on an Intel Xeon CPU with two configured threads and is excluded from GPU speed comparisons. Storage includes the forecasting model and required static routing data; one MiB equals 2²⁰ bytes.

## Download the source code

[Download the complete source package](SMARTDS590_mLoRA_Code.zip). Extract the archive under the repository's `code/` directory to obtain `code/SMARTDS590/`, then follow the commands below.

## Code organization

| Directory | Contents |
|---|---|
| `models/` | Base training, mLoRA training and evaluation, clustering, data loaders, and shared model definitions |
| `ablations/no_decoder_mlp/` | Base model with a linear decoder instead of the decoder MLP |
| `ablations/components/` | Per-cluster trunk LoRA and output-head LoRA comparisons |
| `ablations/original_bank_hard_soft/` | Hard/soft evaluation using the saved mLoRA adapter bank |
| `benchmarks/faithful/` | LSTM and GRU training/evaluation |
| `benchmarks/classified_suite/` | CNN-GRU, DeepAR, iTransformer, PatchTST, Chronos-2, and TimesFM-2.5 |
| `benchmarks/arima_fourier_v5/` | ARIMA + Fourier |
| `evaluation/probability/` | CRPS, QS, Winkler scores, interval coverage, and table export |
| `evaluation/efficiency/` | Inference time and model-storage measurements |

Source filenames are retained for consistent imports and checkpoint references. Data and output paths are configured through environment variables or command-line arguments.

## Data download

Download SMART-DS from the [official OEDI dataset record](https://data.openei.org/submissions/2981) or the [public data browser](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=SMART-DS/). The [AWS registry](https://registry.opendata.aws/oedi-data-lake/) provides anonymous access to `s3://oedi-data-lake/SMART-DS/`.

See [DATA.md](DATA.md) for download commands and the prepared input format used by these experiments.

## Environment and inputs

Use Python 3.11/3.12 and a CUDA-capable GPU for neural model training. Each benchmark package includes its dependency requirements. Use separate environments where package requirements differ.

For the base and mLoRA source files, install a compatible PyTorch build and the scientific Python dependencies:

```bash
python -m pip install torch numpy pandas scipy scikit-learn matplotlib tqdm
```

The scripts use a working project directory named `Load_Forcasting`. Set `PROJECT_ROOT` to its absolute path and `RELEASE_ROOT` to this directory:

```bash
export PROJECT_ROOT=/absolute/path/to/Load_Forcasting
export RELEASE_ROOT=/absolute/path/to/M2oE2_load_forecast/code/SMARTDS590
export SDS_FULL_CSV="$PROJECT_ROOT/smartds_balanced/smartds_2018_AUS_P3U_subset_hourly.csv"
export SDS_MONTHLY_K7_GMM_CSV="$PROJECT_ROOT/smartds_590_p95ge4_balanced_highload/profile_gmm_monthlymeans_590_minmax_k8_tied_seed42.csv"
```

Place the Python files from `models/` in the working project root, or create a separate project workspace with those files and the required data directories. The main runners resolve project inputs relative to the current working directory.

Required SMART-DS inputs include:

- `smartds_balanced/smartds_2018_AUS_P3U_subset_hourly.csv`; `SDS_FULL_CSV` can select another location.
- Under `smartds_590_p95ge4_balanced_highload/`: `selected_590_profiles.csv`, `split_590_p95ge4_balanced_highload_seed42.csv`, and the `profile_gmm_monthlymeans_590_minmax_k8_tied_seed42` artifacts (`.csv`, `.npz`, and `.meta.json`, as required by the runner).
- For experiments using an existing base: `base_scaler_ablation/base_590_piecewise_q05q95_k8_dow_epoch200/mse.pt` and its `config.json` within the same scope directory.
- For benchmark and ablation evaluation: the generated benchmark cache, saved adapter assignments, and the corresponding trained checkpoints.

Data, pretrained checkpoints, and generated prediction caches are external inputs. The source packages retain checks for profile order, forecast origins, preprocessing, and checkpoint compatibility.

The chronological split is January–October 2018 for training, November for validation, and December for testing. Forecasts cover the next 24 hours from daily origins. CommonRef MSE normalizes each raw prediction error by that profile's January–October load range. RMSE and MAE use raw kW. Evaluation code returns WAPE as a ratio; Table 1 reports it as a percentage (ratio × 100).

## Base model

From the working project root:

```bash
cd "$PROJECT_ROOT"
ONCOR_FORCE_RETRAIN=1 SDS_CALENDAR_MODE=dow \
  python -u Run_590_Base_PiecewiseK8_DOW_Ablation.py
```

This trains the base with the decoder MLP, the fixed K8 base grouping, piecewise load scaling, and day-of-week features. The default training budget is 200 epochs. Outputs are saved under `smartds_590_p95ge4_balanced_highload/base_scaler_ablation/`.

## M²oE²-mLoRA

The mLoRA source entry point is `Run_590_PiecewiseDOW_BalancedResidualOnly_KFLEX_SAFEEXACT_Core.py`; the adapter model is `Model_24hr_MLP_dualcluster_trunk_mlora_kflex.py`.

### Train the adapter bank

After the base checkpoint is available, run the K15 configuration:

```bash
cd "$PROJECT_ROOT"
SDS_KSWEEP_K_LIST=15 \
SDS_KSWEEP_PROBE_RANK=64 \
SDS_KSWEEP_PROBE_EPOCHS=1 \
SDS_KSWEEP_PROBE_LR=2e-4 \
SDS_KSWEEP_FULL_TOP_N=1 \
SDS_KSWEEP_FULL_RANK=512 \
SDS_KSWEEP_FULL_EPOCHS=160 \
SDS_KSWEEP_FULL_LR=5e-4 \
SDS_KSWEEP_OUTPUT_ROOT="$PROJECT_ROOT/smartds_590_p95ge4_balanced_highload/piecewise_dow_balanced_residual_k15_r512_lr5e4" \
  python -u Run_590_PiecewiseDOW_BalancedResidualOnly_KSweep_SAFEEXACT.py
```

### Evaluate mLoRA

Use the trained bank with fixed adapter strength 1:

```bash
cd "$PROJECT_ROOT"
export SCOPE="$PROJECT_ROOT/smartds_590_p95ge4_balanced_highload"

SDS_GLOBAL_RESIDUAL_K=15 \
SDS_FT_LORA_RANK=512 \
SDS_FT_LORA_ALPHA=512 \
SDS_FT_CLUSTER_LR=5e-4 \
SDS_FT_CLUSTER_EPOCHS=160 \
SDS_FT_CLUSTER_WARMUP_EPOCHS=5 \
SDS_ASCS_RECALIBRATE_ONLY=1 \
SDS_ASCS_SOURCE_RUN="$SCOPE/piecewise_dow_balanced_residual_k15_r512_lr5e4/balanced_residual_only_k15_safeexact_r512_a512_lr2e4_e160" \
SDS_ASCS_FIXED_LAMBDA=1.0 \
SDS_V3_LAMBDA_AUTO_EXPAND=0 \
SDS_RAWRES_MLORA_OUTPUT_ROOT="$SCOPE/ablation_A_adaptation_strategy" \
SDS_RAWRES_RUN_NAME=hard_cluster_lora_lambda1_k15_r512_lr5e4 \
SDS_SKIP_DECEMBER_EVAL=0 \
ONCOR_FORCE_RETRAIN=0 \
ONCOR_EVAL_ONLY=0 \
ONCOR_SAVE_PREDICTIONS=1 \
  python -u Run_590_PiecewiseDOW_BalancedResidualOnly_KFLEX_SAFEEXACT_Core.py
```

The source-run folder name retains its original `lr2e4` suffix; the command above sets the training learning rate to `5e-4`. The output bank is `stage1_global_residual_adapters/assembled_fixed_lambda_1p0_bank.pt`. Existing evaluation files may identify this mLoRA configuration as `hard_cluster_lora_lambda1_k15_r512_lr5e4` or `hard_original_bank`.

## Ablation studies

[ABLATIONS.md](ABLATIONS.md) gives the setup and commands for the base without a decoder MLP, per-cluster trunk LoRA, output-head LoRA, and hard/soft routing comparisons.

## Benchmarks

[BENCHMARKS.md](BENCHMARKS.md) gives the exact model settings and commands for all ten configurations:

- ARIMA + Fourier;
- LSTM, GRU, CNN-GRU, and DeepAR;
- iTransformer and PatchTST;
- Chronos-2 zero-shot, TimesFM-2.5 zero-shot, and TimesFM-2.5 + LoRA.

## Probability and efficiency evaluation

[EVALUATION.md](EVALUATION.md) describes probability metrics, calibration, table export, inference timing, and model-storage measurement using the trained checkpoints and saved predictions.

## License and citation

This code is part of [M2oE2_load_forecast](https://github.com/haorandd/M2oE2_load_forecast). See the repository's [license](../../LICENSE) and [citation information](../../README.md#citation). Vendored third-party code retains its own license files.
