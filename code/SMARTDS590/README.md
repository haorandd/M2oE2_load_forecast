# M²oE²-mLoRA for SMART-DS Load Forecasting

Training and evaluation code for the SMART-DS 590-profile experiments, including the M²oE² base model, **M²oE²-mLoRA**, ablation studies, and forecasting benchmarks.

The mLoRA configuration uses 15 adapter groups, rank 512, alpha 512, and a frozen M²oE² backbone. Its test CommonRef MSE is **2.82 × 10⁻³**.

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

The chronological split is January–October 2018 for training, November for validation, and December for testing. Forecasts cover the next 24 hours from daily origins. CommonRef MSE normalizes each raw prediction error by that profile's January–October load range. RMSE and MAE use raw kW; WAPE is a ratio.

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
