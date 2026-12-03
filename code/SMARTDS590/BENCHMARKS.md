# Benchmark commands

Implementation files are included in [SMARTDS590_mLoRA_Code.zip](SMARTDS590_mLoRA_Code.zip). Extract it before running the commands below.

The ten selected configurations are ARIMA + Fourier, LSTM, GRU, CNN-GRU, DeepAR, iTransformer, PatchTST, Chronos-2 zero-shot, TimesFM-2.5 zero-shot, and TimesFM-2.5 + LoRA. History length is 336 hours; the forecast horizon is 24 hours. Data are split into January–October 2018 training, November validation, and December testing.

Use Python 3.11/3.12. Set `RELEASE_ROOT` to this source directory and `PROJECT_ROOT` to a local working directory containing the shared model/data-loader Python files and external SMART-DS inputs. Copy the files from `models/` into that working directory before preparing data. Required inputs are the hourly load/weather CSV, the 590-profile selection and split artifacts, K8 GMM artifacts, and the final K15 `adapter_assignments.csv`. Data and trained weights are not included.

## Classified suite: seven configurations

```bash
export RELEASE_ROOT=/absolute/path/to/M2oE2_load_forecast/code/SMARTDS590
export PROJECT_ROOT=/absolute/path/to/project
export SCOPE="$PROJECT_ROOT/smartds_590_p95ge4_balanced_highload"
export SDS_MONTHLY_K7_GMM_CSV="$SCOPE/profile_gmm_monthlymeans_590_minmax_k8_tied_seed42.csv"
export CACHE=/absolute/path/to/benchmark_cache
export K15=/absolute/path/to/adapter_assignments.csv
export RUNS=/absolute/path/to/new_benchmark_runs
export SDS_FULL_CSV=/absolute/path/to/smartds_2018_AUS_P3U_subset_hourly.csv

cd "$RELEASE_ROOT/benchmarks/classified_suite"
python -m pip install -r requirements.txt
python data.py --project-root "$PROJECT_ROOT" --cache "$CACHE" --k15-assignments "$K15"
```

The cache command requires a new destination. Reuse a verified existing cache without running that command again. The source reads the K8 and split CSVs from `SCOPE` by default; `SDS_K8_GMM_CSV` and `SDS_SPLIT_CSV` can override those locations.

| Model key | Training batch | Evaluation batch | Learning rate |
|---|---:|---:|---:|
| `cnngru` | 64 | 64 | `1e-3` |
| `deepar` | 64 | 128 | `1e-3` |
| `itransformer` | 32 | 128 | `1e-4` |
| `patchtst` | 32 | 128 | `1e-4` |
| `chronos2_zs` | 16 | 64 | No fitting |
| `timesfm25_zs` | 8 | 32 | No fitting |
| `timesfm25_lora` | 8 | 32 | `1e-5` |

```bash
cd "$RELEASE_ROOT/benchmarks/classified_suite"
while read -r model batch eval_batch lr; do
  python -u run.py --cache "$CACHE" --output "$RUNS" \
    --model "$model" --batch-size "$batch" --eval-batch-size "$eval_batch" \
    --lr "$lr" --epochs 150 --patience 30 --seed 42 --samples 100 \
    --device cuda --workers 0 --cache-in-memory --phase all || exit 1
done <<'MODELS'
cnngru 64 64 1e-3
deepar 64 128 1e-3
itransformer 32 128 1e-4
patchtst 32 128 1e-4
chronos2_zs 16 64 1e-4
timesfm25_zs 8 32 1e-4
timesfm25_lora 8 32 1e-5
MODELS
python collect.py --output "$RUNS"
```

Trainable models select checkpoints by complete November CommonRef MSE, with at most 150 epochs and patience 30. DeepAR uses 100 predictive samples. Zero-shot commands ignore the placeholder learning rate. `--phase all` performs training when needed, November evaluation, and December evaluation; use matching `--phase train` and `--phase test` commands to separate those steps. Outputs are written to `RUNS/<model>/seed_42/`. Public pretrained model downloads require network access.

The `accelerate/` and `finalize/` Python modules support continuation of existing experiment checkpoints. Those workflows require their matching run configurations. Use a new output directory for this source edition because runtime checks bind checkpoints to code and dependency versions.

## LSTM and GRU

The suite environment also supplies the dependencies for these runners. They use four historical inputs (`load`, `temp`, `workday`, `season`) and select the minimum training Gaussian NLL checkpoint.

```bash
cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
SDS_BASELINE_K15_ASSIGNMENTS="$K15" \
  python -u "$RELEASE_ROOT/benchmarks/faithful/Run_SmartDS590_GitHubFaithful_Baselines_DA24.py" \
    --models lstm,gru --epochs 300 --batch-size 32 --lr 1e-3 --seed 42
```

Outputs default to `SCOPE/baseline_github_faithful_da24_piecewise/`; set `SDS_GITHUB_BASELINE_OUTPUT_ROOT` for a new location. The separate `_ValSelect.py` supplies a validation-selection variant and the data interface used by the classified suite.

## ARIMA + Fourier

Use the v5 implementation with daily and weekly Fourier terms. Its CPU dependencies can be installed in a separate environment.

```bash
cd "$RELEASE_ROOT/benchmarks/arima_fourier_v5"
python -m pip install -r requirements.txt
python -u arima_fourier.py --scope "$SCOPE" --cache "$CACHE" \
  --work /absolute/path/to/arima_work --stage pilot --workers 2
python -u arima_fourier.py --scope "$SCOPE" --cache "$CACHE" \
  --work /absolute/path/to/arima_work --stage full --workers 2
```

The pilot checks six profiles using November only. The full stage processes all 590 profiles and exports predictions and metrics to `SCOPE/benchmark_classified_v5_arima_runs/arima_fourier_24_168/seed_42/`. Existing fitted profiles can be resumed under the same configuration. The v5 cache fingerprint check enforces the paper's exact profile/scaler/origin contract.
