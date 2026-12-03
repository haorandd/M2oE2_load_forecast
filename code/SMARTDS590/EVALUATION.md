# Probability and efficiency evaluation

Implementation files are included in [SMARTDS590_mLoRA_Code.zip](SMARTDS590_mLoRA_Code.zip). Extract it before running the commands below.

These modules evaluate existing trained models and saved predictions. Their external inputs include the locked 590-profile benchmark cache, trained checkpoints, adapter assignments, and model-specific output files. The code retains scientific input fingerprints and pretrained model revisions.

Set `PROJECT_ROOT` to a local project directory and `RELEASE_ROOT` to this source directory. Paths below are examples to replace. The expected relative experiment layout is defined by `MODELS` in `evaluation/probability/evaluate_qs_ws90.py` and the constants in `evaluation/efficiency/code/benchmark_cost.py`. Checksums, profile order, forecast dates, and expected point metrics are checked before reporting results.

## Probability completion

`complete_probability.py` is an importable module, not a command-line program. It retains completed native probability results and adds November residual calibration for iTransformer, PatchTST, and the two TimesFM configurations. It requires:

- Completed 12-model QS/WS90 and WS50 result directories, with their status and `per_model/*.json` files.
- The exact benchmark cache under `PROJECT_ROOT/smartds_590_p95ge4_balanced_highload/benchmark_classified_v1_cache/`, including its manifest, profile names, scaler tables, origin references, and timestamps.
- Aligned November and December prediction archives for the four calibrated configurations, in the layout declared by `evaluate_qs_ws90.MODELS`.

Run the following completion recipe with those existing artifacts:

```bash
export PROJECT_ROOT=/absolute/path/to/project
export RELEASE_ROOT=/absolute/path/to/M2oE2_load_forecast/code/SMARTDS590
export QS_RESULTS=/absolute/path/to/completed_qs_ws90
export WS50_RESULTS=/absolute/path/to/completed_ws50
export PROB_WORK=/absolute/path/to/probability_work
export PROB_OUTPUT=/absolute/path/to/new_probability_results

cd "$RELEASE_ROOT/evaluation/probability"
python -m pip install -r requirements.txt
python - <<'PY'
import os
from pathlib import Path
import evaluate_qs_ws90 as ev
import complete_probability as cp

root = Path(os.environ['PROJECT_ROOT']).resolve()
inputs = ev.Inputs(root, Path(os.environ['PROB_WORK']))
context = cp.load_context(inputs, strict_dates=True)
_, native = cp.load_native(
    root,
    previous_override=os.environ['WS50_RESULTS'],
    prior_override=os.environ['QS_RESULTS'],
)
records, failures = cp.run_all(
    inputs, context, native, Path(os.environ['PROB_OUTPUT'])
)
if failures or len(records) != len(ev.MODELS):
    raise RuntimeError(f'Incomplete probability evaluation: {failures}')
PY
```

`run_all` exports CSV/LaTeX tables and completion status. Lower-level native scoring is available through `evaluate_qs_ws90.run_group` and `evaluate_ws50.run_group`; these require their documented cache and saved-payload objects. `probability_metrics.py` provides the metric functions independently. Rebuilding every native model prediction from raw data is a separate training/inference step; this completion recipe does not perform it.

## Inference cost and model storage

The executable entry point is `evaluation/efficiency/code/benchmark_cost.py`. `evaluate_efficiency.py` provides shared helpers. Install `evaluation/efficiency/requirements.txt` with a PyTorch build suitable for the intended device. The following configuration measures ARIMA on CPU and the neural models on CUDA. Set both the configuration and neural commands to `cpu` for a comparison entirely on CPU.

```bash
export EFF_WORK=/absolute/path/to/efficiency_work
export EFF_OUTPUT=/absolute/path/to/new_efficiency_results
mkdir -p "$EFF_WORK"
export SETTINGS="$EFF_WORK/settings.json"
cat > "$SETTINGS" <<'JSON'
{"devices":["cuda"],"batch_size":56,"populations":[100,300,590],"repeats":5,"warmup":3,"threads":2,"include_original_factors":true,"force":false}
JSON
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

cd "$RELEASE_ROOT/evaluation/efficiency"
python -m pip install -r requirements.txt
cd code
python -u benchmark_cost.py --root "$PROJECT_ROOT" --work "$EFF_WORK" \
  --output "$EFF_OUTPUT" --settings "$SETTINGS" --prepare
python -u benchmark_cost.py --root "$PROJECT_ROOT" --work "$EFF_WORK" \
  --output "$EFF_OUTPUT" --settings "$SETTINGS" --model arima --device cpu
for model in cnngru timesfm25_zs itransformer lstm gru patchtst chronos2_zs \
  deepar timesfm25_lora m2oe2_linear m2oe2_mlp m2oe2_mlora \
  m2oe2_mlora_factors timesfm25_lora_factors; do
  python -u benchmark_cost.py --root "$PROJECT_ROOT" --work "$EFF_WORK" \
    --output "$EFF_OUTPUT" --settings "$SETTINGS" --model "$model" --device cuda || exit 1
done
python -u benchmark_cost.py --root "$PROJECT_ROOT" --work "$EFF_WORK" \
  --output "$EFF_OUTPUT" --settings "$SETTINGS" --export
```

The two `*_factors` configurations are supplementary representations. The code checks predictions against saved forecasts before timing; it does not train models. Neural models use FP32, while ARIMA retains its native CPU implementation. CPU and GPU timings are reported separately. Use new output directories for this source edition because protocol validation includes source hashes.
