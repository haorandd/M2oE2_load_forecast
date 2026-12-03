# Ablations

Implementation files are included in [SMARTDS590_mLoRA_Code.zip](SMARTDS590_mLoRA_Code.zip). Extract it before running the commands below.

The public source includes the decoder-MLP ablation, the matched component ablations, and hard/soft evaluation of the saved mLoRA bank. Run the commands below from this `code/SMARTDS590` source directory. They require the original experiment inputs supplied separately; this source release does not include datasets, fitted checkpoints, profile-level outputs, or reference configuration snapshots.

## Environment

Use Python 3.11 or later and a CUDA GPU for the original experiment protocol. Install the dependencies in a dedicated environment:

```bash
python -m pip install -r ablations/requirements.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

The no-MLP package pins PyTorch 2.8.0 and its numerical dependencies. The other experiment notebooks used the installed runtime packages; the public launchers preserve their deterministic FP32 settings, seed 42, and disabled TF32. A CPU run can be requested explicitly, but full training is expensive. These commands have been checked for syntax and argument consistency; full training and evaluation require the external artifacts.

## Decoder MLP

Supply the following files relative to an input directory, shown as `./data` below:

| Relative path | Required content |
| --- | --- |
| `smartds_balanced/smartds_2018_AUS_P3U_subset_hourly.csv` | Original hourly SMART-DS input data |
| `smartds_590_p95ge4_balanced_highload/profile_gmm_monthlymeans_590_minmax_k8_tied_seed42.csv` | Fixed K8 probabilities |
| `smartds_590_p95ge4_balanced_highload/profile_gmm_monthlymeans_590_minmax_k8_tied_seed42.csv.meta.json` | Matching artifact metadata |
| `smartds_590_p95ge4_balanced_highload/split_590_p95ge4_balanced_highload_seed42.csv` | Original profile selection and split |

In a separate directory, shown as `./data/no_mlp_reference`, supply `base_config.json` and `adapter_assignments.csv` from the decoder-ablation reference snapshot. Their required hashes are in `ablations/no_decoder_mlp/REFERENCE_SHA256.json`. This `base_config.json` is a distinct snapshot from the component-input configuration described below; do not substitute one for the other.

Run the base with a linear decoder head, removing the decoder MLP:

```bash
python ablations/no_decoder_mlp/run_ablation.py \
  --project-root ./data \
  --reference-dir ./data/no_mlp_reference \
  --work-dir ./work/no_decoder_mlp \
  --output-dir ./results/no_decoder_mlp \
  --variant linear --epochs 150 --patience 30 \
  --batch-size 16 --eval-batch-size 64 --mc-batch-size 16
```

For the matched base retaining its decoder MLP, use the same command with `--variant mlp` and `--work-dir ./work/with_decoder_mlp`. A different raw-data location can be supplied with `--full-csv /path/to/hourly.csv`. Use `--allow-cpu` only if intentionally running without a GPU.

Training selects the checkpoint using November CommonRef MSE. December evaluation begins only after training completes. The runner reports deterministic latent-mean and Monte Carlo latent results, and writes `summary_metrics.csv` and `COMPLETE.json` under `./results/no_decoder_mlp/<run-name>/`. Rerunning the identical command restores a completed-epoch checkpoint. The K8 artifact is read from the supplied inputs; no embedded K7 artifact is needed.

## Component and saved-bank inputs

Both remaining launchers accept a flat directory, shown as `./data/locked_inputs`. Supply these exact original artifacts:

| Filename | Required content |
| --- | --- |
| `base.pt` | Frozen Piecewise+DOW base checkpoint, with its `model` state dictionary |
| `old_ft.pt` | Original fitted K15 trunk mLoRA bank, rank and alpha 512, fixed strength 1 |
| `base_config.json` | Configuration matching `base.pt` |
| `old_ft_config.json` | Configuration matching `old_ft.pt` |
| `gamma.csv` | Fixed K8 base-input probabilities |
| `names.json`, `clusters.npy` | Ordered 590-profile list and original K15 assignments |
| `scaler_meta.json`, `tables.npy` | Original scaling metadata and inverse-transform tables |
| `x.npy`, `times.npy` | Original weekly benchmark cache, shapes `(590, 8736, 4)` and `(590, 8736)` |
| `train_refs.npy`, `val_refs.npy`, `test_refs.npy` | Original chronological reference arrays |

The minimal `source_lock.json` in each experiment directory contains only content hashes and the cache fingerprint. The launchers stage and verify all inputs before loading checkpoints. Arbitrarily regenerated or renamed configurations that differ in bytes will fail this verification. Preparing new data is a separate experiment and requires an explicitly revised input contract.

Both launchers build the upstream frozen-feature cache locally. The code hash is part of its signature, so an older cache is rebuilt when the public source differs. Training uses the original weekly-context January–October mask, November for selection, and December for final evaluation.

## Per-cluster trunk and output-head adaptation

```bash
python ablations/components/run_public.py \
  --input-root ./data/locked_inputs \
  --work-dir ./work/components \
  --out ./results/components \
  --variants k15_trunk_lora k15_output_lora
```

This calls `stage_sources`, `SourceData`, `build_feature_cache`, `train_experiment`, and `final_evaluation`. The two selected variants train fresh adapters from the same frozen base. Defaults match the component experiment: rank/alpha 512, hybrid objective with NLL coefficient `1e-4`, learning rate `1e-4`, 150 epochs, patience 30, batch size 16, seed 42, and November CRPS checkpoint selection. Test results are written to `comparison_primary.csv` after selection is frozen.

The same launcher also supports `shared_trunk_lora`, `k8_trunk_lora`, `k15_trunk_dense`, and `label_trunk_lora` through `--variants`. Use a separate output directory when changing variants or protocol. Add `--plots` to generate figures from the supplied data. Pass `--device cpu` only for an intentional CPU run.

## Hard and fixed-soft routing of mLoRA

```bash
python ablations/original_bank_hard_soft/run_public.py \
  --input-root ./data/locked_inputs \
  --work-dir ./work/original_bank_hard_soft \
  --out ./results/original_bank_hard_soft
```

This calls `run_evaluation` on the identical frozen saved bank. It evaluates hard assignments and the checkpoint's fixed smoothed prior (`0.95` one-hot plus `0.05 / 15`), with rank/alpha 512 and strength 1. No new bank or routing model is fitted. The script verifies hard-routing prediction parity and the historical hard result before writing the final comparison and completion marker.

The primary output is `comparison_primary.csv`, with the hard and fixed-soft routing rows. `base_reference.csv` contains the frozen base reference. Additional evaluation files are generated locally; they are not part of the public source package. Pass `--device cpu` only for an intentional CPU evaluation.
