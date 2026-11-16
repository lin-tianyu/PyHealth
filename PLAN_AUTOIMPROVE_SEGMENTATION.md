# Branch 1 Plan: General `autoimprove` Extensibility + Medical Image Segmentation (`feat/autoimprove-segmentation`)

## Goal Description

Refactor the design so **core `pyhealth.autoimprove` contains zero task- or modality-specific hardcoding**, preserves **100% backward compatibility** with all existing EHR/tabular/sequence pipelines and parameters, and generalizes cleanly across **any** PyHealth 2.x dataset/task family (2D CXR classification, 3D segmentation, EEG/ECG biosignals, irregular forecasting, survival analysis, etc.).

### Audit of Existing `autoimprove` Compatibility Across PyHealth 2.x

| Task / Modality Family | Examples in PyHealth | Current Status in `autoimprove` | What Was Blocking / Missing |
| :--- | :--- | :--- | :--- |
| **Tabular & Code-Sequence EHR** | `MIMIC3`, `MIMIC4`, `eICU`, `OMOP`, `MEDS` (`binary` / `multiclass` / `multilabel` / `regression`) | Works out-of-the-box | Tuple schemas like `("sequence", {...})` render as `(tuple)` in prompts. |
| **2D Medical Image Classification** | `RSNAPneumoniaClassification`, `ChestXray14`, `COVID19CXR` + `TorchvisionModel` | Mostly works with custom `SearchSpace` | `check_models(n_samples=32)` and `predict(batch_size=256)` ignore small `batch_size` configs; `explain()` fails on 4D `(N, C, H, W)` image tensors. |
| **Biosignals (EEG / ECG)** | `SleepEDF`, `ISRUC`, `PTBXL`, `TUAB` + `SparcNet` / `BIOT` / `ContraWR` | Works for fixed windows; lacks window-crop hook | Long recordings needing train-time window sampling + recording-level eval lacked `prepare_data` / `score_fn` hooks. |
| **Per-Step Timeseries Labels** | `Timeseries*LabelProcessor` tasks | Runs only if `metric` passed explicitly | `DEFAULT_METRIC` lacked `timeseries_*` keys. |
| **Models Overriding `BaseModel.label_processors`** | `APN` (forecasting), `UNet` / `UNet2D` / `UNet3D` (segmentation) | **Crashes** (`ValueError: Mode ... is not supported`) | `evaluate.score()` and `evaluate_on_test()` called `get_metrics_fn(...)` instead of PyHealth's `Trainer` helper `_label_processor(model)`. |
| **Patch/Window Training + Case-Level Inference** | `MSDSegmentationTask`, `CHAOS*Segmentation*`, survival / custom eval | **Crashes / OOMs** | No general hook to transform `(train, val)` into patch/window datasets for `Trainer` or run custom case-level scoring (`evaluate_segmentation`, survival C-index, etc.). |

```mermaid
flowchart TD
    subgraph Core["Core pyhealth/autoimprove (100% Task-Agnostic, Defaults Unchanged)"]
        EV["evaluate.py<br/>• _label_processor(model) resolution<br/>• batch-aware check_models() & predict()<br/>• optional prepare_data & score_fn hooks"]
        IM["improver.py<br/>• optional prepare_data & score_fn<br/>• bootstrap 95% CIs on any per-sample scores<br/>• PyHealth 2.x tuple-schema formatting"]
        EX["explain.py<br/>• skip ndim >= 4 / ragged spatial tensors cleanly"]
    end

    subgraph OptIn["Opt-In Domain Presets & Examples (Zero Core Coupling)"]
        SEG["segmentation.py<br/>segmentation_space() + patch_prepare_data() + segmentation_score_fn()"]
        EX_PY["examples/autoimprove_segmentation.py<br/>Works with MSD (Hippocampus/Prostate/Spleen) & CHAOS"]
        FUTURE["Future Tasks (CXR, EEG, APN, Survival)<br/>Work directly or pass 5-line prepare_data / score_fn!"]
    end

    SEG --> Core
    EX_PY --> SEG
    FUTURE --> Core
```

---

## User Review Required

> [!IMPORTANT]
> **Zero Changes to Existing Defaults & Zero Modality Hardcoding in Core**
> - `DEFAULT_MODELS` and `TRAIN_PARAMS` in [space.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/space.py) are **completely untouched**—existing EHR/tabular code runs identically without a single changed parameter range or default.
> - Core files ([evaluate.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/evaluate.py), [improver.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/improver.py), [explain.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/explain.py)) do **not** import `monai`, `UNet`, `PatchDataset`, or any image processor class. Instead, they gain two optional, completely general hooks (`prepare_data=None`, `score_fn=None`) plus standard PyHealth `BaseModel.label_processors` support.
> - All segmentation-specific presets (`UNet` `ModelSpec`s, `PatchDataset` adapter, sliding-window `evaluate_segmentation` scorer) live cleanly in an opt-in submodule `pyhealth/autoimprove/segmentation.py` (just like `with_xgboost` is opt-in for tabular trees).

> [!NOTE]
> **Two-Branch Workflow Preserved**
> 1. Create `feat/autoimprove-llm-backends` from `master` and commit `PLAN_AUTOIMPROVE_LLM_BACKENDS.md` (same as [autoimprove_llm_backends_plan.md](file:///home/tianyu27/.gemini/antigravity-cli/brain/530d52eb-4d2a-4533-b949-9c75d47b2644/autoimprove_llm_backends_plan.md)).
> 2. Checkout `feat/autoimprove-segmentation` from `master` and implement the changes below without touching [llm.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/llm.py).

---

## Proposed Changes

### 1. General, Modality-Agnostic Improvements in Core `autoimprove`

#### [MODIFY] [evaluate.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/evaluate.py)
1. **Support `BaseModel.label_processors` in `score()`**:
   - Resolve `label = _label_processor(model)` (from `pyhealth.trainer`) and call `label.metrics_fn(...)` before falling back to `get_metrics_fn(model.mode)`. This automatically supports `UNet`, `APN`, and any future `BaseModel` overriding `label_processors`.
2. **Batch-size-aware inference & `check_models()` probing**:
   - Allow `score(..., batch_size=...)` to use a safe batch size when `config.train_params` specifies a small `batch_size` (`< 64`), instead of always forcing `batch_size=256` on high-memory inputs (2D/3D images, graphs, long signals).
   - In `check_models()`, cap the single-batch probe size by `space.train_params["batch_size"].default` when smaller than `n_samples=32` (minimum `2`), preventing false-positive OOM rejections on memory-heavy models.
   - Forward `max_grad_norm=tp.get("max_grad_norm")` to `Trainer.train(...)` when present in `config.train_params`.
3. **Optional general hooks (`prepare_data=None`, `score_fn=None`)**:
   - `prepare_data(train_dataset, val_dataset, config, seed) -> (train_data, val_data)`: transforms splits into PyTorch `Dataset`s for `get_dataloader` *after* `model = model_cls(train_dataset, ...)` is constructed on the original `SampleDataset`. Used identically by `train_pipeline()` and `check_models()`.
   - `score_fn(model, dataset, config, metrics) -> dict[str, Any]`: optional custom evaluator used by `run_config()` and `run_config_cv()`. May return either `{metric_name: float, ...}` or `{"metrics": {...}, "sample_scores": {metric_name: 1D_array}, ...}`.

#### [MODIFY] [improver.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/improver.py)
1. **Optional `prepare_data` & `score_fn` parameters on `AutoImprover.__init__`** (both defaulting to `None`, threaded into `check_models`, `run_config`, `run_config_cv`, `confirm`, `attribute`, and `evaluate_on_test`).
2. **Broader `DEFAULT_METRIC` & `_label_mode` fallback**:
   - Add `"timeseries_binary": "pr_auc"`, `"timeseries_multiclass": "f1_macro"`, `"timeseries_multilabel": "pr_auc_samples"`, `"timeseries_regression": "mse"`, `"segmentation_binary": "dice"`, `"segmentation_multiclass": "dice"` to `DEFAULT_METRIC`.
   - When `dataset.output_processors` is not a `LabelProcessor` (e.g. `APN` or `UNet`), infer `mode` cleanly from `baseline` / `space` model class attributes if available, or respect an explicit `metric=...` without failing anywhere.
3. **General PyHealth 2.x tuple-schema formatting in `_schema_names()`**:
   - Format `{"x": ("nifti", {...})}` or `{"x": ("sequence", {...})}` as `x (nifti)` / `x (sequence)` instead of `x (tuple)`.
4. **General per-sample bootstrap 95% CIs in `evaluate_on_test()`**:
   - Keep `self.mode == "binary"` with `score_fn=None` 100% unchanged.
   - Whenever `score_fn` returns 1D per-sample `sample_scores` for `self.metric`, compute patient-clustered bootstrap 95% CIs (`_resample_indices` grouped by `patient_ids`, ignoring `NaN`s) for `best`, `baseline`, `top`, `difference` (`best - baseline`), and `top_minus_best`—working identically for segmentation Dice, per-stay regression error, or per-recording signal metrics!
   - When `score_fn is None` on non-binary models, use `_label_processor(model)` before `get_metrics_fn(self.mode)` so custom-label models never raise `ValueError`.

#### [MODIFY] [explain.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/explain.py)
- In `attributions()`, skip input fields whose tensors have `ndim >= 4` (2D images, 3D volumes, spectrograms) or mismatched shapes across samples, recording `skipped[key] = "spatial or variable-shape tensor: per-column attribution does not apply"` instead of crashing in `_numeric_means`.

---

### 2. Opt-In Segmentation Preset Module

#### [NEW] [segmentation.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/segmentation.py)
Isolates all segmentation-specific building blocks outside core `autoimprove` so any 2D/3D segmentation dataset (`MSD`, `CHAOS`, or custom NIfTI/DICOM/PNG datasets) plugs into `AutoImprover` in one line:
- `UNET`, `UNET2D`, `UNET3D` `ModelSpec`s (`base_channels`, `depth`, `norm`, `bilinear`, `dropout`, `dice_weight`, `ce_weight`) and `segmentation_space(spatial_dim=3, patch_sizes=(32, 64))`.
- `patch_prepare_data(train_ds, val_ds, config, seed)`: wraps `SampleDataset`s in `PatchDataset` + seeded `PatchSampler` using `config.train_params` (`patch_size`, `foreground_prob`, `num_patches`), with foreground-guaranteed validation patches for early stopping.
- `segmentation_score_fn(overlap=0.5)`: case-level evaluator wrapping PyHealth's `sliding_window_inference`, `remap_class_mask` (supporting partial annotations like CHAOS Task 4), `dice_score`, `iou_score`, and `per_class_segmentation_metrics`, returning both aggregate `metrics` and per-case `sample_scores` (O(N) memory, enabling patient-level bootstrap 95% CIs on test).
- Convenience factory `segmentation_autoimprove_kwargs(spatial_dim=3, patch_sizes=(32, 64), overlap=0.5)` returning `{"space": ..., "metric": "dice", "report_metrics": ["iou"], "prepare_data": ..., "score_fn": ...}` for `AutoImprover(...)`.

#### [MODIFY] [__init__.py](file:///home/tianyu27/PyHealth/pyhealth/autoimprove/__init__.py)
- Keep existing exports unchanged; export `UNET`, `UNET2D`, `UNET3D`, `segmentation_space`, `patch_prepare_data`, `segmentation_score_fn`, and `segmentation_autoimprove_kwargs`.

---

### 3. Runnable Example & Unit Tests

#### [NEW] [autoimprove_segmentation.py](file:///home/tianyu27/PyHealth/examples/autoimprove_segmentation.py)
- Supports **MSD** (`--dataset {hippocampus,prostate,spleen}`, default `hippocampus` with `--download`) and **CHAOS** (`--dataset chaos --chaos-task {1_liver_ct_mri,...,5_abdominal_mri}`), `--llm {none,claude}`, `--agents`, `--cycles`, `--cv-folds`, `--max-cases`, `--device`, `--run-dir`, and `--cache-dir`.
- Demonstrates passing `**segmentation_autoimprove_kwargs(...)` into the standard `AutoImprover`, running `attribute()`, `evaluate_on_test()`, and `report()`.

#### [NEW] [test_autoimprove_segmentation.py](file:///home/tianyu27/PyHealth/tests/core/test_autoimprove_segmentation.py)
- Verifies **general core mechanisms** (custom `prepare_data` & `score_fn` on non-imaging tasks, `_label_processor` resolution on custom-label models like `APN`/`UNet`, tuple-schema formatting, `explain()` skipping 4D/5D tensors, batch-bounded `check_models`).
- Verifies **segmentation preset end-to-end** (`MSD`-style variable-shape 3D lazy NIfTI volumes + `CHAOS`-style partial `class_mask`, `cv_folds=2`, `attribute()`, `evaluate_on_test()` bootstrap CIs, and `report()`).

---

## Verification Plan

### Automated Tests
```bash
# 1. New general hooks + segmentation preset unit tests
/home/tianyu27/miniconda3/envs/pyhealth/bin/python -m unittest tests/core/test_autoimprove_segmentation.py -v

# 2. Full regression check on all existing autoimprove & segmentation tests
/home/tianyu27/miniconda3/envs/pyhealth/bin/python -m unittest \
  tests/core/test_autoimprove.py \
  tests/core/test_autoimprove_search.py \
  tests/core/test_autoimprove_features.py \
  tests/core/test_autoimprove_knowledge.py \
  tests/core/test_autoimprove_evidence.py \
  tests/core/test_unet_segmentation.py -v
```

### Manual Verification
```bash
/home/tianyu27/miniconda3/envs/pyhealth/bin/python examples/autoimprove_segmentation.py \
  --dataset hippocampus --download --max-cases 20 --agents 2 --cycles 2 --cv-folds 2 \
  --run-dir runs/seg_smoke
```
