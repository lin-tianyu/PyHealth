# Plan: General `autoimprove` Extensibility + Medical Image Segmentation (`feat/autoimprove-segmentation`)

> Re-planned on top of `upstream/master` (`a68ee8f8`, after PR `#1589`: modular `pyhealth/autoimprove/` package layout, YAML `RunConfig`, `fit_predict` / `workers > 1` isolation, generated-code turns, guardrails, and analysis).

## Goal Description

Extend `pyhealth.autoimprove` so **core `autoimprove` contains zero task- or modality-specific hardcoding**, preserves **100% backward compatibility** with all existing EHR/tabular/sequence pipelines, `RunConfig` YAML configs, and defaults, and generalizes cleanly across **any** PyHealth 2.x dataset/task family (2D/3D medical image segmentation, 2D CXR classification, EEG/ECG biosignals, irregular forecasting, survival analysis, etc.).

### Audit of Post-`#1589` `autoimprove` Compatibility Across PyHealth 2.x

| Task / Modality Family | Examples in PyHealth | Current Status in `autoimprove` | What Is Blocking / Missing |
| :--- | :--- | :--- | :--- |
| **Tabular & Code-Sequence EHR** | `MIMIC3`, `MIMIC4`, `eICU`, `OMOP`, `MEDS` (`binary` / `multiclass` / `multilabel` / `regression`) | Works out-of-the-box | Tuple schemas like `("sequence", {...})` render as `(tuple)` in `utils/data.py:_schema_names()`. |
| **2D Medical Image Classification** | `RSNAPneumoniaClassification`, `ChestXray14`, `COVID19CXR` + `TorchvisionModel` | Mostly works with custom `SearchSpace` | `check_models(n_samples=32)` and `predict(batch_size=256)` ignore small `batch_size` configs; `evaluation/explain.py` runs pixel-wise IG or fails on 4D `(B, C, H, W)` image tensors. |
| **Biosignals (EEG / ECG)** | `SleepEDF`, `ISRUC`, `PTBXL`, `TUAB` + `SparcNet` / `BIOT` / `ContraWR` | Works for fixed windows; lacks window-crop hook | Long recordings needing train-time window sampling + recording-level eval lack `prepare_data` / `score_fn` hooks. |
| **Per-Step Timeseries Labels** | `Timeseries*LabelProcessor` tasks | Runs only if `search.metric` is set explicitly | `state.py:DEFAULT_METRIC` lacks `timeseries_*` keys. |
| **Models Overriding `BaseModel.label_processors`** | `APN` (forecasting), `UNet` / `UNet2D` / `UNet3D` (segmentation) | **Crashes** (`ValueError: Mode ... is not supported`) | `evaluation/training.py` (`score`, `fit_predict`) and `evaluation/holdout.py` call `get_metrics_fn(mode)` directly instead of PyHealth's `Trainer` helper `_label_processor(model)`. |
| **Patch/Window Training + Case-Level Inference** | `MSDSegmentationTask`, `CHAOS*Segmentation*`, `KiTS23Segmentation`, `BCSSTissueSegmentation`, survival / custom eval | **Crashes / OOMs** | No general hook to transform `(train, val)` into patch/window datasets for `Trainer` (`prepare_data`) or run streaming case-level scoring (`score_fn`) without materializing dense 3D probability volumes into `oof` / `.npz`. |

```mermaid
flowchart TD
    subgraph Core["Core pyhealth/autoimprove (100% Task-Agnostic, Defaults Unchanged)"]
        TR["evaluation/training.py<br/>• _metrics_fn_for_model() via _label_processor()<br/>• batch-aware check_models() & predict()<br/>• optional prepare_data & score_fn hooks<br/>• picklable worker payloads (workers > 1)"]
        ST["state.py & improver.py<br/>• prepare_data & score_fn on AutoImprover / RunState<br/>• broader DEFAULT_METRIC (timeseries_*, segmentation_*)<br/>• clean validation for code/guardrail incompatibility"]
        HO["evaluation/holdout.py & selection.py<br/>• thread hooks into confirm_scores() & evaluate_on_test()<br/>• patient-clustered bootstrap 95% CIs on any per-sample scores<br/>• safe test_guardrails() no-op when oof/probs absent"]
        EX["evaluation/explain.py & utils/data.py<br/>• skip ndim >= 4 / variable-shape tensors in attributions()<br/>• PyHealth 2.x tuple-schema formatting in _schema_names()"]
    end

    subgraph OptIn["Opt-In Domain Presets & Examples (Zero Core Coupling)"]
        SEG["segmentation.py<br/>UNET / UNET2D / UNET3D ModelSpecs + segmentation_space()<br/>picklable PatchPrepareData & SegmentationScorer<br/>segmentation_run_config() & segmentation_autoimprove_kwargs()"]
        CFG["examples/configs/autoimprove/segmentation.yaml<br/>RunConfig YAML preset"]
        EX_PY["examples/autoimprove_segmentation.py<br/>Supports MSD, CHAOS, KiTS23 (3D) & BCSS (2D)"]
        FUTURE["Future Tasks (CXR, EEG, APN, Survival)<br/>Work directly or pass picklable prepare_data / score_fn"]
    end

    SEG --> Core
    CFG --> EX_PY
    EX_PY --> SEG
    FUTURE --> Core
```

---

## Design Principles & Constraints

> [!IMPORTANT]
> **Zero Changes to Existing Defaults & Zero Modality Hardcoding in Core**
> - `DEFAULT_MODELS` and `TRAIN_PARAMS` in `pyhealth/autoimprove/search/space.py` and all defaults in `pyhealth/autoimprove/config.py` are **completely untouched**—existing EHR/tabular runs and YAML configs behave identically.
> - Core modules (`evaluation/training.py`, `evaluation/holdout.py`, `evaluation/selection.py`, `evaluation/explain.py`, `evaluation/guardrails.py`, `state.py`, `improver.py`, `utils/data.py`) do **not** import `monai`, `UNet`, `PatchDataset`, or any image processor class. Instead, they gain two optional, general Python-only hooks (`prepare_data=None`, `score_fn=None`) plus standard PyHealth `BaseModel.label_processors` support.
> - Just as `RunConfig` leaves Python-only objects (`proposer`, `space`, `features`, `task`) as first-class keyword arguments on `AutoImprover.__init__`, `prepare_data` and `score_fn` are passed in Python on `AutoImprover(..., config=..., prepare_data=..., score_fn=...)` (not deprecated `_LEGACY_KWARGS`).
> - All segmentation-specific presets live cleanly in an opt-in submodule `pyhealth/autoimprove/segmentation.py` (analogous to `with_xgboost` for tabular trees), and its hook callables are **top-level picklable callable dataclasses** so `search.workers > 1` (`isolate=True`) works out of the box.

> [!NOTE]
> **Scope with Post-`#1589` Generated-Code / Guardrail Turns**
> - In this branch (Phase 1), `prepare_data` and `score_fn` support `model` rounds, CV (`evaluation.cv_folds`), parallel workers (`search.workers > 1`), `confirm()`, `attribute()`, `explain()`, `evaluate_on_test()`, and `report()`.
> - When `score_fn` is provided, dense per-sample `oof` arrays are not materialized (`oof=None`), avoiding gigabyte `.npz` dumps for 3D volumes. If a user enables `guardrails.enabled=True` or includes `"code"` in `search.plan` alongside a custom `score_fn`, `RunState.__init__` fails fast with a clear `ValueError` explaining the limitation (custom `score_fn` support inside sandboxed `run_code_trial` can be added as a focused follow-up if needed).

---

## Proposed Changes

### 1. General, Modality-Agnostic Improvements in Core `autoimprove`

#### [MODIFY] `pyhealth/autoimprove/evaluation/training.py`
1. **Resolve `BaseModel.label_processors` via `_label_processor(model)`**:
   - Add `_metrics_fn_for_model(model)`: calls `_label_processor(model)` (from `pyhealth.trainer`) and uses `label_proc.metrics_fn` when available, falling back to `get_metrics_fn(model.mode)`.
   - Use `_metrics_fn_for_model(model)` in `score()` and `fit_predict()`, and pass an optional `metrics_fn` into `score_predictions(...)` so models like `UNet`/`UNet2D`/`UNet3D` and `APN` never crash with `ValueError: Mode ... is not supported`.
2. **Batch-size-aware inference, `max_grad_norm`, and `check_models()` probing**:
   - In `train_pipeline(...)`: forward `max_grad_norm=tp.get("max_grad_norm")` to `Trainer.train(...)` when present in `config.train_params`.
   - In `fit_predict(...)` / `predict(...)` / `score(...)`: derive a safe inference `batch_size` when `config.train_params` sets a small `batch_size` (`< 64`) instead of always forcing `batch_size=256` on high-memory inputs (2D/3D images, long signals, graphs).
   - In `check_models(..., prepare_data=None)`:
     - Cap the probe sample count by `space.train_params["batch_size"].default` when smaller than `n_samples=32` (minimum `min(2, len(dataset))`), preventing false-positive OOM rejections on memory-heavy models.
     - When `prepare_data` is given, instantiate each model on `probe` (`SampleDataset`) first, then transform via `probe_train, _ = prepare_data(probe, probe, config, seed)` and draw the single probe batch from `get_dataloader(probe_train, probe_batch_size)` instead of trying to collate lazy/variable-shape raw volumes.
3. **Optional general hooks (`prepare_data=None`, `score_fn=None`) + worker isolation (`workers > 1`)**:
   - `prepare_data(train_dataset, val_dataset, config, seed) -> (train_data, val_data)`: transforms splits into PyTorch `Dataset`s for `get_dataloader` *after* `model = model_cls(train_dataset, **model_kwargs)` is constructed on the original `SampleDataset`. Threaded into `train_pipeline()`, `fit_predict()`, `run_config()`, `run_config_cv()`, and `check_models()`.
   - `score_fn(model, dataset, config, metrics) -> dict[str, Any]`: optional streaming/custom evaluator used by `fit_predict()`, `run_config()`, and `run_config_cv()`. Accepts either `{metric_name: float, ...}` or `{"metrics": {...}, "sample_scores": {metric_name: 1D_array}, "patient_ids": [...]}`.
   - Thread `prepare_data` and `score_fn` into the child-process payloads of `run_fit_predict_job` and `run_config_cv_job` so `search.workers > 1` (`isolate=True`) works seamlessly with picklable callables.

#### [MODIFY] `pyhealth/autoimprove/utils/data.py`
1. **PyHealth 2.x tuple-schema formatting in `_schema_names()`**:
   - Format `{"image": ("nifti", {...})}` or `{"x": ("sequence", {...})}` as `image (nifti)` / `x (sequence)` instead of `image (tuple)`.

#### [MODIFY] `pyhealth/autoimprove/state.py` & `pyhealth/autoimprove/improver.py`
1. **First-class `prepare_data` and `score_fn` arguments**:
   - Add `prepare_data: Callable | None = None` and `score_fn: Callable | None = None` to `AutoImprover.__init__` and `RunState.__init__` (alongside `proposer`, `space`, `features`, `task`, with no deprecation warning).
   - Thread `self.prepare_data` and `self.score_fn` into `RunState._check_models()` and `RunState._run_config()`.
2. **Broader `DEFAULT_METRIC`**:
   - Add `"timeseries_binary": "pr_auc"`, `"timeseries_multiclass": "f1_macro"`, `"timeseries_multilabel": "pr_auc_samples"`, `"timeseries_regression": "mse"`, `"segmentation_binary": "dice"`, `"segmentation_multiclass": "dice"` to `DEFAULT_METRIC`.
   - When `dataset.output_processors` is not a `LabelProcessor` (so `_label_mode()` returns `"unknown"`), respect explicit `search.metric` cleanly without failing anywhere (and infer mode from model/space when helpful).
3. **Clear guardrails / code-round validation**:
   - Raise a clear `ValueError` in `RunState.__init__` if `score_fn is not None` is combined with `guardrails.enabled=True` or `"code"` in `search.plan`, rather than failing obscurely mid-run.

#### [MODIFY] `pyhealth/autoimprove/evaluation/selection.py`
- Thread `prepare_data=state.prepare_data` and `score_fn=state.score_fn` in `confirm_scores(...)` → `run_config_cv(...)`.

#### [MODIFY] `pyhealth/autoimprove/evaluation/holdout.py` & `pyhealth/autoimprove/evaluation/guardrails.py`
1. **General per-sample bootstrap 95% CIs in `evaluate_on_test()`**:
   - Keep `state.mode == "binary"` with `score_fn is None` **100% unchanged**.
   - Thread `prepare_data=state.prepare_data` and `score_fn=state.score_fn` into `evaluate_on_test()`.
   - Whenever `score_fn` returns 1D per-sample `sample_scores` for `state.metric`, compute patient-clustered bootstrap 95% CIs (using `pyhealth.metrics.bootstrap._resample_indices` grouped by `patient_ids`, ignoring `NaN`s) for `best`, `baseline`, `top`, `difference` (`best - baseline`), and `top_minus_best`—working identically for segmentation Dice, per-stay regression error, or per-recording signal metrics. `evaluation/report.py` already renders these automatically via `has_intervals(test)` and `_ci(...)`.
   - When `score_fn is None` on non-binary models, use the resolved label-processor `metrics_fn` instead of raw `get_metrics_fn(state.mode)` so custom-label models (`UNet`, `APN`) never raise `ValueError`.
2. **Safe `test_guardrails()` no-op**:
   - Return `{}` cleanly in `guardrails.test_guardrails()` when `y_true is None` or `not probs`.

#### [MODIFY] `pyhealth/autoimprove/evaluation/explain.py`
- In `attributions()` and `_numeric_means()`: skip input fields whose tensors have `ndim >= 4` (2D images, 3D volumes, spectrograms) or mismatched shapes across batches, recording `skipped[key] = "spatial or variable-shape tensor: per-column attribution does not apply"` instead of crashing or OOMing.
- In `explain_selection()`: thread `prepare_data=state.prepare_data` into `train_pipeline(...)`.

---

### 2. Opt-In Segmentation Preset Module

#### [NEW] `pyhealth/autoimprove/segmentation.py`
Isolates all segmentation-specific building blocks outside core `autoimprove` so any 2D/3D segmentation dataset (`MSD`, `CHAOS`, `KiTS23`, `BCSS`, or custom NIfTI/DICOM/PNG datasets) plugs into `AutoImprover` cleanly, using PyHealth's existing imaging stack (`pyhealth.datasets.imaging.patches.PatchDataset`, `pyhealth.sampler.PatchSampler`, `pyhealth.models.unet`, `pyhealth.metrics.segmentation`):
- `UNET`, `UNET2D`, `UNET3D` `ModelSpec`s (`base_channels`, `depth`, `norm`, `bilinear`, `dropout`, `dice_weight`, `ce_weight`, with plain-language `meaning`s for reports and appropriate interpretability `rung`).
- `segmentation_space(spatial_dim=3, patch_sizes=(32, 64), ...)`: returns a `SearchSpace` with segmentation-appropriate `train_params` (`epochs`, `lr`, `weight_decay`, `batch_size`, `patience`, `max_grad_norm`, `patch_size`, `foreground_prob`, `num_patches`).
- `PatchPrepareData` (top-level picklable callable dataclass) + `patch_prepare_data(...)` factory: wraps `SampleDataset`s in `PatchDataset` + seeded `PatchSampler` using `config.train_params` (`patch_size`, `foreground_prob`, `num_patches`), with deterministic center/foreground validation patches for early stopping.
- `SegmentationScorer` (top-level picklable callable dataclass) + `segmentation_score_fn(overlap=0.5, batch_size=8, ...)` factory: streaming case-level evaluator wrapping `sliding_window_inference`, `remap_class_mask` (supporting partial annotations like CHAOS Task 4), `dice_score`, `iou_score`, and `per_class_segmentation_metrics`, returning aggregate `metrics`, per-case `sample_scores`, and `patient_ids` in O(1) volume memory (enabling patient-level bootstrap 95% CIs on test).
- Convenience factories aligned with `RunConfig`:
  - `segmentation_run_config(spatial_dim=3, ...) -> RunConfig`: returns a typed `RunConfig` (`search.metric="dice"`, `search.report_metrics=["iou"]`, sensible `UNet3D`/`UNet2D` baseline).
  - `segmentation_autoimprove_kwargs(spatial_dim=3, patch_sizes=(32, 64), overlap=0.5, config=None) -> dict[str, Any]`: returns `{"config": ..., "space": ..., "prepare_data": ..., "score_fn": ...}` ready to unpack into `AutoImprover(train_ds, val_ds, **segmentation_autoimprove_kwargs(...))` with zero deprecated kwargs.

#### [MODIFY] `pyhealth/autoimprove/__init__.py`
- Keep all existing exports unchanged; additionally export `UNET`, `UNET2D`, `UNET3D`, `PatchPrepareData`, `SegmentationScorer`, `segmentation_space`, `patch_prepare_data`, `segmentation_score_fn`, `segmentation_run_config`, and `segmentation_autoimprove_kwargs`.

---

### 3. YAML Config, Runnable Example & Unit Tests

#### [NEW] `examples/configs/autoimprove/segmentation.yaml`
- Clean `RunConfig` YAML preset following the conventions of `examples/configs/autoimprove/*.yaml` (`search`, `budget`, `baseline`, `proposer`, `evaluation`, `output`).

#### [NEW] `examples/autoimprove_segmentation.py`
- Supports **MSD** (`--dataset {hippocampus,prostate,spleen}`, default `hippocampus` with `--download`), **CHAOS** (`--dataset chaos --chaos-task {1_liver_ct_mri,...,5_abdominal_mri}`), **KiTS23** (`--dataset kits23 --root ...`), and **BCSS** (`--dataset bcss --root ...`, 2D pathology).
- Accepts `--config examples/configs/autoimprove/segmentation.yaml`, `--llm {none,claude,openai,gemini}`, `--rounds`, `--proposals`, `--cv-folds`, `--workers`, `--max-cases`, `--device`, `--run-dir`, and `--cache-dir`.
- Demonstrates passing `**segmentation_autoimprove_kwargs(...)` with `RunConfig` into `AutoImprover`, running `run()`, `attribute()`, `evaluate_on_test()`, and `report()`.

#### [NEW] `tests/core/test_autoimprove_segmentation.py`
- **General core mechanism tests**:
  - Custom `prepare_data` & `score_fn` on non-imaging tasks (both `workers=1` and `workers=2` isolated worker processes with picklable callables).
  - `_metrics_fn_for_model` via `_label_processor` on custom-label models (`UNet` / custom `BaseModel.label_processors`).
  - `_schema_names()` tuple-schema formatting and `DEFAULT_METRIC` coverage.
  - `check_models()` batch-size capping and `prepare_data` probing.
  - `explain.attributions()` cleanly skipping 4D/5D spatial tensors and variable-shape fields.
  - `confirm()` threading `prepare_data` & `score_fn`.
  - Fail-fast `ValueError` when combining `score_fn` with `guardrails.enabled=True` or `"code"` rounds.
- **Segmentation preset end-to-end tests**:
  - 3D `MSD`-style variable-shape lazy NIfTI volumes + `CHAOS`-style partial `class_mask` + 2D `UNet2D` smoke test.
  - `cv_folds=2`, `confirm()`, `attribute()`, `evaluate_on_test()` patient-level bootstrap 95% CIs (`best`, `baseline`, `difference`), and `report()` verifying CIs render properly.

---

## Verification Plan

### Automated Tests
```bash
# 1. New general hooks + segmentation preset unit tests
python -m unittest tests/core/test_autoimprove_segmentation.py -v

# 2. Full regression check on all existing autoimprove & segmentation tests
python -m unittest \
  tests/core/test_autoimprove.py \
  tests/core/test_autoimprove_config.py \
  tests/core/test_autoimprove_search.py \
  tests/core/test_autoimprove_rounds.py \
  tests/core/test_autoimprove_features.py \
  tests/core/test_autoimprove_knowledge.py \
  tests/core/test_autoimprove_evidence.py \
  tests/core/test_autoimprove_analysis.py \
  tests/core/test_autoimprove_codegen.py \
  tests/core/test_autoimprove_guardrails.py \
  tests/core/test_autoimprove_layout.py \
  tests/core/test_autoimprove_llm.py \
  tests/core/test_autoimprove_store.py \
  tests/core/test_unet_segmentation.py \
  tests/core/test_msd_segmentation_task.py \
  tests/core/test_chaos_segmentation_task.py -v
```

### Manual Verification
```bash
python examples/autoimprove_segmentation.py \
  --dataset hippocampus --download --max-cases 20 --proposals 2 --rounds 2 --cv-folds 2 \
  --run-dir runs/seg_smoke
```
