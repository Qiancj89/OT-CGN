# OT-CGN

Source code for the in-house experiments in **OT-CGN: An Interpretable Multimodal Ultrasound Framework for Preoperative Ovarian Tumor Assessment**.

This distribution includes the primary model, the original baseline and ablation implementations, repeated-seed evaluation, matched controls, transport and orthogonality sensitivity analyses, and reader-study statistics. It does not contain clinical data, reader responses, case keys, model weights, or patient-level prediction exports.

## Installation

Use Python 3.9 or later. The local training environment used PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 11.8. Install matching PyTorch and torchvision builds for your GPU, then install the remaining dependencies:

```cmd
python -m pip install -r requirements.txt
```

Training initializes torchvision backbones with pretrained weights. The first run needs the corresponding weights in the local cache or network access to download them. Checkpoint evaluation utilities that explicitly disable pretrained initialization do not need this download. Several historical inference entry points require CUDA.

## Data Access and Layout

B-mode images, CEUS images, masks, clinical records, and reader-study materials are restricted. Access for non-commercial scientific research requires an application to the corresponding author. This repository does not grant access to these data. No license for the clinical data is implied by publication of the source code.

By default, private data are expected under `data/`. Alternatively set `OTGCN_DATA_ROOT` to an approved local data directory before launching Python. This changes file locations, not the data split or model configuration.

```text
data/
  advanced_clinical_data.csv
  advanced_test_clinical_data.csv
  augmented_dataset/
    train/<class>/<record_id>/Original/<image files>
    train/<class>/<record_id>/Mask/<matching .png masks>
    val/<class>/<record_id>/Original/<image files>
    val/<class>/<record_id>/Mask/<matching .png masks>
  PreprocessedTestData/
    <class>/<record_id>/Original/<image files>
    <class>/<record_id>/Mask/<matching .png masks>
```

`English_Name` links each CSV record to its folder. Identifiers should be de-identified consistently before any approved transfer. Filenames containing `zy_left` identify paired CEUS views and `zy_right` paired B-mode views. Other images are supplementary B-mode views. Augmented training filenames retain the loader's `_aug_` grouping convention. Preserve the supplied filenames and split for reproduction.

The model uses these seven concept targets: `Internal_Echo`, `Morphology`, `Boundary`, `Solid`, `Separation`, `Nipple`, and `Blood_Flow`. Internal echo uses model indices 0-3. The other concepts and `Malignant` are binary. The ten tabular inputs are `age`, `menopausal`, `max_diam`, `HE4`, `AFP`, `CEA`, `CA125`, `CA153`, `CA199`, and `CA724`. The historical all-experiments preflight additionally requires `NSE` and `CY211`, although these are not model inputs. Supply the finalized, consistently encoded CSVs. Do not subtract one from an already encoded Internal Echo column.

## Entry Points

Run commands from the repository root unless indicated otherwise. Commands in this section start training or inference and can take substantial time. No training is triggered by importing the modules.

| Experiment | Source |
| --- | --- |
| Primary architecture, including SA-OT, MIL, concept prediction, GCN, and decoder | `advanced_models.py` |
| Primary training, dataset loading, validation, and losses | `train_advanced.py` |
| Primary test inference and metrics | `inference_advanced.py` |
| Original development-fold training and fixed-test evaluation | `train_kfold.py` |
| Architecture baseline models and training | `exp_baseline/` |
| Comprehensive architecture evaluation | `exp_evaluation/eval_clinical_comprehensive.py` |
| Ablation models, training, and single-run inference | `exp_ablation/` |
| Biomarker logistic-regression baselines | `BSPC_revision_experiments/biomarker_baselines.py` |
| Three-seed inference, bootstrap/permutation statistics, and Holm adjustment | `BSPC_revision_experiments/evaluate_multiseed.py` |
| Paired comparisons of original architecture checkpoints | `BSPC_revision_experiments/evaluate_original_baselines.py` |
| Matched No_Transport and No_BM_Input experiments | `BSPC_revision_experiments/controlled_ablation/` |
| Concept dimension, orthogonality weight, epsilon/iteration sensitivity, and feature alignment | `BSPC_revision_experiments/sensitivity/` |
| Parameter counts and learned residual coefficient | `BSPC_revision_experiments/model_parameter_counts.py`, `inspect_gamma.py` |
| Grad-CAM and descriptive concept-error analysis | `grad_cam_vis.py`, `concept_correlation_analysis.py` |
| Contour export, counterbalanced case scheduling, and reader-study analysis | `BSPC_revision_experiments/intervention_reader_study/` |

### Primary and Original Experiments

```cmd
python train_advanced.py
python inference_advanced.py
python train_kfold.py
```

The original `train_kfold.py` algorithm is retained. Only filesystem configuration has been made portable. It pools the existing development records for its historical KFold procedure and evaluates each resulting model on the same fixed test cohort. It is not a new patient-grouped cross-validation protocol.

The historical in-house pipeline is also included:

```cmd
run_all_experiments.cmd --dry-run
run_all_experiments.cmd
```

Its dry run checks the approved data layout, cohort-specific counts, and installed dependencies before printing commands. A fresh execution archives earlier outputs under this repository, not the original research workspace. Rerun the command to continue completed stages. The pipeline includes the original five-fold procedure but does not include the later matched-control fits or the separate reader study. Those entry points are listed below. Do not copy private run-state files into the repository.

### Repeated Seeds and Matched Controls

```cmd
BSPC_revision_experiments\run_multiseed_ablation.cmd
BSPC_revision_experiments\run_multiseed_evaluation.cmd
BSPC_revision_experiments\run_original_baseline_evaluation.cmd
python BSPC_revision_experiments\controlled_ablation\run.py --mode all
python BSPC_revision_experiments\controlled_ablation\analyze_completed.py
```

The repeated-seed experiment uses seeds 11, 29, and 47. Training supports resumption from complete optimizer checkpoints where available. The CMD multiseed launcher skips a directory containing `best_combined_model.pth` for compatibility with completed historical runs. A best-weight file alone does not prove that an interrupted run finished 200 epochs, so inspect the log before reusing such a directory. The matched-control runner verifies the existing Full checkpoints and their data hashes before training or evaluation.

To recompute multiseed statistics from locally available predictions without model inference:

```cmd
python BSPC_revision_experiments\evaluate_multiseed.py --aggregate-only
python BSPC_revision_experiments\verify_multiseed_outputs.py
```

### Sensitivity Analysis

```cmd
BSPC_revision_experiments\sensitivity\run_optional_training_sensitivity.cmd
BSPC_revision_experiments\sensitivity\run_fast_sensitivity.cmd
python BSPC_revision_experiments\sensitivity\analyze_completed_sensitivity.py
```

The first command launches the four concept-dimension/nonzero-weight training configurations. The second perturbs epsilon and iteration count while keeping a Full checkpoint fixed. `rescore_pair_proxies.py` provides the associated feature-proxy rescoring utility. Frozen perturbations are separate from retrained sensitivity configurations.

### Reader Study

`export_reader_aid.py` exports predicted segmentation contours and a separate coordinator prediction CSV. In the reported reader study, readers received contours only, not model malignancy probabilities or concept predictions.

`prepare_reader_study.py` creates the de-identified case mapping, counterbalanced two-session schedule, and reader-facing packets. The public copy defaults to contour-only aid. The optional `--include-model-text` flag supports a different, explicitly requested protocol and was not used in the reported study. Check and remove burned-in identifiers before distributing any images. Keep `COORDINATOR_ONLY` private. The packet-preparation script expects a flat `PreprocessedTestData/<record_id>/Original/` layout. Recursive model loaders also accept an intervening class directory.

```cmd
BSPC_revision_experiments\intervention_reader_study\export_reader_aid.cmd
BSPC_revision_experiments\intervention_reader_study\prepare_reader_study.cmd
```

`analyze_filled_reader_workbooks.py` reproduces the completed three-reader analysis, including available-case handling, exclusion of conflicting condition records, stratified paired AUC bootstrap intervals, and exact conditional McNemar tests. It expects the approved original forms and coordinator files at the following local paths under `BSPC_revision_experiments/intervention_reader_study/`:

- The three returned workbooks, using the original names referenced by `FILES` in the script.
- `reader_packets/COORDINATOR_ONLY/case_key_with_ground_truth.csv`.
- `reader_packets/COORDINATOR_ONLY/reader_schedule.csv`.
- `reader_aid/protocol.json` and its referenced approved checkpoint.

```cmd
python BSPC_revision_experiments\intervention_reader_study\analyze_filled_reader_workbooks.py
```

These inputs are intentionally not distributed. Chinese workbook and sheet-name strings are retained because they are input-format identifiers, not comments. `analyze_reader_study.py` is the generic template-format analyzer and is not a substitute for the completed-form analyzer used for the reported results.

## Validation Without Training

```cmd
python validate_release.py
python BSPC_revision_experiments\test_multiseed_evaluation.py
python BSPC_revision_experiments\controlled_ablation\test_controls.py
```

These checks do not train models or read clinical data. The architecture check initializes models without downloading pretrained weights.