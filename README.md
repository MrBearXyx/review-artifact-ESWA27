# BADR · Box-Aware Diffusion Refinement for Classroom Behavior Detection

[中文使用说明](README.zh-CN.md)

This repository integrates BADR into the full DiffusionDet detector. The model, training, evaluation and inference entry points run directly from this repository after installing the dependencies listed below.

This release contains the R50-FPN BADR model, its matched DiffusionDet baseline, the two single-module ablations and the four BOX-POS encoding controls used in the revised paper. The training entry implements shared initialization across variants, independent random streams, EMA evaluation, development-AP selection and checkpoint resume checks. The public release focuses on the diffusion family.

## Environment

The recorded Linux environment used Python 3.10.20, PyTorch 2.4.1+cu124, torchvision 0.19.1+cu124, CUDA 12.4 and Detectron2 0.6 at commit `b599f139756bd3646a26a909caf86a1a159e53a7`. Use a CUDA-capable GPU, a compatible NVIDIA driver, a matching CUDA toolkit/compiler for the Detectron2 build, and a clean Python 3.10 environment. Run commands from the repository root. [Detectron2 installation instructions](https://detectron2.readthedocs.io/en/latest/tutorials/install.html)

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@b599f139756bd3646a26a909caf86a1a159e53a7'
```

Obtain the **COCO-Res50** pretrained detector from the [upstream model table](https://github.com/ShoufaChen/DiffusionDet#models). Save it as `weights/diffdet_coco_res50.pth`. The experiment used SHA-256 `3b131c7af09dd522a4297db2201dfe7d5e03c71693dab02bbcc927d2639ec6ea`. A final BADR EMA checkpoint can be produced by training as below.

## Single-image inference

Use the matching dataset configuration and trained EMA checkpoint. Place the separately distributed seed-17 weights in `weights/`, or use the `model_best.pth` produced by training.

```bash
python tools/predict.py --config-file configs/ccnu_full.yaml --weights weights/ccnu_badr_s17_ema.pth --input classroom.jpg --output work/prediction.json
```

For SCB-2025 use `configs/scb_full.yaml` and `weights/scb_badr_s17_ema.pth`. File sizes and checksums are listed in the [inference weight manifest](protocol/inference_weights.json). The output contains one class ID, class name, confidence score and pixel-space XYXY box per detection, in original-image coordinates. Use `--score-threshold` for display. To replay an evaluation image's diffusion noise, supply its original dataset identifiers via `--image-id` and `--rng-file-name`. A new image can use the defaults.

To export inference weights from your own trusted training checkpoint, run `python tools/export_ema.py --checkpoint work/ccnu_full_s17/model_best.pth --output weights/my_ccnu_ema.pth`. Use the original training checkpoint and run directory to resume optimization.

## Data

Supply your authorized CCNU-SLB or SCB-2025 copy, with `images/train`, `images/val`, `labels/train` and `labels/val` under one dataset root. These directory names refer to the original source folders. The released split index determines which images enter each revised partition. The preparer checks the bytes of every image and fingerprints of the ordered annotation boxes, verifies the exact reference geometry, and writes portable COCO annotations plus a machine-local manifest. A different release of a dataset can fail these checks. If you already have the experiment's frozen COCO annotations, add `--frozen-dir /path/to/splits` (files such as `ccnu_train.json`); image files are still read below your supplied root.

```bash
python tools/prepare_data.py --dataset ccnu --root /path/to/CCNU_SLB --output work/data-ccnu
python tools/prepare_data.py --dataset scb --root /path/to/SCB2025_Merged --output work/data-scb
```

| Dataset | Train images | Dev images | Original held-out pool | Reported test images / boxes |
|---|---:|---:|---:|---:|
| CCNU-SLB | 7,780 | 1,667 | 1,667 | 303 / 9,953 |
| SCB-2025 | 11,415 | 2,446 | 2,446 | 465 / 2,067 |

The two reported test lists were selected retrospectively from the respective pools, informed by model results. The CCNU list followed comparisons of candidate removals and restorations. The SCB list expanded a performance-informed list for class coverage. Reported rankings and five-seed differences describe these lists. Image IDs are local to each dataset **and split**. Membership, category order, group IDs and counts are under `protocol/`. The release contains no classroom images or raw annotations.

## Train and evaluate

Example for CCNU-SLB, seed 17. Use `scb` throughout for SCB-2025. The first command creates the common initialization for one dataset/seed. Reuse it across **all** variants for that dataset/seed. Use a different output directory for each run.

```bash
mkdir -p work/init
python model/revision_entry.py --config-file configs/ccnu_full.yaml --data-manifest work/data-ccnu/manifest.json --create-init work/init/ccnu_s17.pth
python model/revision_entry.py --config-file configs/ccnu_full.yaml --data-manifest work/data-ccnu/manifest.json --init-checkpoint work/init/ccnu_s17.pth
python model/revision_entry.py --config-file configs/ccnu_full.yaml --data-manifest work/data-ccnu/manifest.json --eval-only --weights work/ccnu_full_s17/model_best.pth --eval-split dev --eval-output work/ccnu-full-s17-dev
python model/revision_entry.py --config-file configs/ccnu_full.yaml --data-manifest work/data-ccnu/manifest.json --eval-only --weights work/ccnu_full_s17/model_best.pth --eval-split test --eval-output work/ccnu-full-s17-pool
python tools/score_reported.py --dataset ccnu --prepared work/data-ccnu --evaluation work/ccnu-full-s17-pool --output work/ccnu-full-s17-reported.json
```

Use `--resume` on the training command to continue an interrupted run in place. Evaluation output directories must be new. In the independent dev evaluation, compare the bbox AP in `metrics.json` with `best_dev_ap` in the run's `entry_train.json` (archived tolerance 0.001 AP points). The entry reloads the EMA from the selected checkpoint and uses inference RNG seed 104729. First run inference on the **entire** original held-out pool in its frozen order. The last command scores the stored predictions on the reported IDs using the official COCO bbox evaluator, maxDets 100. The detector keys diffusion draws to the evaluation seed, image ID and file-name identity. Preserve the original identities when reproducing individual predictions.

### Configurations and seeds

Each of the following suffixes exists for both `ccnu_` and `scb_`. `full` enables both modules, `baseline` disables both, `boxpos` and `dnpos` enable one each. For the DNPOS-off encoding comparison, use `boxpos` (proposal coordinate maxima + MLP), `boxpos_image_mlp`, `boxpos_envelope_sine` and `boxpos_image_sine`. The implementation key `envelope` denotes the proposal coordinate maxima defined in the paper. The 14 YAML files are expanded archived seed-17 configurations with local paths rewritten. Original source and configuration hashes appear in `protocol/config_provenance.json`.

Report seeds **17, 42, 2026, 3407, 9001**. For other seeds append Detectron2 overrides to **every** initialization, training and evaluation call, e.g. `SEED 42 OUTPUT_DIR work/ccnu_full_s42`, and change the initialization, checkpoint and evaluation paths accordingly. CCNU-SLB uses 60,000 updates, 100 auxiliary queries and noise 0.10. SCB uses 50,000 updates, 120 queries and noise 0.20. Both use batch 8 on one GPU. Select the earliest checkpoint attaining maximum development COCO AP. The reference tables in `protocol/*_reference_results.csv` give each of the 40 factorial runs' six original test metrics plus identifiers for their selected checkpoints and full-pool predictions.

## Release verification

We rebuilt both split manifests from the original YOLO-format datasets and checked all 27,421 image files and their ordered bounding-box records. From the portable code, we independently evaluated the archived seed-17 full BADR EMA checkpoint for each dataset, using the original software environment. Both full-pool prediction files matched the archived SHA-256 byte for byte. All six reported-list AP metrics matched their unrounded archived values. The rebuilt SCB seed-17 common initialization also matched the archived common-tensor hash. These checks used existing trained checkpoints. The full multi-seed training campaign was not repeated while packaging the release. [Validation record](protocol/release_validation.json)

The integrated release was additionally exercised from a clean extraction on the recorded environment. On one image per dataset, both the original and compact EMA checkpoints reproduced every archived detection, including its class, score and coordinates. A separate two-update CPU run exercised both loss branches and independently re-evaluated its selected checkpoint. [Integrated release checks](protocol/integrated_release_checks.json)

## Attribution

See [sources and licensing notices](NOTICE.md) for upstream terms, preserved credits and changes made for this release.
