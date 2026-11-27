# BADR · Box-Aware Diffusion Refinement for Classroom Behavior Detection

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
