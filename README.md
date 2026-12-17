<div align="center">

<img src="assets/project-banner.png" width="100%" alt="LeanGS: Compact 3D Gaussian Splatting with Attention-Weighted Pruning and Factored View-Dependent Color. ACM Multimedia 2026. 24.88 MB average model size, 96.3% smaller than standard 3DGS, and 0.06 dB PSNR decrease." />

**ACM Multimedia 2026**

<a href="https://github.com/xmdcv">Mingda Xu</a><sup>&#42;</sup> &nbsp; · &nbsp; Xuanchen Lu<sup>&#42;</sup> &nbsp; · &nbsp; Boyu Cao &nbsp; · &nbsp; Xiaohan Zhang &nbsp; · &nbsp; Qi Liu<sup>†</sup>

South China University of Technology<br>
<sub>* Equal contribution &nbsp; · &nbsp; † Corresponding author</sub>

<a href="https://doi.org/10.1145/3767308.3835628"><img src="assets/badges/paper.svg" alt="Read the paper" /></a>
<a href="https://github.com/xmdcv/LeanGS-demo"><img src="assets/badges/demo.svg" alt="Project page and interactive demos" /></a>
<a href="README_zh-CN.md"><img src="assets/badges/chinese.svg" alt="中文说明" /></a>
<a href="docs/DATASETS.md"><img src="assets/badges/data.svg" alt="Data preparation" /></a>
<a href="docs/EXPERIMENTS.md"><img src="assets/badges/experiments.svg" alt="Experiment guide" /></a>

[Overview](#overview) · [Method](#method) · [Getting started](#getting-started) · [Training](#train-one-scene) · [Evaluation](#render-and-evaluate) · [Citation](#citation)

</div>

## Overview

**Compact at the source. Ready to render.** LeanGS jointly removes redundant Gaussians and factors view-dependent appearance into a small set of per-Gaussian coefficients and a shared learned basis. Both modules operate during training, without requiring post-hoc compression to reach the reported model size.

| Average model size | Storage reduction | PSNR decrease | Evaluation |
| :---: | :---: | :---: | :---: |
| **24.88 MB** | **96.3%** | **0.06 dB** | **13 scenes · 3 datasets** |

<sub>Results reported in the paper, relative to standard 3DGS and before optional post-hoc compression. Browser export sizes are listed separately in the companion viewer.</sub>

### Project page & interactive scenes

The [companion repository](https://github.com/xmdcv/LeanGS-demo) contains the project website and **13 browser-based scenes** from Mip-NeRF 360, Tanks & Temples, and Deep Blending. It also supports local LeanGS and standard 3DGS model loading. This repository contains the training, rendering, and evaluation implementation.

## Method

| Keep the Gaussians that matter | Share the view-dependent color basis |
| :--- | :--- |
| **Attention-weighted pruning.** Interpret alpha blending as rendering attention, aggregate contributions over views, and use an energy-retention objective to derive scene-adaptive pruning budgets. | **Factored view-dependent color.** Use five scalar mixing weights over a shared learned basis, reducing per-Gaussian attributes from 62 to 22. |

<img src="assets/pipeline.png" width="100%" alt="LeanGS pipeline: attention-weighted pruning and factored view-dependent color" />

<details>
<summary><b>View the paper's qualitative comparison and rank analysis</b></summary>

<img src="assets/teaser-web.webp" width="100%" alt="Qualitative comparison with PUP 3D-GS and comparison of ranks across evaluated methods" />

The figure is reproduced from the paper. See the [paper](https://doi.org/10.1145/3767308.3835628) for comparison settings and the complete quantitative evaluation.

</details>

---

## Getting started

The environment targets Linux with an NVIDIA GPU, a CUDA toolkit with `nvcc`, and a compatible C++ compiler. The paper experiments used an RTX 4090. The source environment specifies Python 3.7.13, PyTorch 1.12.1 and CUDA runtime 11.6.

From the repository root:

```bash
conda env create --file environment.yml
conda activate fastgs
```

The environment name `fastgs` is inherited from the implementation's backbone. Required extension sources are included under `submodules/`; they are compiled locally during installation. If an extension needs to be rebuilt after installing PyTorch:

```bash
python -m pip install ./submodules/diff-gaussian-rasterization_fastgs
python -m pip install ./submodules/simple-knn
python -m pip install ./submodules/fused-ssim
```

## Data

Prepare the 13 scenes from Mip-NeRF 360, Tanks & Temples and Deep Blending as described in [Data preparation](docs/DATASETS.md). Datasets and trained models are stored separately from the source repository.

## Train one scene

Run the rank-5 bicycle configuration in the activated environment and replace the dataset path with your own:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  -s ./datasets/mipnerf360/bicycle \
  -m ./output/leangs/bicycle \
  -i images --eval --iterations 30000 \
  --densification_interval 500 --optimizer_type default \
  --test_iterations 30000 --save_iterations 30000 \
  --grad_abs_thresh 0.0012 \
  --use_lr_vdcf --lr_vdcf_k 5 --prune_top_k 4 --prune_ratio 0.25
```

## Render and evaluate

Pass the color-model options explicitly when rendering the trained rank-5 model:

```bash
CUDA_VISIBLE_DEVICES=0 python render.py \
  -m ./output/leangs/bicycle --iteration 30000 --skip_train \
  --use_lr_vdcf --lr_vdcf_k 5 --mult 0.5

CUDA_VISIBLE_DEVICES=0 python metrics.py -m ./output/leangs/bicycle
```

The model consists of the point-cloud file **and** its learned view-basis weights; keep both when moving a checkpoint. See [Experiment guide](docs/EXPERIMENTS.md) for output paths and scene-specific settings.

## Run all 13 scenes

Set the dataset locations, output directory and GPU, then run the training and evaluation launchers:

```bash
export NERF360_ROOT="$PWD/datasets/mipnerf360"
export TANDT_ROOT="$PWD/datasets/tanksandtemples"
export DB_ROOT="$PWD/datasets/deepblending"
export OUT_BASE="$PWD/output/leangs"
export CUDA_VISIBLE_DEVICES=0

bash scripts/train_all.sh
bash scripts/evaluate_all.sh
```

## Repository layout

```text
arguments/          Model and optimization options
gaussian_renderer/  Gaussian and factored-color rendering
scene/              Scene loading and Gaussian model implementations
utils/              Geometry, losses and learned view-basis utilities
submodules/         Bundled extension sources and their license notices
scripts/            Portable batch training and evaluation launchers
docs/               Data preparation and experiment instructions
train.py            Training entry point
render.py           Rendering entry point
metrics.py          Image quality evaluation
```

## Citation

```bibtex
@inproceedings{xu2026leangs,
  title     = {LeanGS: Compact 3D Gaussian Splatting with Attention-Weighted Pruning and Factored View-Dependent Color},
  author    = {Xu, Mingda and Lu, Xuanchen and Cao, Boyu and Zhang, Xiaohan and Liu, Qi},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835628}
}
```

## Acknowledgments and licenses

This implementation builds on [FastGS](https://github.com/fastgs/FastGS) and the original [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) codebase. Third-party sources retain their original copyright and license notices. The repository contains material under multiple licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md), [the inherited FastGS notice](LICENSE), [the original Gaussian Splatting license](LICENSE_ORIGINAL.md), and component-specific licenses under `submodules/`.
