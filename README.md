<div align="center">

<h1>LeanGS: Compact 3D Gaussian Splatting with Attention-Weighted Pruning and Factored View-Dependent Color</h1>
<h2>ACM Multimedia 2026</h2>

<a href="https://github.com/xmdcv">Mingda Xu</a><sup>&#42;</sup> &nbsp; · &nbsp; Xuanchen Lu<sup>&#42;</sup> &nbsp; · &nbsp; Boyu Cao &nbsp; · &nbsp; Xiaohan Zhang &nbsp; · &nbsp; Qi Liu<sup>†</sup>

South China University of Technology<br>
<sub>* Equal contribution &nbsp; · &nbsp; † Corresponding author</sub>

[🌐 Homepage](https://xmdcv.github.io/LeanGS-demo/paper/) &nbsp; | &nbsp; [📄 Paper](https://doi.org/10.1145/3767308.3835628) &nbsp; | &nbsp; [🎮 Interactive Demo](https://github.com/xmdcv/LeanGS-demo) &nbsp; | &nbsp; [中文说明](README_zh-CN.md)

</div>

<p align="center">
  <img src="assets/teaser-web.webp" width="800" alt="LeanGS preserves visual quality with smaller models; qualitative comparison and ranking from the paper." />
</p>

## 🚀 What Makes LeanGS Special?

LeanGS is a **compact 3D Gaussian Splatting framework** that reduces both the number of Gaussians and the storage needed for each one. It produces a compact representation directly during training.

- **📦 Compact models:** **24.88 MB** average model size across 13 scenes, a **96.3% storage reduction** relative to standard 3DGS.
- **🎨 Preserved visual quality:** only **0.06 dB average PSNR decrease** in the paper's evaluation.
- **🎯 Attention-weighted pruning:** derive scene-adaptive pruning budgets from an energy-retention objective over rendering contributions.
- **🧩 Factored view-dependent color:** replace 48 spherical-harmonic coefficients with five scalar weights over a shared learned basis, reducing per-Gaussian attributes from **62 to 22**.
- **🔧 Compatible with further compression:** optional post-hoc quantization reduces the model size to **9.2 MB**, as reported in the paper.

## 🏗️ Method Overview

<img src="assets/pipeline.png" width="100%" alt="LeanGS combines attention-weighted Gaussian pruning with factored view-dependent color." />

**Attention-weighted pruning** removes low-contribution primitives, while **factored view-dependent color** shares a learned view basis across Gaussians. The two modules reduce redundancy at the source, before any optional post-hoc compression.

## 🚀 Quick Start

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

## 📂 Datasets

Prepare the 13 scenes from Mip-NeRF 360, Tanks & Temples and Deep Blending as described in [Data preparation](docs/DATASETS.md). Datasets and trained models are stored separately from the source repository.

## 🎯 Training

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

## 📊 Rendering & Evaluation

Pass the color-model options explicitly when rendering the trained rank-5 model:

```bash
CUDA_VISIBLE_DEVICES=0 python render.py \
  -m ./output/leangs/bicycle --iteration 30000 --skip_train \
  --use_lr_vdcf --lr_vdcf_k 5 --mult 0.5

CUDA_VISIBLE_DEVICES=0 python metrics.py -m ./output/leangs/bicycle
```

The model consists of the point-cloud file **and** its learned view-basis weights; keep both when moving a checkpoint. See [Experiment guide](docs/EXPERIMENTS.md) for output paths and scene-specific settings.

## ⚡ Run All 13 Scenes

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

## 🗂️ Repository Structure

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

## 📖 Citation

```bibtex
@inproceedings{xu2026leangs,
  title     = {LeanGS: Compact 3D Gaussian Splatting with Attention-Weighted Pruning and Factored View-Dependent Color},
  author    = {Xu, Mingda and Lu, Xuanchen and Cao, Boyu and Zhang, Xiaohan and Liu, Qi},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835628}
}
```

## 🙏 Acknowledgements & Licenses

This implementation builds on [FastGS](https://github.com/fastgs/FastGS) and the original [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) codebase. Third-party sources retain their original copyright and license notices. The repository contains material under multiple licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md), [the inherited FastGS notice](LICENSE), [the original Gaussian Splatting license](LICENSE_ORIGINAL.md), and component-specific licenses under `submodules/`.
