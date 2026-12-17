<div align="center">

<h1>LeanGS：通过注意力加权删点与分解式视角相关颜色，实现紧凑三维高斯表示</h1>
<h2>2026 年 ACM 国际多媒体会议</h2>

Mingda Xu（许明达）<sup>&#42;</sup> &nbsp; · &nbsp; Xuanchen Lu<sup>&#42;</sup> &nbsp; · &nbsp; Boyu Cao &nbsp; · &nbsp; Xiaohan Zhang &nbsp; · &nbsp; Qi Liu<sup>†</sup>

华南理工大学<br>
<sub>* 共同第一作者 &nbsp; · &nbsp; † 通讯作者</sub>

[🌐 论文主页](https://xmdcv.github.io/LeanGS-demo/paper/) &nbsp; | &nbsp; [📄 论文](https://doi.org/10.1145/3767308.3835628) &nbsp; | &nbsp; [🎮 交互演示](https://github.com/xmdcv/LeanGS-demo) &nbsp; | &nbsp; [英文说明](README.md)

</div>

<p align="center">
  <img src="assets/teaser-web.webp" width="800" alt="论文中的视觉质量对比、模型大小与方法排序图" />
</p>

## 🚀 本方法的特点

本方法在训练中同时减少高斯点数量和逐点存储开销，直接输出可渲染的紧凑三维表示。

- **📦 模型紧凑：** 论文中 13 个场景的平均模型大小为 **24.88 MB（兆字节）**，相对标准三维高斯表示减少 **96.3%**。
- **🎨 保留视觉质量：** 论文评测中的平均峰值信噪比仅下降 **0.06 dB（分贝）**。
- **🎯 注意力加权删点：** 根据渲染贡献的能量保留目标推导场景自适应删点预算。
- **🧩 分解式视角相关颜色：** 用共享学习基底上的 5 个标量混合权重替代 48 个球谐系数，将逐点属性从 **62 个降至 22 个**。
- **🔧 兼容进一步压缩：** 论文中的额外训练后量化将模型大小进一步降至 **9.2 MB（兆字节）**。

## 🏗️ 方法概览

<img src="assets/pipeline.png" width="100%" alt="注意力加权删点与分解式视角相关颜色的方法流程图" />

两个模块分别减少冗余高斯点和逐点颜色存储开销，在可选的训练后压缩之前，从表示本身得到紧凑模型。

## 🚀 快速开始

需要带英伟达显卡的 Linux（操作系统）、CUDA（显卡计算开发工具）及兼容的编译器。原环境文件指定 Python（编程语言）3.7.13、PyTorch（深度学习框架）1.12.1、CUDA（显卡计算运行库）11.6。

在仓库根目录执行：

```bash
conda env create --file environment.yml
conda activate fastgs
```

`fastgs`（运行环境名称）对应本项目的安装配置。`submodules/`（底层扩展源码目录）内已包含依赖源码，安装时在本机重新编译。

## 🎯 数据与训练

先按[数据准备说明](docs/DATASETS.md)放好数据。下面以自行车场景的固定秩5配置为例：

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

`train.py`（训练入口）通过 `--use_lr_vdcf`（启用分解式视角相关颜色）选择颜色模型；`--lr_vdcf_k 5`（设置共享颜色基底数量为5）与 `--prune_top_k 4`（每点贡献统计使用前4个可见视角）对应不同参数；`--prune_ratio 0.25`（本入口使用的固定删点比例为四分之一）。

## 📊 渲染与评测

```bash
CUDA_VISIBLE_DEVICES=0 python render.py \
  -m ./output/leangs/bicycle --iteration 30000 --skip_train \
  --use_lr_vdcf --lr_vdcf_k 5 --mult 0.5

CUDA_VISIBLE_DEVICES=0 python metrics.py -m ./output/leangs/bicycle
```

`render.py`（渲染入口）应显式传入与训练一致的颜色模型选项。`metrics.py`（图像质量评测入口）读取渲染结果与对应真实图像。搬运模型时需要同时保留点云文件及对应颜色基底网络权重。

完整13个场景可通过 `scripts/train_all.sh`（批量训练启动脚本）与 `scripts/evaluate_all.sh`（批量渲染评测启动脚本）运行；数据目录、输出目录与显卡选择方式见英文首页。各场景的具体超参数见实验运行说明。

## 📖 引用与来源

论文引用格式见英文首页，`CITATION.cff`（机器可读的引用信息文件）也提供论文条目。代码基于 FastGS（快速三维高斯训练基准）和原始三维高斯实现。已有版权头和许可按原文保留，各组件的许可入口见[第三方来源说明](THIRD_PARTY_NOTICES.md)。
