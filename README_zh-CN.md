<div align="center">

<img src="assets/project-banner.png" width="100%" alt="LeanGS：通过注意力加权删点与分解式视角相关颜色，实现紧凑三维高斯表示。2026 年 ACM 国际多媒体会议论文。" />

**2026 年 ACM 国际多媒体会议论文**

Mingda Xu（许明达）<sup>&#42;</sup> &nbsp; · &nbsp; Xuanchen Lu<sup>&#42;</sup> &nbsp; · &nbsp; Boyu Cao &nbsp; · &nbsp; Xiaohan Zhang &nbsp; · &nbsp; Qi Liu<sup>†</sup>

华南理工大学<br>
<sub>* 共同第一作者 &nbsp; · &nbsp; † 通讯作者</sub>

[论文正式入口](https://doi.org/10.1145/3767308.3835628) &nbsp; · &nbsp; [项目网页与交互演示](https://github.com/xmdcv/LeanGS-demo) &nbsp; · &nbsp; [英文说明](README.md) &nbsp; · &nbsp; [数据准备](docs/DATASETS.md) &nbsp; · &nbsp; [实验指南](docs/EXPERIMENTS.md)

</div>

## 项目概览

**从表示本身减少冗余，保留可以直接渲染的紧凑场景。** 本方法在删去冗余高斯点的同时，用每点少量系数与共享颜色基底表示视角相关颜色，两个模块共同参与训练。

| 平均模型大小 | 存储减少比例 | 峰值信噪比下降 | 评测范围 |
| :---: | :---: | :---: | :---: |
| **24.88 MB（兆字节）** | **96.3%** | **0.06 dB（分贝）** | **13 个场景 · 3 个数据集** |

以上为论文报告的结果，相对标准三维高斯表示计算，未包含额外训练后压缩。网页演示导出的文件大小另行标注。

### 项目网页与交互场景

[配套演示仓库](https://github.com/xmdcv/LeanGS-demo)包含正式项目网页、13 个浏览器交互场景及本地模型查看功能。本仓库提供训练、渲染与评测实现。

## 方法概览

| 保留贡献更大的高斯点 | 共享视角相关颜色基底 |
| :--- | :--- |
| **注意力加权删点。** 将透明度合成解释为渲染注意力，汇总多个视角的贡献，并从能量保留目标推导场景自适应删点预算。 | **分解式视角相关颜色。** 每个高斯点只保存 5 个标量混合权重，与共享网络共同表达视角相关颜色，将逐点属性从 62 个降至 22 个。 |

<img src="assets/pipeline.png" width="100%" alt="注意力加权删点与分解式视角相关颜色的方法流程图" />

<details>
<summary><b>展开论文中的视觉对比与综合排序图</b></summary>

<img src="assets/teaser-web.webp" width="100%" alt="论文中的视觉质量对比、模型大小与方法排序图" />

图片来自论文定稿。完整对比条件和指标请参见论文。

</details>

---

## 安装

需要带英伟达显卡的 Linux（操作系统）、CUDA（显卡计算开发工具）及兼容的编译器。原环境文件指定 Python（编程语言）3.7.13、PyTorch（深度学习框架）1.12.1、CUDA（显卡计算运行库）11.6。

在仓库根目录执行：

```bash
conda env create --file environment.yml
conda activate fastgs
```

`fastgs`（运行环境名称）对应本项目的安装配置。`submodules/`（底层扩展源码目录）内已包含依赖源码，安装时在本机重新编译。

## 数据与训练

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

## 渲染与评测

```bash
CUDA_VISIBLE_DEVICES=0 python render.py \
  -m ./output/leangs/bicycle --iteration 30000 --skip_train \
  --use_lr_vdcf --lr_vdcf_k 5 --mult 0.5

CUDA_VISIBLE_DEVICES=0 python metrics.py -m ./output/leangs/bicycle
```

`render.py`（渲染入口）应显式传入与训练一致的颜色模型选项。`metrics.py`（图像质量评测入口）读取渲染结果与对应真实图像。搬运模型时需要同时保留点云文件及对应颜色基底网络权重。

完整13个场景可通过 `scripts/train_all.sh`（批量训练启动脚本）与 `scripts/evaluate_all.sh`（批量渲染评测启动脚本）运行；数据目录、输出目录与显卡选择方式见英文首页。各场景的具体超参数见实验运行说明。

## 引用与来源

论文引用格式见英文首页，`CITATION.cff`（机器可读的引用信息文件）也提供论文条目。代码基于 FastGS（快速三维高斯训练基准）和原始三维高斯实现。已有版权头和许可按原文保留，各组件的许可入口见[第三方来源说明](THIRD_PARTY_NOTICES.md)。
