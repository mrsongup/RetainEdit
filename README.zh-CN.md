# RetainEdit

[English](README.md) · **简体中文**

*视网膜病灶编辑中，学习在哪些位置、哪些频带复用源图信息*

给出一张眼底照片和一句编辑指令，例如“在黄斑附近添加一小簇硬性渗出”，RetainEdit 在合成指定病灶的同时，尽量保留原图中的血管走向、视网膜纹理和光照。推理时，用户无需手绘掩码。

**新病灶可能紧邻一条需要保留的细血管。** 整片区域过多沿用原图，病灶可能加不进去。把整片区域重新生成，血管边缘又可能偏移。RetainEdit 让同一位置的不同频带分别决定复用多少源图信息，从而在保留血管边缘的同时，允许周围的外观发生变化。

在 Med-Banana 的 200 张测试图上，相比原始 Qwen-Image-Edit，RetainEdit 将保护区 MAE 降低了 **24.75%**，LPIPS 降低了 **27.68%**。[完整对比](#qwen-主实验) · [运行代码](#运行代码) · [研究许可](LICENSE)

![从左至右为源图、基础编辑器、FreqEdit 和 RetainEdit。下方展示同一区域的病灶细节与 RGB 变化热图。](docs/assets/comparison.png)

**读图方法。** 本例要求添加细小红点和出血等病变。先横向比较方框内的病灶，再观察热图中视盘上方的血管走向。橙色越深，代表输出相对原图的变化越大，其中也包括指令要求新增的病灶。图中列出的 MAE 仅在保护区内计算。

三种方法使用相同源图、指令和随机种子（1380995456）。这张开发集示例来自早期实验，使用经过医学适配的 Qwen 和在 96 张源图上训练的 RetainEdit 控制器。下表采用论文中原始 Qwen 的主实验结果。

## 为什么同时考虑位置与频带？

在 50 组配对实验中，我们用两种表达要求 Qwen 原样保留图像。仅改变措辞，最细尺度的高频误差就降低了 **14.50%**，低频误差却增加了 **27.93%**。细节更接近源图时，图像的整体外观仍可能发生漂移。

| 方法 | 控制的对象 |
|:---|:---|
| SliderEdit | 编辑指令的作用强度 |
| SpotEdit | 哪些空间位置的图像 token 复用源图特征 |
| FreqEdit | 从参考信息中注入多少高频成分 |
| **RetainEdit** | 每个位置分别复用多少细尺度高频（H₁）、较粗尺度高频（H₂）和低频外观（L₂）信息 |

## Qwen 主实验

以下数据来自论文表 1。Med-Banana 测试集含 200 张图，逐图固定源图、编辑指令和初始噪声。各指标在保护区内计算，LPIPS 有 199 组有效配对。H₁、H₂ 和 L₂ 衡量最终 RGB 图像经两级 Haar 分解后的系数误差。每列最优值加粗。

| 方法 | MAE ↓ | SSIM ↑ | LPIPS ↓ | H₁ ↓ | H₂ ↓ | L₂ ↓ |
|:---|---:|---:|---:|---:|---:|---:|
| 基础编辑器 | 0.017687 | 0.869795 | 0.127560 | 0.006321 | 0.013370 | 0.061580 |
| FreqEdit | 0.016109 | 0.885881 | 0.119794 | 0.006133 | 0.012429 | 0.055434 |
| SpotEdit | 0.014149 | 0.824212 | 0.108221 | 0.006664 | 0.013634 | 0.048241 |
| Stable Flow | 0.080133 | 0.609640 | 0.439237 | 0.012276 | 0.030134 | 0.308088 |
| FreeFlux | 0.064435 | 0.590012 | 0.487289 | 0.014561 | 0.040417 | 0.225813 |
| VAE-LFA | 0.049289 | 0.736202 | 0.273674 | 0.007709 | 0.016193 | 0.187682 |
| SliderEdit | 0.016815 | 0.869537 | **0.086394** | 0.006729 | 0.012082 | 0.054765 |
| **RetainEdit** | **0.013310** | **0.894819** | 0.092247 | **0.006087** | **0.011923** | **0.042803** |

RetainEdit 在六项指标中有五项最优，SliderEdit 的 LPIPS 最低。FreqEdit 与 RetainEdit 的 H₁ 误差接近，但 RetainEdit 的 L₂ 误差相对 FreqEdit 降低了 **22.79%**。这些指标衡量源图保持情况，病灶是否按指令添加需要另行评估。

<details>
<summary>展开查看逐图配对结果</summary>

![高低频误差的联合改善，以及 LPIPS 改善量的累积分布](docs/assets/paired-gains.png)

与基础编辑器相比，RetainEdit 在 **152/200** 张图上同时降低了 H₁ 和 L₂ 误差，在 **196/199** 组有效配对中降低了 LPIPS。正值代表误差下降，阴影表示逐点 95% 区间。

</details>

## 方法流程

![RetainEdit 整体流程，包含同状态预测、复用权重控制器及两级 Haar 分频混合](docs/assets/framework.png)

1. **同状态对照。** 在同一带噪状态下，冻结的编辑器分别处理编辑指令和两条保持指令。比较三次预测与源潜变量，提取编辑响应、保持偏移和措辞差异。
2. **预测复用权重。** 控制器为三个频带分别输出空间权重图，在 50 步采样中的第 16、21 和 26 步刷新。
3. **分频回注。** 第 16 至 30 步，每一步都使用最近一次的权重，在 Haar 域混合源图系数和当前预测系数。随后，Qwen 原生采样器依据修正后的速度更新状态。

## 运行代码

本仓库提供原始 Qwen-Image-Edit 上的实现，可训练两阶段控制器，并生成基础编辑器与 RetainEdit 的配对结果。图像及数据清单需自行准备。

### 1. 安装

使用 Linux、Python 3.12 和支持 BF16 的 CUDA 显卡。先创建并激活虚拟环境。

```bash
git clone https://github.com/mrsongup/RetainEdit.git
cd RetainEdit
python -m venv .venv
source .venv/bin/activate
```

在此环境中安装与本机 CUDA 匹配的 PyTorch 2.11.0 和 torchvision 0.26.0，随后安装 RetainEdit。

```bash
python -m pip install -e .
retainedit --help
```

首次运行时，程序会下载指定版本的 [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) 和[病灶分割器](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/tree/a2cfcb594e483d8baa17f24e1152009641cb9847)。

### 2. 准备数据

分别创建 `train.json` 和 `test.json` 两个数组。每条记录使用唯一 ID，图像路径相对于清单文件解析。训练和评分需要配对编辑参考图。推理只读取 ID、源图、指令和随机种子。

```json
[
  {
    "id": "example_001",
    "source": "images/source.png",
    "reference": "images/reference.png",
    "prompt": "Add a small cluster of hard exudates near the macula.",
    "seed": 123,
    "identity": true
  }
]
```

每张源图生成一条编辑轨迹。将 `identity` 设为 `true`，可在同一随机种子下额外生成一条保持轨迹。论文使用 2,000 张训练源图和 500 条额外保持轨迹。设训练源图数为 N，至少需要 `max(8, N // 4)` 张图通过编辑弱标签筛选。

### 3. 提取缓存、训练、推理与评分

```bash
retainedit cache --manifest train.json --work runs/qwen
retainedit train --work runs/qwen
retainedit infer --manifest test.json --work runs/qwen
retainedit score --manifest test.json --work runs/qwen
```

也可以把命令开头的 `retainedit` 换成 `python -m retainedit` 或 `python pipeline.py`。每套实验配置使用独立工作目录，推理和评分共用同一份测试清单。

第一阶段训练共享空间控制器（LS）。第二阶段冻结 LS，训练完整控制器（GM）。两个阶段各训练 20 轮，均使用 AdamW，批大小为 8，峰值学习率为 3e-4。新增区的训练目标来自配对编辑参考图，保护区的目标来自源图，不确定边界处混合两者。

评分时，基础编辑器输出用于确定新增候选区，配对参考图也参与不确定区的划定。两种方法共用由此得到的保护区。

| 相对于 `runs/qwen/` 的路径 | 内容 |
|:---|:---|
| `train/checkpoints/{LS,GM}/model.pt` | 两阶段控制器权重 |
| `test/outputs/{base,retainedit}/<id>/output.png` | 配对输出图 |
| `test/per_image.json` · `test/summary.json` | 逐图指标、均值和有效样本数 |

## 代码导航

[实验流程](retainedit/pipeline.py) · [Qwen 采样](retainedit/qwen/sampling.py) · [控制器](retainedit/model/controller.py) · [小波变换](retainedit/model/wavelets.py) · [训练](retainedit/training) · [指标](retainedit/metrics.py)

使用 `python -m unittest discover -s tests` 运行 CPU 回归测试。

## 许可

[RetainEdit 非商业学术研究许可](LICENSE)允许为非商业学术研究运行原版代码。修改、再分发及商业使用须事先取得书面许可。第三方模型和数据集遵循各自的许可条款。
