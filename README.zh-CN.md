<div align="center">

# 👁️ RetainEdit

### *视网膜病灶编辑中学习在何处及何频带复用源图信息*
*Learning Where and What Frequency to Reuse in Retinal Lesion Editing*

<p>
  <a href="./README.md"><b>🇬🇧 English</b></a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>🇨🇳 简体中文</b></a>
</p>

<p>
  <a href="./docs/assets/RetainEdit.pdf"><img src="https://img.shields.io/badge/论文-PDF-DC2626?style=flat-square" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/任务-视网膜病灶编辑-2563EB?style=flat-square" alt="Task">
  <img src="https://img.shields.io/badge/推理特性-免掩码%20%7C%20冻结骨干-16A34A?style=flat-square" alt="Inference">
  <img src="https://img.shields.io/badge/小波分频复用-H1%20%7C%20H2%20%7C%20L2-7C3AED?style=flat-square" alt="Wavelet Reuse">
  <img src="https://img.shields.io/badge/支持骨干-Qwen--Image--Edit%20%7C%20FLUX.1--dev-EA580C?style=flat-square" alt="Backbones">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/许可协议-非商业学术研究-4B5563?style=flat-square" alt="License"></a>
</p>

</div>

---

<p align="center">
  <img src="./docs/assets/comparison.png" width="96%" alt="RetainEdit 可视化对比：从左至右为源图、基础编辑器、FreqEdit 和 RetainEdit，下方展示病灶局部放大与 RGB 变化热图">
</p>

<p align="center">
  <sub>
    <b>读图方法：</b>本例要求添加细小红点和出血等病变。横向对比方框内新增病灶，再观察热图中视盘上方的血管走向（橙色越深代表相对源图变化越大；图中 MAE 仅在保护区内计算）。该开发集配对示例（种子 <code>1380995456</code>）来自早期医学适配 Qwen 实验（96 张训练源图）；下方<a href="#-核心实验结果">核心实验结果</a>报告论文中原始 Qwen-Image-Edit 与 FLUX.1-dev 上的 200 图完整主实验。
  </sub>
</p>

> 💡 **一句话总结（TL;DR）**：在眼底病灶添加任务中，新增病灶往往与精细视网膜血管共存于同一局部邻域——整片区域复用过多源图会抑制病灶生成，而仅对齐高频细节又无法阻止全局低频外观漂移。
> **RetainEdit** 在**冻结**图像编辑器内部，借助同状态条件对照与分区弱监督，学习连续的**空间–频带（$H_1 / H_2 / L_2$）源潜变量复用权重**——推理时**无需任何手工掩码**，在 `Qwen-Image-Edit` 上将保护区 **MAE 降低 24.75%**、**LPIPS 降低 27.68%**、**$L_2$ 误差降低 30.49%**，并可在参数完全冻结下直接迁移至 `IDRiD` 眼底数据与 `PIE-Bench` 自然图像编辑任务。

---

## ✨ 核心亮点

- 🔍 **尺度误差分化与保持措辞敏感性发现**：在 `Qwen-Image-Edit` 上进行的 50 组配对实验中，仅将两条语义等价的保持指令相互改写（$K \to K'$），最细高频误差 $H_1$ 降低了 **14.50%**，但低频误差 $L_2$ 反增 **27.93%**、局部 LPIPS 增加 **22.59%**——证实仅压低高频误差并不足以防止整体外观漂移。
- 🌊 **空间–频带联合复用（$H_1 / H_2 / L_2$）**：区别于单一维度控制（`SliderEdit`、`SpotEdit`、`FreqEdit`、`VAE-LFA`），RetainEdit 为两级 Haar 小波的三个频带——细尺度高频（$H_1$）、较粗高频（$H_2$）与低频外观（$L_2$）——分别预测连续空间复用权重，既能稳住血管边缘，又允许重叠区域自然长出病灶。
- ⚡ **冻结骨干 + 免掩码推理**：在相同带噪状态 $\mathbf{z}_i$ 下对照编辑指令 $p$ 与两条保持指令（$p_K, p_{K'}$），即可显式提取编辑响应 $\mathbf{r}_i$、保持漂移 $\mathbf{d}_i$ 与措辞差异 $\mathbf{n}_i$。轻量卷积控制器在 50 步采样中仅刷新 **3 次**权重（第 `16、21、26` 步），并在第 `16–30` 步执行小波分频回注，全程无需微调骨干模型或提供掩码。
- 🎯 **预算对齐的两阶段弱监督训练（`LS` → `GM`）**：第一阶段训练共享空间参考控制器（`LS`）以锚定各频带均值预算；第二阶段冻结 `LS`，在可靠新增区（$A$）与保护区（$P$）的分区平衡监督下训练完整控制器（`GM`）——相较仅高频复用将保护区潜空间 MSE 降低 **79.08%**，相较硬掩码/均匀分配降低 **21.01%–22.22%**。
- 🌍 **跨骨干与冻结零样本迁移能力**：在 **`Qwen-Image-Edit`**（**MAE -24.75%**、**LPIPS -27.68%**、**$L_2$ -30.49%**，200 张测试图人工复核编辑完成率 **~95%**）与 **`FLUX.1-dev`（`FlowEdit`）** 上均显著提升源图保持；控制器完全冻结即可零样本迁移至 **`IDRiD`**（**LPIPS -20.73%**）与 **`PIE-Bench`** 自然图像（**LPIPS -28.47%**、**$L_2$ -36.37%**，覆盖全部 7 类编辑）。

---

## 🧠 方法框架

<p align="center">
  <img src="./docs/assets/framework.png" width="96%" alt="RetainEdit 整体框架：同状态条件对照、两阶段空间–频带复用控制器与两级 Haar 小波分频回注">
</p>

在预设去噪步 $i \in \mathcal{R}$，RetainEdit 在**同一带噪状态** $\mathbf{z}_i$ 下分别计算编辑指令 $p$ 与两条保持指令（$p_K, p_{K'}$）对应的干净潜变量估计 $\hat{\mathbf{z}}_i^q = \mathbf{z}_i - \sigma_i \mathbf{v}_i^q$，构造条件对照特征并执行小波分频回注与速度修正：

$$\begin{aligned}
\mathbf{r}_i &= \hat{\mathbf{z}}_i^{p} - \hat{\mathbf{z}}_i^{p_K}, \qquad
\mathbf{n}_i = \hat{\mathbf{z}}_i^{p_{K'}} - \hat{\mathbf{z}}_i^{p_K}, \qquad
\mathbf{d}_i = \hat{\mathbf{z}}_i^{p_K} - \mathbf{z}_x \qquad\qquad\ \ \text{（同状态条件对照线索）} \\
\widetilde{\mathbf{C}}_{i,b,k}(u) &= \bigl(1 - \alpha_{i,b}(u)\bigr)\,\mathbf{C}_{i,b,k}(u) + \alpha_{i,b}(u)\,\mathbf{C}_{x,b,k}(u), \qquad b \in \{H_1, H_2, L_2\} \quad\ \text{（Haar 分频系数回注）} \\
\widetilde{\mathbf{z}}_i &= \mathcal{W}^{-1}(\widetilde{\mathbf{C}}_i), \qquad
\widetilde{\mathbf{v}}_i = \frac{\mathbf{z}_i - \widetilde{\mathbf{z}}_i}{\sigma_i} \qquad\qquad\qquad\qquad\qquad\qquad\quad\ \text{（逆变换与速度修正）}
\end{aligned}$$

| 方法 | 核心控制对象 |
|:---|:---|
| `SliderEdit` | 通过 LoRA 适配器调节整条编辑指令的全局强度 |
| `SpotEdit` | 选择哪些空间位置的图像 token 复用源图条件特征 |
| `FreqEdit` | 从参考速度场中注入多少高频细节成分 |
| `VAE-LFA` | 解码前对潜变量的全局低频统计量进行对齐 |
| **👁️ `RetainEdit`（Ours）** | **在每个空间位置，分别连续学习细尺度高频（$H_1$）、较粗高频（$H_2$）与低频外观（$L_2$）的源图复用权重** |

### 💻 核心代码（Haar 分频回注与速度修正）

```python
# 1. 在刷新步（第 16、21、26 步，共 50 步）构造同状态条件对照特征
features = raw_features(source_latent, clean_edit, clean_keep, clean_keep_alt, sigma)

# 2. 预测三频带空间复用权重 alpha ∈ {H1, H2, L2}
#    单点上限 alpha_max = 0.75，各频带均值与冻结参考控制器 LS 对齐
_, alpha = controller(features)

# 3. 第 16–30 步执行两级正交 Haar 小波回注并反推修正速度
c_pred, c_src = dwt(clean_edit.float()), dwt(source_latent.float())
for band, subbands in GROUPS.items():          # H1 (3), H2 (3), L2 (1)
    for k in subbands:
        c_pred[k] = c_pred[k] + alpha[band] * (c_src[k] - c_pred[k])

clean_mixed = idwt(c_pred)
v_corrected = (noisy_latent.float() - clean_mixed) / sigma
```

<details>
<summary>📊 <b>点击展开：逐图配对收益分布（152/200 张 H₁/L₂ 联合改善 & 196/199 组 LPIPS 下降）</b></summary>
<br>
<p align="center">
  <img src="./docs/assets/paired-gains.png" width="84%" alt="高低频误差联合改善散点图与 LPIPS 改善量累积分布曲线">
</p>
<p align="center">
  <sub>
    相较基础编辑器 <code>Qwen-Image-Edit</code>，<b>RetainEdit</b> 在 <b>152 / 200</b> 张测试图上同时降低了 H₁ 与 L₂ 误差，并在 <b>196 / 199</b> 组有效配对中降低了 LPIPS。正值代表误差下降，阴影区域表示逐点 95% 置信区间。
  </sub>
</p>
</details>

---

## 🏆 核心实验结果

### 1️⃣ Med-Banana 眼底病灶编辑主实验（`Qwen-Image-Edit` & `FLUX.1-dev`，$N{=}200$）

以下保护区源图保持指标来自论文 **Table 1**（同一骨干下逐图固定源图、编辑指令与初始噪声）。**加粗**表示该列最优，<u>下划线</u>表示次优。

| 骨干模型 | 方法 | MAE ↓ | SSIM ↑ | LPIPS ↓ | H₁ ↓ | H₂ ↓ | L₂ ↓ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| **`Qwen-Image-Edit`** | `Base editor`（基础编辑器） | 0.017687 | 0.869795 | 0.127560 | 0.006321 | 0.013370 | 0.061580 |
| | `FreqEdit` | 0.016109 | <u>0.885881</u> | 0.119794 | <u>0.006133</u> | 0.012429 | 0.055434 |
| | `SpotEdit` | <u>0.014149</u> | 0.824212 | 0.108221 | 0.006664 | 0.013634 | <u>0.048241</u> |
| | `Stable Flow` | 0.080133 | 0.609640 | 0.439237 | 0.012276 | 0.030134 | 0.308088 |
| | `FreeFlux` | 0.064435 | 0.590012 | 0.487289 | 0.014561 | 0.040417 | 0.225813 |
| | `VAE-LFA` | 0.049289 | 0.736202 | 0.273674 | 0.007709 | 0.016193 | 0.187682 |
| | `SliderEdit` | 0.016815 | 0.869537 | **0.086394** | 0.006729 | <u>0.012082</u> | 0.054765 |
| | **`RetainEdit`（Ours）** | **0.013310** | **0.894819** | <u>0.092247</u> | **0.006087** | **0.011923** | **0.042803** |
| **`FLUX.1-dev`** | `FlowEdit` | 0.022870 | 0.932089 | 0.074919 | 0.005500 | 0.008439 | 0.086720 |
| | `FreqEdit` | 0.023794 | 0.926496 | 0.092206 | 0.005521 | 0.008965 | 0.090424 |
| | `SpotEdit` | <u>0.019129</u> | 0.933959 | <u>0.072773</u> | 0.005504 | 0.008430 | **0.070674** |
| | `Stable Flow` | 0.069747 | 0.835697 | 0.333008 | 0.006459 | 0.015740 | 0.275268 |
| | `FreeFlux` | 0.045899 | 0.874513 | 0.237178 | 0.005984 | 0.013341 | 0.179453 |
| | `VAE-LFA` | 0.020420 | <u>0.935477</u> | **0.069494** | <u>0.005273</u> | **0.008208** | 0.076658 |
| | `SliderEdit` | 0.021955 | 0.931116 | 0.076492 | 0.005622 | <u>0.008211</u> | 0.083001 |
| | **`RetainEdit`（Ours）** | **0.018787** | **0.938075** | 0.097282 | **0.005148** | 0.008215 | <u>0.070770</u> |

<sub>在 `Qwen-Image-Edit` 上，RetainEdit 在六项指标中取得五项第一（`LPIPS` 共 199 组有效配对）；尽管与 `FreqEdit` 的 `H₁` 误差相近，RetainEdit 将 `L₂` 与 `LPIPS` 分别再降 **22.79%** 与 **23.00%**。对全部 200 张 Qwen 生成结果的人工复核显示，**190 / 200（~95%）** 满足指令要求的病灶添加。</sub>

### 2️⃣ 冻结跨数据集迁移（`IDRiD` & `PIE-Bench`）

在生成模型与眼底训练控制器**全部冻结（零重训）**的条件下，源图保持收益可直接迁移至外部眼底数据集与通用自然图像编辑（覆盖增删替换、颜色/姿态/材质修改等全部 7 类任务）：

| 迁移评测基准 | 方法 | MAE ↓ | SSIM ↑ | LPIPS ↓ | L₂ ↓ | 逐图一致性 |
|:---|:---|---:|---:|---:|---:|:---|
| **`IDRiD` 眼底图像**（$N{=}27$） | `Qwen-Image-Edit` | 0.0177 | — | 0.1075 | 0.0595 | 基线 |
| | **`RetainEdit`（冻结迁移）** | **0.0142** | **↑** | **0.0852 (-20.73%)** | **0.0447** | 六项保持指标全部优于基线 |
| **`PIE-Bench` 自然图像**（$N{=}50$） | `Qwen-Image-Edit` | 0.1414 | 0.5290 | 0.4579 | 0.5417 | 基线 |
| | **`RetainEdit`（冻结迁移）** | **0.0923** | **0.6123** | **0.3275 (-28.47%)** | **0.3447 (-36.37%)** | **50/50** 张图全面改善 MAE/SSIM/LPIPS/L₂ |

<details>
<summary>🧪 <b>点击展开：消融实验（Table 2）与空间分配对照（Table 3）</b></summary>
<br>

**`Qwen-Image-Edit` 关键模块消融（Table 2）**

| 消融变体 | MAE ↓ | SSIM ↑ | LPIPS ↓ |
|:---|---:|---:|---:|
| `Base editor`（无复用控制） | 0.017957 | 0.872603 | 0.146577 |
| `w/o LF reuse`（关闭 $L_2$ 低频复用） | 0.017174 | 0.889121 | 0.248271 |
| `Spatial mixing`（单空间权重直接混合，无小波分频） | 0.015646 | 0.888429 | 0.198483 |
| `w/o wording difference`（屏蔽措辞差异特征 $\mathbf{n}_i$） | 0.015425 | 0.890440 | 0.209072 |
| **`RetainEdit`（Full）** | **0.013322** | **0.893927** | **0.112301** |

**缓存状态上的连续空间分配 vs. 硬掩码 / 均匀分配（Table 3，32 图 × 3 种子，均值 ± 标准差）**

| 分配策略 | 新增区目标一致性 $C_A$ ↑ | 保护区潜空间 MSE $P_{\text{MSE}}$ ↓ |
|:---|---:|---:|
| **`RetainEdit`（连续分配）** | **0.344733 ± 0.001677** | **0.003202 ± 0.000048** |
| `Hard（RMS 匹配）` | 0.336330 ± 0.003245 | 0.004054 ± 0.000043 |
| `Uniform（RMS 匹配）` | 0.252412 ± 0.001275 | 0.004117 ± 0.000084 |
| `Hard（均值匹配）` | 0.329922 ± 0.003467 | 0.003430 ± 0.000039 |
| `Uniform（均值匹配）` | 0.274889 ± 0.001289 | 0.005455 ± 0.000070 |

</details>

---

## 🚀 快速开始

> ✅ **发布说明**：本仓库提供基于原始 **`Qwen-Image-Edit`** 的完整实现，涵盖轨迹缓存、两阶段（`LS` → `GM`）控制器训练、配对推理与保护区自动评分。眼底图像与数据清单需自行准备。

### 1. 环境安装

需使用 **Linux**、**Python 3.12** 与支持 **BF16** 的 **CUDA 显卡**。

```bash
git clone https://github.com/mrsongup/RetainEdit.git
cd RetainEdit
python -m venv .venv
source .venv/bin/activate
```

在此环境中安装与本机 CUDA 匹配的 `torch==2.11.0` 和 `torchvision==0.26.0`，随后以可编辑模式安装 RetainEdit：

```bash
python -m pip install -e .
retainedit --help
```

> 📌 **锁定版本预训练权重**：首次运行时将自动下载锁定提交版本的 [`Qwen/Qwen-Image-Edit`](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) 与[眼底病灶分割器](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/tree/a2cfcb594e483d8baa17f24e1152009641cb9847)。

### 2. 准备数据清单

分别创建 `train.json` 与 `test.json` JSON 数组：每条样本需含唯一 `id`，图像路径相对于清单文件解析。训练与评分阶段需要配对参考图 `reference`；推理阶段仅读取 `id`、`source`、`prompt` 和 `seed`。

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

> 📌 **保持轨迹与弱标签筛选**：每张源图生成一条编辑轨迹；将 `"identity"` 设为 `true` 可在同一随机种子下额外生成一条保持轨迹（论文采用 **2,000** 张训练源图 + **500** 条额外保持轨迹）。设训练源图数为 $N$，至少需要 `max(8, N // 4)` 张样本通过编辑弱标签筛选。

### 3. 运行四阶段完整流程

```bash
retainedit cache --manifest train.json --work runs/qwen
retainedit train --work runs/qwen
retainedit infer --manifest test.json --work runs/qwen
retainedit score --manifest test.json --work runs/qwen
```

> 💡 命令开头的 `retainedit` 也可替换为 `python -m retainedit` 或 `python pipeline.py`。每套实验配置请使用独立 `--work` 目录，`infer` 与 `score` 需共用同一份 `test.json`。

---

## 🔬 流程阶段与输出说明

| 阶段 | 运行命令 | 说明 |
|:---|:---|:---|
| 📦 **1. 提取缓存** | `retainedit cache --manifest train.json --work runs/qwen` | 在第 `16、21、26` 步缓存冻结 `Qwen-Image-Edit` 的同状态预测，并构建弱标签 `A`/`P`/`U` 与复合监督目标 $\mathbf{y}^*$。 |
| 🏋️ **2. 两阶段训练** | `retainedit train --work runs/qwen` | 先训练共享空间控制器（`LS`），再冻结 `LS` 训练完整控制器（`GM`）（AdamW，每阶段 20 轮，批大小 8，峰值学习率 `3e-4`）。 |
| 🎨 **3. 配对推理** | `retainedit infer --manifest test.json --work runs/qwen` | 使用相同指令与随机种子，成对生成基础编辑器与 `RetainEdit` 的编辑结果。 |
| 📊 **4. 保护区评分** | `retainedit score --manifest test.json --work runs/qwen` | 结合基础编辑器输出与参考图划定共同保护区，计算 MAE、SSIM、LPIPS、H₁、H₂ 与 L₂。 |
| ✅ **CPU 回归测试** | `python -m unittest discover -s tests` | 运行轻量级 CPU 单元测试，校验小波变换、控制器、损失函数与流水线完整性。 |

| 相对于 `runs/qwen/` 的输出路径 | 内容说明 |
|:---|:---|
| `train/checkpoints/{LS,GM}/model.pt` | 第一阶段（`LS`）与第二阶段（`GM`）控制器权重 |
| `test/outputs/{base,retainedit}/<id>/output.png` | 基础编辑器与 RetainEdit 配对生成图像 |
| `test/per_image.json` · `test/summary.json` | 逐图保持指标、数据集均值及有效样本数 |

---

## 📁 仓库目录结构

```text
RetainEdit/
├── README.md                           # 🇬🇧 英文主页说明
├── README.zh-CN.md                     # 🇨🇳 简体中文主页说明
├── LICENSE                             # 📄 非商业学术研究许可协议
├── pyproject.toml                      # 📦 包配置与 retainedit 命令行入口
├── requirements.txt                    # 📋 锁定版本的 Python 依赖清单
├── pipeline.py                         # ⚡ 独立命令行入口（retainedit 别名）
├── retainedit/
│   ├── cli.py                          # 🖥️ 子命令解析（cache / train / infer / score）
│   ├── config.py                       # ⚙️ 锁定 HF 版本、保持指令与采样步配置
│   ├── pipeline.py                     # 🔄 四阶段端到端流水线编排
│   ├── artifacts.py                    # 💾 清单绑定、目录锁与权重摘要校验
│   ├── metrics.py                      # 📊 保护区 MAE、SSIM、LPIPS 与 Haar 频带误差
│   ├── model/
│   │   ├── controller.py               # 🧠 共享空间（LS）与均值对齐完整（GM）控制器
│   │   ├── features.py                 # 🔍 74 通道条件对照与小波幅值特征构造
│   │   └── wavelets.py                 # 🌊 两级正交 Haar 小波分解 / 重构与分频混合
│   ├── qwen/
│   │   ├── engine.py                   # 🖼️ Qwen-Image-Edit 封装与潜变量编码
│   │   ├── latents.py                  # 🧩 潜变量打包与解包工具
│   │   └── sampling.py                 # 🎯 采样器 Hook：同状态对照与速度修正
│   └── training/
│       ├── labels.py                   # 🏷️ A/P/U 弱监督区域标注与复合目标构造
│       ├── losses.py                   # 📉 分区平衡空间 BCE + 保护/新增区频带 MSE
│       └── trainer.py                  # 🏋️ LS → GM 两阶段 AdamW 训练循环
├── tests/
│   └── test_pipeline.py                # ✅ CPU 回归测试
└── docs/
    └── assets/                         # 🖼️ 论文 PDF、可视化对比图、框架图与逐图收益图
```

---

## 📝 引用（Citation）

如果本工作或代码对您的研究有所帮助，欢迎引用：

```bibtex
@misc{retainedit2026learning,
  title        = {RetainEdit: Learning Where and What Frequency to Reuse in Retinal Lesion Editing},
  year         = {2026},
  howpublished = {\url{https://github.com/mrsongup/RetainEdit}}
}
```

---

## 🙏 致谢与许可协议

- 本项目基于开源图像编辑模型、医学数据集与分割工具构建：[Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit)、[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)、[Fundus Lesion Segmenter](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d)、Med-Banana、IDRiD 与 PIE-Bench。
- 本仓库采用 [RetainEdit 非商业学术研究许可协议](./LICENSE)，允许为非商业学术研究目的运行原版未修改代码；修改、再分发及商业使用须事先取得书面许可；第三方模型与数据集遵循其各自原始许可条款。
