<div align="center">

# 👁️ RetainEdit

### *Learning Where and What Frequency to Reuse in Retinal Lesion Editing*

<p>
  <a href="./README.md"><b>🇬🇧 English</b></a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>🇨🇳 简体中文</b></a>
</p>

<p>
  <a href="./docs/assets/RetainEdit.pdf"><img src="https://img.shields.io/badge/Paper-PDF-DC2626?style=flat-square" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/Task-Retinal%20Lesion%20Editing-2563EB?style=flat-square" alt="Task">
  <img src="https://img.shields.io/badge/Inference-Mask--Free%20%7C%20Frozen%20Editor-16A34A?style=flat-square" alt="Inference">
  <img src="https://img.shields.io/badge/Wavelet%20Reuse-H1%20%7C%20H2%20%7C%20L2-7C3AED?style=flat-square" alt="Wavelet Reuse">
  <img src="https://img.shields.io/badge/Backbones-Qwen--Image--Edit%20%7C%20FLUX.1--dev-EA580C?style=flat-square" alt="Backbones">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Noncommercial%20Academic-4B5563?style=flat-square" alt="License"></a>
</p>

</div>

---

<p align="center">
  <img src="./docs/assets/comparison.png" width="96%" alt="RetainEdit Visual Comparison: Source, Base editor, FreqEdit, and RetainEdit with lesion crops and RGB change heatmaps">
</p>

<p align="center">
  <sub>
    <b>How to read the figure:</b> The instruction requests small red spots and hemorrhages. Compare the boxed lesion crops across columns, then trace the vessels above the optic disc in the RGB change heatmaps (darker orange = larger change from source; reported MAE is over the protected region). This matched dev-set example (seed <code>1380995456</code>) comes from an early medically adapted Qwen run (96 training sources); <a href="#-main-experimental-results">Main Experimental Results</a> below report the paper's full 200-image benchmark on the original Qwen-Image-Edit and FLUX.1-dev.
  </sub>
</p>

> 💡 **TL;DR**: In fundus lesion addition, newly generated pathology and fine retinal vessels often share the exact same local patch — reusing too much source content suppresses lesions, while high-frequency-only reuse fails to stop global low-frequency appearance drift.
> **RetainEdit** learns continuous **spatial–frequency ($H_1 / H_2 / L_2$) source latent reuse** inside a **frozen** image editor via same-state conditional contrasts and region-specific weak supervision — requiring **no masks at inference**, reducing protected-region **MAE by 24.75%**, **LPIPS by 27.68%**, and **$L_2$ error by 30.49%** on `Qwen-Image-Edit`, while transferring **frozen** to `IDRiD` fundus editing and `PIE-Bench` natural images.

---

## ✨ Highlights

- 🔍 **Scale-Dependent Error & Wording-Sensitivity Discovery**: Across 50 paired preservation trials on `Qwen-Image-Edit` with semantically equivalent keep prompts ($K$ vs. $K'$), rephrasing alone lowers finest-band $H_1$ error by **14.50%** while *increasing* low-frequency $L_2$ error by **27.93%** and patch LPIPS by **22.59%** — revealing that high-frequency alignment alone cannot guarantee global appearance preservation.
- 🌊 **Joint Spatial–Frequency Reuse ($H_1 / H_2 / L_2$)**: Unlike single-axis controllers (`SliderEdit`, `SpotEdit`, `FreqEdit`, `VAE-LFA`), RetainEdit predicts continuous per-location weights across two-level Haar bands — fine detail ($H_1$), coarser detail ($H_2$), and low-frequency appearance ($L_2$) — anchoring vessel edges while allowing overlapping pathology to emerge cleanly.
- ⚡ **Mask-Free Inference Inside a Frozen Editor**: At a fixed noisy state $\mathbf{z}_i$, contrasting the edit request $p$ with two preservation prompts ($p_K, p_{K'}$) exposes edit response $\mathbf{r}_i$, preservation drift $\mathbf{d}_i$, and wording sensitivity $\mathbf{n}_i$. A lightweight convolutional controller refreshes weight maps only **3 times** (steps `16, 21, 26` of `50`) and reinjects source coefficients across steps `16–30` — zero masks, zero backbone fine-tuning.
- 🎯 **Budget-Matched Two-Stage Training (`LS` → `GM`)**: Stage 1 trains a shared-spatial reference controller (`LS`) to fix per-band mean budgets; Stage 2 freezes `LS` and trains the full controller (`GM`) under region-balanced supervision over reliable addition ($A$) and protected ($P$) regions — cutting protected-region latent MSE by **79.08%** over high-frequency-only reuse and **21.01%–22.22%** over hard/uniform allocation.
- 🌍 **Cross-Backbone & Frozen Zero-Shot Transfer**: Improves preservation on both **`Qwen-Image-Edit`** (**-24.75% MAE**, **-27.68% LPIPS**, **-30.49% $L_2$**, **~95%** manual edit completion on 200 test cases) and **`FLUX.1-dev` (`FlowEdit`)**, and transfers **frozen** (zero retraining) to **`IDRiD`** (**-20.73% LPIPS**) and **`PIE-Bench`** natural images (**-28.47% LPIPS**, **-36.37% $L_2$** across all 7 edit categories).

---

## 🧠 Method Overview

<p align="center">
  <img src="./docs/assets/framework.png" width="96%" alt="RetainEdit Framework: Same-state conditional contrasts, two-stage spatial-frequency controller, and Haar wavelet reinjection">
</p>

At preset denoising steps $i \in \mathcal{R}$, RetainEdit contrasts clean latent estimates $\hat{\mathbf{z}}_i^q = \mathbf{z}_i - \sigma_i \mathbf{v}_i^q$ under the edit prompt $p$ and two equivalent preservation prompts ($p_K, p_{K'}$) at the **same noisy state** $\mathbf{z}_i$:

$$\begin{aligned}
\mathbf{r}_i &= \hat{\mathbf{z}}_i^{p} - \hat{\mathbf{z}}_i^{p_K}, \qquad
\mathbf{n}_i = \hat{\mathbf{z}}_i^{p_{K'}} - \hat{\mathbf{z}}_i^{p_K}, \qquad
\mathbf{d}_i = \hat{\mathbf{z}}_i^{p_K} - \mathbf{z}_x \qquad\qquad\ \ \text{(Same-state conditional cues)} \\
\widetilde{\mathbf{C}}_{i,b,k}(u) &= \bigl(1 - \alpha_{i,b}(u)\bigr)\,\mathbf{C}_{i,b,k}(u) + \alpha_{i,b}(u)\,\mathbf{C}_{x,b,k}(u), \qquad b \in \{H_1, H_2, L_2\} \quad\ \text{(Haar band reinjection)} \\
\widetilde{\mathbf{z}}_i &= \mathcal{W}^{-1}(\widetilde{\mathbf{C}}_i), \qquad
\widetilde{\mathbf{v}}_i = \frac{\mathbf{z}_i - \widetilde{\mathbf{z}}_i}{\sigma_i} \qquad\qquad\qquad\qquad\qquad\qquad\quad\ \text{(Corrected velocity update)}
\end{aligned}$$

| Approach | What It Controls |
|:---|:---|
| `SliderEdit` | Global strength of the editing instruction via a LoRA adapter |
| `SpotEdit` | Which spatial image tokens reuse conditional source features |
| `FreqEdit` | How much high-frequency velocity information to inject from a reference |
| `VAE-LFA` | Global low-frequency latent statistics alignment before decoding |
| **👁️ `RetainEdit` (Ours)** | **Continuous per-location reuse weights separately across fine detail ($H_1$), coarser detail ($H_2$), and low-frequency appearance ($L_2$)** |

### 💻 Core Implementation (Haar Reinjection & Velocity Correction)

```python
# 1. Same-state conditional contrasts at refresh steps (16, 21, 26 of 50)
features = raw_features(source_latent, clean_edit, clean_keep, clean_keep_alt, sigma)

# 2. Predict spatial-frequency reuse maps alpha in {H1, H2, L2}
#    Capped at alpha_max = 0.75 with per-band means matched to frozen LS
_, alpha = controller(features)

# 3. Two-level orthonormal Haar reinjection & velocity correction (steps 16-30)
c_pred, c_src = dwt(clean_edit.float()), dwt(source_latent.float())
for band, subbands in GROUPS.items():          # H1 (3), H2 (3), L2 (1)
    for k in subbands:
        c_pred[k] = c_pred[k] + alpha[band] * (c_src[k] - c_pred[k])

clean_mixed = idwt(c_pred)
v_corrected = (noisy_latent.float() - clean_mixed) / sigma
```

<details>
<summary>📊 <b>Click to view Per-Image Paired Gains (152/200 Joint H₁/L₂ & 196/199 LPIPS Wins)</b></summary>
<br>
<p align="center">
  <img src="./docs/assets/paired-gains.png" width="84%" alt="Joint reductions in fine- and low-frequency errors and cumulative distribution of LPIPS gains">
</p>
<p align="center">
  <sub>
    Relative to the base <code>Qwen-Image-Edit</code> editor, <b>RetainEdit</b> reduces both H₁ and L₂ errors on <b>152 / 200</b> images and reduces LPIPS on <b>196 / 199</b> valid pairs. Positive gain indicates lower error; shaded bands denote pointwise 95% intervals.
  </sub>
</p>
</details>

---

## 🏆 Main Experimental Results

### 1️⃣ Med-Banana Fundus Lesion Editing (`Qwen-Image-Edit` & `FLUX.1-dev`, $N{=}200$)

Protected-region source preservation from **Table 1** of the paper (identical source image, editing request, and initial noise across all methods within each backbone). **Bold** = best; <u>underline</u> = second-best.

| Backbone | Method | MAE ↓ | SSIM ↑ | LPIPS ↓ | H₁ ↓ | H₂ ↓ | L₂ ↓ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| **`Qwen-Image-Edit`** | `Base editor` | 0.017687 | 0.869795 | 0.127560 | 0.006321 | 0.013370 | 0.061580 |
| | `FreqEdit` | 0.016109 | <u>0.885881</u> | 0.119794 | <u>0.006133</u> | 0.012429 | 0.055434 |
| | `SpotEdit` | <u>0.014149</u> | 0.824212 | 0.108221 | 0.006664 | 0.013634 | <u>0.048241</u> |
| | `Stable Flow` | 0.080133 | 0.609640 | 0.439237 | 0.012276 | 0.030134 | 0.308088 |
| | `FreeFlux` | 0.064435 | 0.590012 | 0.487289 | 0.014561 | 0.040417 | 0.225813 |
| | `VAE-LFA` | 0.049289 | 0.736202 | 0.273674 | 0.007709 | 0.016193 | 0.187682 |
| | `SliderEdit` | 0.016815 | 0.869537 | **0.086394** | 0.006729 | <u>0.012082</u> | 0.054765 |
| | **`RetainEdit` (Ours)** | **0.013310** | **0.894819** | <u>0.092247</u> | **0.006087** | **0.011923** | **0.042803** |
| **`FLUX.1-dev`** | `FlowEdit` | 0.022870 | 0.932089 | 0.074919 | 0.005500 | 0.008439 | 0.086720 |
| | `FreqEdit` | 0.023794 | 0.926496 | 0.092206 | 0.005521 | 0.008965 | 0.090424 |
| | `SpotEdit` | <u>0.019129</u> | 0.933959 | <u>0.072773</u> | 0.005504 | 0.008430 | **0.070674** |
| | `Stable Flow` | 0.069747 | 0.835697 | 0.333008 | 0.006459 | 0.015740 | 0.275268 |
| | `FreeFlux` | 0.045899 | 0.874513 | 0.237178 | 0.005984 | 0.013341 | 0.179453 |
| | `VAE-LFA` | 0.020420 | <u>0.935477</u> | **0.069494** | <u>0.005273</u> | **0.008208** | 0.076658 |
| | `SliderEdit` | 0.021955 | 0.931116 | 0.076492 | 0.005622 | <u>0.008211</u> | 0.083001 |
| | **`RetainEdit` (Ours)** | **0.018787** | **0.938075** | 0.097282 | **0.005148** | 0.008215 | <u>0.070770</u> |

<sub>On `Qwen-Image-Edit`, RetainEdit leads 5 of 6 metrics (`LPIPS` has 199 valid pairs), cutting `L₂` by **22.79%** and `LPIPS` by **23.00%** relative to `FreqEdit` despite similar `H₁`. Manual review of all 200 Qwen outputs confirms **190 / 200 (~95%)** satisfy the intended lesion-addition requirements.</sub>

### 2️⃣ Frozen Cross-Dataset Transfer (`IDRiD` & `PIE-Bench`)

With both `Qwen-Image-Edit` and the fundus-trained `RetainEdit` controller **completely frozen** (zero fine-tuning on target domains), preservation gains transfer across retinal data sources and general natural-image editing (addition, removal, replacement, and attribute modification):

| Transfer Benchmark | Method | MAE ↓ | SSIM ↑ | LPIPS ↓ | L₂ ↓ | Per-Image Consistency |
|:---|:---|---:|---:|---:|---:|:---|
| **`IDRiD` Fundus** ($N{=}27$) | `Qwen-Image-Edit` | 0.0177 | — | 0.1075 | 0.0595 | Baseline |
| | **`RetainEdit` (Frozen)** | **0.0142** | **↑** | **0.0852 (-20.73%)** | **0.0447** | Improves all 6 preservation metrics |
| **`PIE-Bench` Natural** ($N{=}50$) | `Qwen-Image-Edit` | 0.1414 | 0.5290 | 0.4579 | 0.5417 | Baseline |
| | **`RetainEdit` (Frozen)** | **0.0923** | **0.6123** | **0.3275 (-28.47%)** | **0.3447 (-36.37%)** | Improves MAE/SSIM/LPIPS/L₂ on **50/50** images |

<details>
<summary>🧪 <b>Click to view Ablation Study (Table 2) & Spatial Allocation Controls (Table 3)</b></summary>
<br>

**Ablation Study on `Qwen-Image-Edit` (Table 2)**

| Variant | MAE ↓ | SSIM ↑ | LPIPS ↓ |
|:---|---:|---:|---:|
| `Base editor` | 0.017957 | 0.872603 | 0.146577 |
| `w/o LF reuse` (HF-only reinjection) | 0.017174 | 0.889121 | 0.248271 |
| `Spatial mixing` (single latent map, no wavelets) | 0.015646 | 0.888429 | 0.198483 |
| `w/o wording difference` (mask $\mathbf{n}_i$ cues) | 0.015425 | 0.890440 | 0.209072 |
| **`RetainEdit` (Full)** | **0.013322** | **0.893927** | **0.112301** |

**Continuous vs. Hard / Uniform Spatial Allocation on Cached States (Table 3, 32 images, 3 seeds; mean ± SD)**

| Control Strategy | Added-Region Agreement $C_A$ ↑ | Protected-Region Latent MSE $P_{\text{MSE}}$ ↓ |
|:---|---:|---:|
| **`RetainEdit` (Continuous)** | **0.344733 ± 0.001677** | **0.003202 ± 0.000048** |
| `Hard (RMS-matched)` | 0.336330 ± 0.003245 | 0.004054 ± 0.000043 |
| `Uniform (RMS-matched)` | 0.252412 ± 0.001275 | 0.004117 ± 0.000084 |
| `Hard (mean-matched)` | 0.329922 ± 0.003467 | 0.003430 ± 0.000039 |
| `Uniform (mean-matched)` | 0.274889 ± 0.001289 | 0.005455 ± 0.000070 |

</details>

---

## 🚀 Quick Start

> ✅ **Release Scope**: This repository provides the complete implementation on the original **`Qwen-Image-Edit`** backbone — including caching, two-stage (`LS` → `GM`) controller training, paired inference, and protected-region evaluation. Supply your own fundus images and manifests.

### 1. Environment Installation

Requires **Linux**, **Python 3.12**, and a **CUDA GPU with BF16 support**.

```bash
git clone https://github.com/mrsongup/RetainEdit.git
cd RetainEdit
python -m venv .venv
source .venv/bin/activate
```

Install the CUDA builds of `torch==2.11.0` and `torchvision==0.26.0` matching your system, then install RetainEdit in editable mode:

```bash
python -m pip install -e .
retainedit --help
```

> 📌 **Pinned Pretrained Checkpoints**: The first run automatically downloads pinned HuggingFace revisions of [`Qwen/Qwen-Image-Edit`](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) and the [`ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d`](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/tree/a2cfcb594e483d8baa17f24e1152009641cb9847) lesion segmenter.

### 2. Data Manifest Preparation

Create separate `train.json` and `test.json` arrays with unique `id` entries and paths resolved relative to each manifest file. Training and scoring require a paired `reference`; inference reads `id`, `source`, `prompt`, and `seed`.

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

> 📌 **Preservation Trajectories & Filtering**: Each source produces one edit trajectory; setting `"identity": true` adds a keep-image preservation trajectory under the same seed (the paper uses **2,000** training sources + **500** extra preservation trajectories). For a training set of size $N$, at least `max(8, N // 4)` edit sources must pass weak-label filtering.

### 3. Run the 4-Stage Pipeline

```bash
retainedit cache --manifest train.json --work runs/qwen
retainedit train --work runs/qwen
retainedit infer --manifest test.json --work runs/qwen
retainedit score --manifest test.json --work runs/qwen
```

> 💡 You can also invoke `python -m retainedit` or `python pipeline.py` in place of `retainedit`. Use one dedicated `--work` directory per experiment configuration and keep the same `test.json` manifest across `infer` and `score`.

---

## 🔬 Pipeline Stages & Outputs

| Stage | Command | Description |
|:---|:---|:---|
| 📦 **1. Cache** | `retainedit cache --manifest train.json --work runs/qwen` | Caches frozen `Qwen-Image-Edit` same-state predictions at steps `16, 21, 26` and constructs weak `A`/`P`/`U` masks and composite targets $\mathbf{y}^*$. |
| 🏋️ **2. Train** | `retainedit train --work runs/qwen` | Fits Stage-1 shared-spatial controller (`LS`), then freezes `LS` and trains Stage-2 full controller (`GM`) (AdamW, 20 epochs, batch size 8, peak LR `3e-4`). |
| 🎨 **3. Infer** | `retainedit infer --manifest test.json --work runs/qwen` | Generates paired `base` and `retainedit` outputs under identical instructions and seeds. |
| 📊 **4. Score** | `retainedit score --manifest test.json --work runs/qwen` | Builds shared protected-region masks (using base output & reference) and computes MAE, SSIM, LPIPS, H₁, H₂, and L₂. |
| ✅ **CPU Tests** | `python -m unittest discover -s tests` | Runs lightweight CPU regression tests for wavelets, controller, losses, and pipeline integrity. |

| Output Path under `runs/qwen/` | Contents |
|:---|:---|
| `train/checkpoints/{LS,GM}/model.pt` | Trained Stage-1 (`LS`) and Stage-2 (`GM`) controller weights |
| `test/outputs/{base,retainedit}/<id>/output.png` | Paired base editor and RetainEdit generated images |
| `test/per_image.json` · `test/summary.json` | Per-image preservation metrics, dataset means, and valid pair counts |

---

## 📁 Repository Structure

```text
RetainEdit/
├── README.md                           # 🇬🇧 English documentation
├── README.zh-CN.md                     # 🇨🇳 Simplified Chinese documentation
├── LICENSE                             # 📄 Noncommercial academic research license
├── pyproject.toml                      # 📦 Package config & retainedit CLI entry point
├── requirements.txt                    # 📋 Pinned Python dependencies
├── pipeline.py                         # ⚡ Standalone launcher (alias for retainedit)
├── retainedit/
│   ├── cli.py                          # 🖥️ CLI subcommands (cache / train / infer / score)
│   ├── config.py                       # ⚙️ Pinned HF revisions, keep prompts & sampling steps
│   ├── pipeline.py                     # 🔄 End-to-end 4-stage workflow orchestration
│   ├── artifacts.py                    # 💾 Manifest binding, run locking & checkpoint digests
│   ├── metrics.py                      # 📊 Protected-region MAE, SSIM, LPIPS & Haar band errors
│   ├── model/
│   │   ├── controller.py               # 🧠 Shared-spatial (LS) & budget-matched full (GM) controllers
│   │   ├── features.py                 # 🔍 74-ch conditional contrast & wavelet-amplitude features
│   │   └── wavelets.py                 # 🌊 Two-level orthonormal Haar DWT / IDWT & band mixing
│   ├── qwen/
│   │   ├── engine.py                   # 🖼️ Qwen-Image-Edit wrapper & VAE latent encoding
│   │   ├── latents.py                  # 🧩 Latent packing / unpacking utilities
│   │   └── sampling.py                 # 🎯 Scheduler hook for same-state contrast & velocity correction
│   └── training/
│       ├── labels.py                   # 🏷️ Weak A/P/U region labeling & composite target builder
│       ├── losses.py                   # 📉 Region-balanced spatial BCE + protected/addition band MSE
│       └── trainer.py                  # 🏋️ Two-stage LS → GM AdamW training loop
├── tests/
│   └── test_pipeline.py                # ✅ CPU regression tests
└── docs/
    └── assets/                         # 🖼️ Paper PDF, visual comparison, framework & paired-gain figures
```

---

## 📝 Citation

If you find this work or codebase useful in your research, please consider citing:

```bibtex
@misc{retainedit2026learning,
  title        = {RetainEdit: Learning Where and What Frequency to Reuse in Retinal Lesion Editing},
  year         = {2026},
  howpublished = {\url{https://github.com/mrsongup/RetainEdit}}
}
```

---

## 🙏 Acknowledgements & License

- Built upon open-source image-editing backbones, medical datasets, and segmentation models: [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit), [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), [Fundus Lesion Segmenter](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d), Med-Banana, IDRiD, and PIE-Bench.
- Released under the [RetainEdit Noncommercial Academic Research License](./LICENSE), which permits running the unmodified code for noncommercial academic research. Modification, redistribution, and commercial use require prior written permission; third-party models and datasets retain their own terms.
