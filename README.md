# RetainEdit: Learning Where and What Frequency to Reuse in Retinal Lesion Editing

**English** · [简体中文](README.zh-CN.md)

*Learning Where and What Frequency to Reuse in Retinal Lesion Editing*

RetainEdit takes a fundus photograph and a text instruction, such as “add a small cluster of hard exudates near the macula.” It synthesizes the requested lesions while preserving the eye’s vessels, texture, and illumination. The user supplies no mask.

**A lesion and a vessel can share the same patch.** Copy too much of the source and the lesion can disappear. Regenerate the whole patch and a fine vessel can shift. RetainEdit learns a separate reuse weight for each location and frequency band, so it can preserve a vessel edge while allowing the surrounding appearance to change.

On 200 Med-Banana test images, RetainEdit reduces protected-region MAE by **24.75%** and LPIPS by **27.68%** relative to the original Qwen-Image-Edit. [Full comparison](#qwen-results) · [Run the code](#run-the-code) · [Research license](LICENSE)

![Source, base editor, FreqEdit, and RetainEdit. Enlarged lesion crops and RGB change maps appear below the photographs.](docs/assets/comparison.png)

**How to read the figure.** The request includes small red spots and hemorrhages. Compare the boxed area across columns, then follow the vessels above the optic disc in the heatmaps. Darker orange means a larger change from the source, including the requested additions. Only the MAE values use the protected region.

This matched development example uses the same image, instruction, and seed (1380995456) for all three methods. It comes from an early experiment with a medically adapted Qwen editor and a RetainEdit controller trained on 96 sources. The table below reports the paper’s original-Qwen experiment.

## Why separate location and frequency?

In 50 paired trials, we asked Qwen to keep each image unchanged using two equivalent instructions. Rephrasing the request reduced the finest-band error by **14.50%** but increased the low-frequency error by **27.93%**. Fine detail can stay close to the source even as the overall appearance drifts.

| Approach | What it controls |
|:---|:---|
| SliderEdit | The strength of the editing instruction |
| SpotEdit | Which spatial tokens reuse source features |
| FreqEdit | How much high-frequency information to inject from a reference |
| **RetainEdit** | How much source content to reuse at each location for fine detail (H₁), coarser detail (H₂), and low-frequency appearance (L₂) |

## Qwen results

Table 1 of the paper reports source preservation on 200 Med-Banana test images. Each comparison fixes the source, edit request, and initial noise. Scores use the protected region. LPIPS has 199 valid pairs. H₁, H₂, and L₂ measure errors in the two-level Haar coefficients of the final RGB images. Bold marks the best value in each column.

| Method | MAE ↓ | SSIM ↑ | LPIPS ↓ | H₁ ↓ | H₂ ↓ | L₂ ↓ |
|:---|---:|---:|---:|---:|---:|---:|
| Base editor | 0.017687 | 0.869795 | 0.127560 | 0.006321 | 0.013370 | 0.061580 |
| FreqEdit | 0.016109 | 0.885881 | 0.119794 | 0.006133 | 0.012429 | 0.055434 |
| SpotEdit | 0.014149 | 0.824212 | 0.108221 | 0.006664 | 0.013634 | 0.048241 |
| Stable Flow | 0.080133 | 0.609640 | 0.439237 | 0.012276 | 0.030134 | 0.308088 |
| FreeFlux | 0.064435 | 0.590012 | 0.487289 | 0.014561 | 0.040417 | 0.225813 |
| VAE-LFA | 0.049289 | 0.736202 | 0.273674 | 0.007709 | 0.016193 | 0.187682 |
| SliderEdit | 0.016815 | 0.869537 | **0.086394** | 0.006729 | 0.012082 | 0.054765 |
| **RetainEdit** | **0.013310** | **0.894819** | 0.092247 | **0.006087** | **0.011923** | **0.042803** |

RetainEdit leads on five measures. SliderEdit has the lowest LPIPS. FreqEdit and RetainEdit have similar H₁ errors, yet RetainEdit reduces L₂ error by **22.79%** relative to FreqEdit. These metrics measure preservation. Lesion completion requires a separate assessment.

<details>
<summary>Paired results across individual images</summary>

![Joint reductions in fine- and low-frequency errors and the cumulative distribution of LPIPS gains](docs/assets/paired-gains.png)

Relative to the base editor, RetainEdit reduces both H₁ and L₂ error on **152/200** images and reduces LPIPS on **196/199** valid pairs. Positive gain means lower error. Shading shows pointwise 95% intervals.

</details>

## How it works

![RetainEdit pipeline with same-state predictions, a reuse controller, and two-level Haar mixing](docs/assets/framework.png)

1. **Compare three predictions.** At the same noisy state, the frozen editor processes the edit and two keep instructions. Their differences reveal the edit response, drift from the source, and sensitivity to wording.
2. **Predict reuse weights.** A controller maps these signals to three spatial weight maps. It refreshes them at steps 16, 21, and 26 of a 50-step trajectory.
3. **Reuse source coefficients.** At every step from 16 through 30, the latest maps mix source and current predictions in the Haar domain. The native Qwen sampler then advances with the corrected velocity.

## Run the code

This release implements the original Qwen-Image-Edit pipeline. The commands below train both controllers and generate paired base and RetainEdit outputs. Supply your own images and manifests.

### 1. Install

Use Linux, Python 3.12, and a CUDA GPU with BF16 support. Create and activate a virtual environment.

```bash
git clone https://github.com/mrsongup/RetainEdit.git
cd RetainEdit
python -m venv .venv
source .venv/bin/activate
```

Install the CUDA builds of PyTorch 2.11.0 and torchvision 0.26.0 for your system in this environment. Then install RetainEdit.

```bash
python -m pip install -e .
retainedit --help
```

The first run downloads pinned revisions of [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) and the [lesion segmenter](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/tree/a2cfcb594e483d8baa17f24e1152009641cb9847).

### 2. Prepare the data

Create separate `train.json` and `test.json` arrays. Each record has a unique ID. Image paths are relative to the manifest. Training and scoring require a paired reference. Inference reads the ID, source, prompt, and seed.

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

Each source contributes one edit trajectory. Set `identity` to `true` to add a preservation trajectory with the same seed. The paper uses 2,000 training sources and 500 extra preservation trajectories. For a training set of size N, at least `max(8, N // 4)` edit sources must pass weak-label filtering.

### 3. Cache, train, edit, and evaluate

```bash
retainedit cache --manifest train.json --work runs/qwen
retainedit train --work runs/qwen
retainedit infer --manifest test.json --work runs/qwen
retainedit score --manifest test.json --work runs/qwen
```

You can also use `python -m retainedit` or `python pipeline.py` in place of `retainedit`. Use one work directory per configuration. Keep the same test manifest for inference and scoring.

Training first fits the shared spatial controller (LS). It then freezes LS and trains the full controller (GM). Each stage uses AdamW for 20 epochs with a batch size of 8 and a peak learning rate of 3e-4. The paired reference supplies the addition target. The source supplies the preservation target. Uncertain boundaries blend the two.

For scoring, the base output defines addition candidates. The reference also informs the uncertain region. Both methods share the resulting protected region.

| Path under `runs/qwen/` | Contents |
|:---|:---|
| `train/checkpoints/{LS,GM}/model.pt` | Both trained controllers |
| `test/outputs/{base,retainedit}/<id>/output.png` | Paired images |
| `test/per_image.json` · `test/summary.json` | Per-image scores, means, and valid counts |

## Code guide

[Pipeline](retainedit/pipeline.py) · [Qwen sampling](retainedit/qwen/sampling.py) · [Controller](retainedit/model/controller.py) · [Wavelets](retainedit/model/wavelets.py) · [Training](retainedit/training) · [Metrics](retainedit/metrics.py)

Run the CPU regression tests with `python -m unittest discover -s tests`.

## License

The [RetainEdit Noncommercial Academic Research License](LICENSE) permits running the unmodified code for noncommercial academic research. Modification, redistribution, and commercial use require prior written permission. Third-party models and datasets retain their own terms.
