# RetainEdit

**RetainEdit: Learning Where and What Frequency to Reuse in Retinal Lesion Editing**

RetainEdit adds lesions to fundus photographs from text instructions. A lesion and a fine blood vessel can occupy the same small region. RetainEdit learns how much source information to reuse at each location and frequency scale. Inference takes a source image, an instruction, and a seed.

This release implements the Qwen-Image-Edit pipeline. The editor stays frozen. At steps 16, 21, and 26, the controller compares predictions for the edit and two preservation instructions at the same noisy state. At every step from 16 to 30, it mixes source and predicted Haar coefficients in three bands (`H1`, `H2`, `L2`).

**Usage terms.** You may run the unmodified code for noncommercial academic research only. Modification, redistribution, and commercial use require prior written permission. See the [license](LICENSE).

## Qwen results reported in the paper

The paper evaluates source preservation on 200 Med-Banana test images. Both methods use the same protected region for each image.

| Method | RGB MAE ↓ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Base editor | 0.017687 | 0.869795 | 0.127560 |
| RetainEdit | 0.013310 | 0.894819 | 0.092247 |

## Setup

Use Linux, Python 3.12, and a CUDA GPU with BF16 support. Install PyTorch and torchvision for your CUDA version. The reference environment uses PyTorch 2.11.0 and torchvision 0.26.0.

```bash
pip install -r requirements.txt
```

The first run downloads fixed revisions of the editor and lesion segmenter. [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [Lesion segmenter](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/tree/a2cfcb594e483d8baa17f24e1152009641cb9847)

## Data

Prepare separate JSON manifests for training and testing. Use image paths relative to each manifest. Training and scoring need paired reference images. Inference uses the source image, edit instruction, and seed. Here is an example record.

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

Each training sample produces one edit trajectory. Set `identity: true` to add one preservation trajectory with the same source image and seed. The full setup uses 2,000 training images and 500 extra preservation trajectories. Supply your own manifests and images. Training requires at least `max(8, N // 4)` usable edit sources after filtering, where `N` is the training set size.

## Run

```bash
python pipeline.py cache --manifest train.json --work runs/qwen
python pipeline.py train --work runs/qwen
python pipeline.py infer --manifest test.json --work runs/qwen
python pipeline.py score --manifest test.json --work runs/qwen
```

The training command fits the shared spatial controller (LS), freezes it, and trains the full controller. Each stage runs for 20 epochs with AdamW, a batch size of 8, and a peak learning rate of 3e-4. Both inference methods share the source image, instruction, and initial noise. Find images in `test/outputs/` under the work directory. Find the metrics in `test/per_image.json` and `test/summary.json`.

## Supervision and scoring

The paired editing reference defines the training addition region and supplies its content. The composite target uses the reference in the addition region and the source in the protected region. It blends the two across uncertain boundaries. The addition loss uses region occupancy weights and a valid-support filter. Use a fresh work directory for reference-supervised training.

For scoring, the base output defines the addition candidates. The paired reference also contributes to the uncertain region. Base and RetainEdit share the resulting protection region. The evaluator reports MAE, SSIM, LPIPS, and MAE in each of the three RGB Haar bands.
