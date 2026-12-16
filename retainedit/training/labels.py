from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from scipy import ndimage as ndi

from ..artifacts import complete, completed, digest, save
from ..config import SEGMENTER, SEGMENTER_REVISION


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB").resize((768, 768)), dtype=np.float32) / 255


def field(x):
    f = ndi.binary_fill_holes(x.max(-1) > 0.06)
    lab, n = ndi.label(f)
    if n:
        f = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return ndi.binary_erosion(f, iterations=10)


def png(p, x):
    Image.fromarray((np.clip(x, 0, 1) * 255).round().astype("uint8")).save(p)


class Labeler:
    def __init__(self):
        import torchseg

        weights = Path(hf_hub_download(SEGMENTER, "model.safetensors", revision=SEGMENTER_REVISION))
        self.weight_sha = digest(weights)
        self.model = torchseg.create_model(
            arch="unet",
            encoder_name="seresnext50_32x4d",
            encoder_weights=None,
            in_channels=3,
            classes=5,
        )
        self.model.load_state_dict(
            {k.removeprefix("model."): v for k, v in load_file(str(weights)).items()}, strict=True
        )
        self.model.eval().requires_grad_(False).to("cuda")

    @torch.no_grad()
    def predict(self, x):
        t = torch.from_numpy(x.copy()).permute(2, 0, 1)[None].to("cuda")
        t = F.interpolate(t, (1024, 1024), mode="bilinear", align_corners=False)
        mean = t.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = t.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        prob = self.model((t - mean) / std).softmax(1)
        return (
            F.interpolate(prob, (768, 768), mode="bilinear", align_corners=False)[0, 1:]
            .cpu()
            .numpy()
        )

    @torch.no_grad()
    def build(self, case, source, out, *, pipe=None, native=None):
        if completed(out):
            return
        out.mkdir(parents=True, exist_ok=True)
        x = rgb(source)
        ref = rgb(case["reference"])
        candidate = ref if native is None else rgb(native)
        f = field(x)
        sx, sr = self.predict(x), self.predict(ref)
        sc = sr if native is None else self.predict(candidate)
        addition = (sc > 0.6) & (sc - sx > 0.25)
        a = addition.any(0) & (np.abs(candidate - x).mean(-1) > 0.02) & f
        lab, num = ndi.label(a)
        sizes = np.bincount(lab.ravel())
        a = np.isin(lab, np.where(sizes >= 4)[0][1:]) if num else a
        possible = ((sc > 0.2) & (sc - sx > 0.1)).any(0) | a
        if native is not None:
            possible |= ((sr > 0.2) & (sr - sx > 0.1)).any(0)
        u = ndi.binary_dilation(possible, iterations=12) & f & ~a
        p = f & ~a & ~u
        alpha = ndi.gaussian_filter(a.astype(np.float32), 2)
        alpha[a] = 1
        alpha[p | ~f] = 0
        target = x * (1 - alpha[..., None]) + candidate * alpha[..., None]
        for name, v in [("A", a), ("P", p), ("U", u), ("FOV", f)]:
            png(out / (name + ".png"), v)
        png(out / "target.png", target)
        files = ["A.png", "P.png", "U.png", "FOV.png", "target.png", "quality.json"]
        if pipe is not None:
            with Image.open(out / "target.png") as image:
                v = (
                    pipe.image_processor.preprocess(image, 768, 768)
                    .unsqueeze(2)
                    .to("cuda", torch.bfloat16)
                )
            z = pipe._encode_vae_image(v, generator=None)
            torch.save(z.cpu(), out / "target.pt")
            files.append("target.pt")
        ok = (
            int(a.sum()) >= 4
            and float(p.sum() / max(1, f.sum())) >= 0.3
            and (float(a.sum() / max(1, f.sum())) < 0.25)
        )
        quality = {
            "source_id": case["id"],
            "automatic_weak_labels": True,
            "clinically_reviewed": False,
            "edit_usable": ok,
            "A_pixels": int(a.sum()),
            "P_pixels": int(p.sum()),
            "U_pixels": int(u.sum()),
            "FOV_pixels": int(f.sum()),
            "P_coverage": float(p.sum() / max(1, f.sum())),
            "label_weight": 0.5,
            "thresholds": {
                "prob": 0.6,
                "delta": 0.25,
                "uncertain_prob": 0.2,
                "uncertain_delta": 0.1,
                "rim": 12,
            },
            "source_sha256": case["source_sha256"],
            "reference_sha256": case["reference_sha256"],
            "target_source": "paired_reference" if native is None else "base_editor",
            "segmenter": self.weight_sha,
        }
        if native is not None:
            quality["native_sha256"] = digest(native)
        save(out / "quality.json", quality)
        complete(out, *files)
