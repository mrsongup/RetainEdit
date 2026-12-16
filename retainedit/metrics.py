import statistics

import torch
import torch.nn.functional as F
from PIL import Image

from .model.wavelets import dwt


def _correlation(a, b, q):
    valid = q.expand_as(a).bool()
    if int(valid.sum()) < 2:
        return None
    a, b = (a[valid].double(), b[valid].double())
    a, b = (a - a.mean(), b - b.mean())
    den = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return None if float(den) <= 1e-12 else float((a * b).sum() / den)


def _ssim(a, b, q):
    if min(a.shape[-2:]) < 11:
        return {"value": None, "trusted_windows": 0}
    t = torch.arange(-5, 6, device=a.device, dtype=a.dtype)
    w = torch.exp(-t.square() / (2 * 1.5**2))
    w /= w.sum()
    kernel = (w[:, None] * w[None, :]).expand(3, 1, 11, 11)

    def filt(v):
        return F.conv2d(v, kernel, groups=3)

    u, v = (filt(a), filt(b))
    va, vb = ((filt(a * a) - u * u).clamp_min(0), (filt(b * b) - v * v).clamp_min(0))
    cov = filt(a * b) - u * v
    score = (
        (2 * u * v + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((u * u + v * v + 0.01**2) * (va + vb + 0.03**2))
    ).mean(1, keepdim=True)
    support = -F.max_pool2d(-q, 11, stride=1)
    n = int(support.sum())
    return {"value": None if n == 0 else float((score * support).sum() / n), "trusted_windows": n}


def rgb(p):
    im = Image.open(p).convert("RGB")
    assert im.size == (768, 768)
    return (
        torch.tensor(bytearray(im.tobytes()), dtype=torch.float32)
        .view(768, 768, 3)
        .permute(2, 0, 1)[None]
        / 255
    )


def mask(p):
    return (
        torch.tensor(bytearray(Image.open(p).convert("L").tobytes()), dtype=torch.float32).view(
            1, 1, 768, 768
        )
        / 255
    )


def mae(x, y, p):
    return (
        float(((x - y).abs().mean(1, keepdim=True) * p).sum() / p.sum()) if float(p.sum()) else None
    )


_lp = None


def score(x, y, p):
    global _lp
    if _lp is None:
        import lpips

        _lp = lpips.LPIPS(net="alex").eval()
    a, b = (dwt(x), dwt(y))
    bands = {}
    for name, ks, s in [
        ("H1", ["H1a", "H1b", "H1c"], 2),
        ("H2", ["H2a", "H2b", "H2c"], 4),
        ("L2", ["L2"], 4),
    ]:
        q = -F.max_pool2d(-p, s, s)
        u = torch.cat([a[k] for k in ks], 1)
        v = torch.cat([b[k] for k in ks], 1)
        bands[name] = {
            "mae": mae(u, v, q),
            "correlation": _correlation(u, v, q),
            "support": int(q.sum()),
        }
    patches = []
    for patch_size in [128, 64]:
        stride = patch_size // 2
        for yy in range(0, 768 - patch_size + 1, stride):
            for xx in range(0, 768 - patch_size + 1, stride):
                if bool((p[:, :, yy : yy + patch_size, xx : xx + patch_size] >= 1).all()):
                    patches.append((yy, xx))
        if patches:
            break
    if len(patches) > 16:
        patches = [patches[round(i * (len(patches) - 1) / 15)] for i in range(16)]
    with torch.no_grad():
        vals = [
            float(
                _lp(
                    x[:, :, yy : yy + patch_size, xx : xx + patch_size] * 2 - 1,
                    y[:, :, yy : yy + patch_size, xx : xx + patch_size] * 2 - 1,
                )
            )
            for yy, xx in patches
        ]
    return {
        "mae": mae(x, y, p),
        "ssim": _ssim(x, y, p)["value"],
        "lpips": statistics.mean(vals) if vals else None,
        "lpips_patches": len(vals),
        "lpips_patch_size": patch_size if vals else None,
        "bands": bands,
        "pixels": int(p.sum()),
    }
