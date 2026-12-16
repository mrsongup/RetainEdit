import torch
import torch.nn.functional as F

from ..model.wavelets import GROUPS, dwt


def weights(a, p):
    out = {}
    for b, size in [("H1", 48), ("H2", 24), ("L2", 24)]:
        factor = a.shape[-1] // size
        aa = F.avg_pool2d(a, factor)
        pp = -F.max_pool2d(-p, factor)
        known = F.avg_pool2d(a + p, factor)
        out[b] = {"A": aa * (known >= 0.5), "P": pp}
    return out


def loss(model, item, band_scales):
    space, alpha = model(item["features"])
    c = dwt(item["clean"])
    s = dwt(item["source"])
    q = dwt(item["target"])
    terms = []
    details = {}
    wa = F.avg_pool2d(item["A"], 16)
    wp = F.avg_pool2d(item["P"], 16)
    parts = []
    for mask, label in [(wa, 1.0), (wp, 0.0)]:
        if float(mask.sum()) > 0:
            parts.append(
                (
                    F.binary_cross_entropy_with_logits(
                        space, torch.full_like(space, label), reduction="none"
                    )
                    * mask
                ).sum()
                / mask.sum()
            )
    ls = torch.stack(parts).mean()
    terms.append(ls)
    details["space"] = float(ls.detach())
    masks = weights(item["A"], item["P"])
    for region, targets in [("P", s), ("A", q)]:
        parts = []
        for b, keys in GROUPS.items():
            mask = masks[b][region]
            den = mask.sum()
            if float(den) == 0:
                continue
            v = torch.stack(
                [
                    (c[k] + alpha[b] * (s[k] - c[k]) - targets[k]).square().mean(1, keepdim=True)
                    for k in keys
                ]
            ).mean(0)
            parts.append((v * mask).sum() / den / band_scales[b] ** 2)
        if parts:
            value = torch.stack(parts).mean()
            terms.append(value)
            details[region] = float(value.detach())
        else:
            details[region] = None
    return (torch.stack(terms).sum(), details)
