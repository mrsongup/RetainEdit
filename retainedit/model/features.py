import torch
import torch.nn.functional as F

from .wavelets import GROUPS, dwt


def amplitudes(delta):
    bands = dwt(delta.float())
    out = {}
    for group, keys in GROUPS.items():
        value = torch.stack([bands[k].square().mean(1, keepdim=True).sqrt() for k in keys]).mean(0)
        out[group] = F.avg_pool2d(F.pad(value, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return out


def raw_features(source, clean, keep, alternative, sigma):
    source = source.float()
    response = clean.float() - keep.float()
    wording = alternative.float() - keep.float()
    drift = keep.float() - source
    contrasts = (response, wording, drift)

    def resize(tensor):
        return F.interpolate(tensor, size=(48, 48), mode="bilinear", align_corners=False)

    values = [resize(source), *map(resize, contrasts)]
    for contrast in contrasts:
        values.extend(resize(value) for value in amplitudes(contrast).values())
    values.append(torch.full_like(values[0][:, :1], float(sigma)))
    result = torch.cat(values, 1)
    assert result.shape[1] == 74 and torch.isfinite(result).all()
    return result
