import torch
from torch import nn
import torch.nn.functional as F
from reuse import dwt, idwt
from active import GROUPS, amplitudes

def raw_features(source, clean, keep, alternative, sigma):
    source = source.float()
    r = clean.float() - keep.float()
    n = alternative.float() - keep.float()
    b = keep.float() - source
    resize = lambda x: F.interpolate(x, size=(48, 48), mode='bilinear', align_corners=False)
    values = [resize(x) for x in [source, r, n, b]]
    for x in [r, n, b]:
        values.extend((resize(v) for v in amplitudes(x).values()))
    values.append(torch.full_like(values[0][:, :1], float(sigma)))
    result = torch.cat(values, 1)
    assert result.shape[1] == 74 and torch.isfinite(result).all()
    return result

class Controller(nn.Module):

    def __init__(self, kind, mean, scale):
        super().__init__()
        assert kind in ['LS', 'LSF']
        self.kind = kind
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.body = nn.Sequential(nn.Conv2d(74, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1), nn.SiLU())
        self.space = nn.Conv2d(32, 1, 1)
        self.band = nn.Conv2d(32, 3, 1) if kind == 'LSF' else None
        self.beta = nn.Parameter(torch.full((3,), -0.69314718)) if kind == 'LS' else None
        if self.band is not None:
            nn.init.zeros_(self.band.weight)
            nn.init.constant_(self.band.bias, -1.60943791)

    def forward(self, features):
        x = ((features - self.mean) / self.scale).clamp(-10, 10)
        h = self.body(x)
        space = self.space(h)
        if self.kind == 'LS':
            a = 0.75 * self.beta.sigmoid()[None, :, None, None] * (1 - space.sigmoid())
        else:
            a = 0.75 * self.band(h).sigmoid()
        maps = {b: a[:, i:i + 1] if b == 'H1' else F.avg_pool2d(a[:, i:i + 1], 2) for i, b in enumerate(GROUPS)}
        return (space, maps)

def modify(clean, source, alpha):
    c, s = (dwt(clean.float()), dwt(source.float()))
    for b, keys in GROUPS.items():
        for k in keys:
            c[k] = c[k] + alpha[b] * (s[k] - c[k])
    return idwt(c)

def weights(a, p):
    out = {}
    for b, size in [('H1', 48), ('H2', 24), ('L2', 24)]:
        factor = a.shape[-1] // size
        aa = F.avg_pool2d(a, factor)
        pp = -F.max_pool2d(-p, factor)
        known = F.avg_pool2d(a + p, factor)
        out[b] = {'A': aa * (known >= 0.5), 'P': pp}
    return out

def loss(model, item, band_scales):
    space, alpha = model(item['features'])
    c = dwt(item['clean'])
    s = dwt(item['source'])
    q = dwt(item['target'])
    terms = []
    details = {}
    wa = F.avg_pool2d(item['A'], 16)
    wp = F.avg_pool2d(item['P'], 16)
    parts = []
    for mask, label in [(wa, 1.0), (wp, 0.0)]:
        if float(mask.sum()) > 0:
            parts.append((F.binary_cross_entropy_with_logits(space, torch.full_like(space, label), reduction='none') * mask).sum() / mask.sum())
    ls = torch.stack(parts).mean()
    terms.append(ls)
    details['space'] = float(ls.detach())
    masks = weights(item['A'], item['P'])
    for region, targets in [('P', s), ('A', q)]:
        parts = []
        for b, keys in GROUPS.items():
            mask = masks[b][region]
            den = mask.sum()
            if float(den) == 0:
                continue
            v = torch.stack([(c[k] + alpha[b] * (s[k] - c[k]) - targets[k]).square().mean(1, keepdim=True) for k in keys]).mean(0)
            parts.append((v * mask).sum() / den / band_scales[b] ** 2)
        if parts:
            value = torch.stack(parts).mean()
            terms.append(value)
            details[region] = float(value.detach())
        else:
            details[region] = None
    return (torch.stack(terms).sum(), details)
