import torch
import torch.nn.functional as F
from reuse import dwt
GROUPS = {'H1': ['H1a', 'H1b', 'H1c'], 'H2': ['H2a', 'H2b', 'H2c'], 'L2': ['L2']}

def amplitudes(delta):
    bands = dwt(delta.float())
    out = {}
    for group, keys in GROUPS.items():
        value = torch.stack([bands[k].square().mean(1, keepdim=True).sqrt() for k in keys]).mean(0)
        out[group] = F.avg_pool2d(F.pad(value, (1, 1, 1, 1), mode='replicate'), 3, 1)
    return out
