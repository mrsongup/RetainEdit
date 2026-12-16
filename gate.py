import torch
from torch import nn
from learned import Controller as Base
from active import GROUPS

def match_budget(raw, target):
    assert raw.shape == target.shape
    target_mean = target.detach().mean((-2, -1), keepdim=True)
    raw = raw.clamp_min(1e-08)
    fixed = torch.zeros_like(raw)
    free = torch.ones_like(raw, dtype=torch.bool)
    count = raw.shape[-2] * raw.shape[-1]
    for _ in range(24):
        remain = (target_mean * count - fixed.sum((-2, -1), keepdim=True)).clamp_min(0)
        proposals = raw * free * remain / (raw * free).sum((-2, -1), keepdim=True).clamp_min(1e-12)
        over = free & (proposals > 0.75)
        if not bool(over.any()):
            result = fixed + proposals
            assert (result.mean((-2, -1), keepdim=True) - target_mean).abs().max() < 2e-06
            assert result.max() <= 0.750001 and torch.isfinite(result).all()
            return result
        fixed = fixed + over * 0.75
        free = free & ~over
    raise RuntimeError('Budget projection did not converge')

class GateController(nn.Module):

    def __init__(self, kind, mean, scale, teacher):
        super().__init__()
        assert kind in ['UM', 'GM', 'GA']
        self.kind = kind
        self.base = Base('LSF', mean, scale)
        self.teacher = teacher.requires_grad_(False).eval()

    def forward(self, features):
        space, maps = self.base(features)
        if self.kind in ['GM', 'GA']:
            keep = 1 - space.sigmoid()
            for b in GROUPS:
                maps[b] = maps[b] * (keep if b == 'H1' else torch.nn.functional.avg_pool2d(keep, 2))
        with torch.no_grad():
            _, target = self.teacher(features)
        return (space, {b: match_budget(maps[b], target[b]) for b in GROUPS})

def load_teacher(path, device='cuda'):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    teacher = Base('LS', ck['mean'], ck['scale'])
    teacher.load_state_dict(ck['state'])
    return teacher.requires_grad_(False).eval().to(device)

def load_model(path, teacher):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = GateController(ck['kind'], ck['mean'], ck['scale'], teacher).to(next(teacher.parameters()).device)
    model.base.load_state_dict(ck['state'])
    return model.requires_grad_(False).eval()
