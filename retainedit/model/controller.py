import torch
import torch.nn.functional as F
from torch import nn

from .wavelets import GROUPS


class Controller(nn.Module):
    def __init__(self, kind, mean, scale):
        super().__init__()
        assert kind in ["LS", "LSF"]
        self.kind = kind
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.body = nn.Sequential(
            nn.Conv2d(74, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
        )
        self.space = nn.Conv2d(32, 1, 1)
        self.band = nn.Conv2d(32, 3, 1) if kind == "LSF" else None
        self.beta = nn.Parameter(torch.full((3,), -0.69314718)) if kind == "LS" else None
        if self.band is not None:
            nn.init.zeros_(self.band.weight)
            nn.init.constant_(self.band.bias, -1.60943791)

    def forward(self, features):
        x = ((features - self.mean) / self.scale).clamp(-10, 10)
        h = self.body(x)
        space = self.space(h)
        if self.kind == "LS":
            a = 0.75 * self.beta.sigmoid()[None, :, None, None] * (1 - space.sigmoid())
        else:
            a = 0.75 * self.band(h).sigmoid()
        maps = {
            b: a[:, i : i + 1] if b == "H1" else F.avg_pool2d(a[:, i : i + 1], 2)
            for i, b in enumerate(GROUPS)
        }
        return (space, maps)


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
    raise RuntimeError("Budget projection did not converge")


class GateController(nn.Module):
    def __init__(self, kind, mean, scale, teacher):
        super().__init__()
        assert kind in ["UM", "GM", "GA"]
        self.kind = kind
        self.base = Controller("LSF", mean, scale)
        self.teacher = teacher.requires_grad_(False).eval()

    def forward(self, features):
        space, maps = self.base(features)
        if self.kind in ["GM", "GA"]:
            keep = 1 - space.sigmoid()
            for b in GROUPS:
                maps[b] = maps[b] * (keep if b == "H1" else torch.nn.functional.avg_pool2d(keep, 2))
        with torch.no_grad():
            _, target = self.teacher(features)
        return (space, {b: match_budget(maps[b], target[b]) for b in GROUPS})


def load_teacher(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    teacher = Controller("LS", ck["mean"], ck["scale"])
    teacher.load_state_dict(ck["state"])
    return teacher.requires_grad_(False).eval().to(device)


def load_model(path, teacher):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = GateController(ck["kind"], ck["mean"], ck["scale"], teacher).to(
        next(teacher.parameters()).device
    )
    model.base.load_state_dict(ck["state"])
    return model.requires_grad_(False).eval()
