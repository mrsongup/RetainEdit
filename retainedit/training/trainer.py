import gc
import math
import random
import time

import torch

from ..artifacts import complete, completed, read, save
from ..metrics import mask
from ..model.controller import Controller, GateController, load_teacher
from ..model.features import raw_features
from ..model.wavelets import GROUPS, dwt
from .losses import loss

SEED = 20261115
BATCH_SIZE = 8
EPOCHS = 20
PEAK_LR = 3e-4


def load_training_states(run, cases):
    items = []
    for case in cases:
        sid = case["id"]
        label_dir = run / "labels" / sid
        if not completed(label_dir):
            raise ValueError(f"Missing training labels for {sid}")
        source = (
            torch.load(run / "inputs" / sid / "cache.pt", map_location="cpu", weights_only=True)[
                "source_z"
            ]
            .squeeze(2)
            .float()
        )
        target = (
            torch.load(label_dir / "target.pt", map_location="cpu", weights_only=True)
            .squeeze(2)
            .float()
        )
        addition, protected, field = map(
            mask, [label_dir / "A.png", label_dir / "P.png", label_dir / "FOV.png"]
        )
        for task in ["E", "K3"] if case["identity"] else ["E"]:
            path = run / "cache" / sid / task
            if not completed(path):
                raise ValueError(f"Missing training states for {sid}/{task}")
            if task == "E" and (not read(label_dir / "quality.json")["edit_usable"]):
                continue
            for step, snap in torch.load(path / "states.pt", map_location="cpu", weights_only=True)[
                "states"
            ].items():
                pred = snap["clean"]
                clean = pred[task].float()
                features = raw_features(source, clean, pred["K"], pred["K2"], snap["sigma"])
                item = {
                    "id": sid,
                    "task": task,
                    "step": step,
                    "features": features,
                    "source": source,
                    "clean": clean,
                    "target": target if task == "E" else source,
                    "A": addition if task == "E" else torch.zeros_like(field),
                    "P": protected if task == "E" else field,
                }
                items.append(item)
    return items


def training_statistics(items):
    means, squares = [], []
    errors = {band: [] for band in GROUPS}
    for item in items:
        features = item["features"]
        means.append(features.mean((0, 2, 3), keepdim=True))
        squares.append(features.square().mean((0, 2, 3), keepdim=True))
        coefficients = dwt(item["clean"] - item["source"])
        for band, keys in GROUPS.items():
            power = torch.stack([coefficients[key].square().mean() for key in keys]).mean()
            errors[band].append(float(power))
    mean = torch.stack(means).mean(0)
    scale = (torch.stack(squares).mean(0) - mean.square()).clamp_min(0.0001).sqrt()
    scales = {
        band: max(0.001, (sum(values) / len(values)) ** 0.5) for band, values in errors.items()
    }
    return mean, scale, scales


def train_step(model, optimizer, parameters, items, indices, scales, update, updates):
    optimizer.zero_grad(set_to_none=True)
    warmup = min(1, update / max(1, updates * 0.05))
    progress = max(0, update - updates * 0.05)
    decay = 0.5 * (1 + math.cos(math.pi * progress / max(1, updates * 0.95)))
    for group in optimizer.param_groups:
        group["lr"] = PEAK_LR * (warmup * decay)
    total = 0.0
    for index in indices:
        sample = {
            key: value.cuda() if isinstance(value, torch.Tensor) else value
            for key, value in items[index].items()
        }
        value, _ = loss(model, sample, scales)
        value = value * 0.5
        if not torch.isfinite(value):
            raise FloatingPointError(f"Non-finite loss at update {update}")
        (value / len(indices)).backward()
        total += float(value.detach()) / len(indices)
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters):
        raise FloatingPointError(f"Missing or non-finite gradient at update {update}")
    grad = float(torch.nn.utils.clip_grad_norm_(parameters, 1))
    optimizer.step()
    return total, grad


def train(run, cases, kind):
    out = run / "checkpoints" / kind
    if completed(out):
        return
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    sources = [case["id"] for case in cases]
    n = len(sources)
    items = load_training_states(run, cases)
    usable = len({item["id"] for item in items if item["task"] == "E"})
    if usable < max(8, n // 4):
        raise ValueError(f"Insufficient usable weak edit supervision: {usable} of {n} sources")
    if kind == "LS":
        mean, scale, scales = training_statistics(items)
        model = Controller("LS", mean, scale).cuda()
        base = model
    else:
        teacher = load_teacher(run / "checkpoints/LS/model.pt")
        ck = torch.load(run / "checkpoints/LS/model.pt", map_location="cpu", weights_only=True)
        mean, scale, scales = ck["mean"], ck["scale"], ck["band_scales"]
        model = GateController(kind, mean, scale, teacher).cuda()
        base = model.base
    base.train()
    parameters = list(base.parameters())
    opt = torch.optim.AdamW(parameters, lr=PEAK_LR, weight_decay=0.0001)
    batches = math.ceil(len(items) / BATCH_SIZE)
    updates = batches * EPOCHS
    logs = []
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "definition.json",
        {
            "kind": kind,
            "n": n,
            "training_ids": sources,
            "usable_edit_sources": usable,
            "states": len(items),
            "updates": updates,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": PEAK_LR,
            "train_seed": SEED,
            "weak_supervision": True,
            "labels_in_inference": False,
            "normalization_fit_on_train_only": True,
            "retrain_from_scratch_for_scale_comparison": True,
            "gpu_streamed_microbatches": True,
        },
    )
    update = 0
    for epoch in range(EPOCHS):
        order = list(range(len(items)))
        rng.shuffle(order)
        for offset in range(0, len(order), BATCH_SIZE):
            update += 1
            indices = order[offset : offset + BATCH_SIZE]
            total, grad = train_step(
                model, opt, parameters, items, indices, scales, update, updates
            )
            if update == 1 or update % 100 == 0:
                rec = {
                    "update": update,
                    "total_updates": updates,
                    "loss": total,
                    "grad": grad,
                    "seconds": time.time() - start,
                }
                logs.append(rec)
                save(out / "progress.json", logs)
                print(kind, rec, flush=True)
        torch.save(
            {
                "kind": kind,
                "state": {k: v.detach().cpu() for k, v in base.state_dict().items()},
                "mean": mean.cpu(),
                "scale": scale.cpu(),
                "band_scales": scales,
                "epoch": epoch + 1,
                "update": update,
                "training_ids": sources,
                "optimizer": opt.state_dict(),
            },
            out / "last.pt",
        )
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    ck.pop("optimizer")
    torch.save(ck, out / "model.pt")
    save(
        out / "training.json",
        {
            "seconds": time.time() - start,
            "updates": update,
            "parameters": sum(p.numel() for p in parameters),
            "seed": SEED,
        },
    )
    complete(out, "model.pt", "definition.json", "training.json")
    del model, base, opt, items, parameters
    gc.collect()
    torch.cuda.empty_cache()
