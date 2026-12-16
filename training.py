import math, random, time, gc
from runtime import complete, completed, read, save
import torch
from learned import Controller, raw_features, loss
from gate import GateController, load_teacher
from reuse import dwt
from active import GROUPS
from metrics import mask

def train(run, cases, kind):
    out = run / 'checkpoints' / kind
    if completed(out):
        return
    torch.manual_seed(20261115)
    rng = random.Random(20261115)
    sources = [case['id'] for case in cases]
    n = len(sources)
    items = []
    means = []
    squares = []
    bands = {b: [] for b in GROUPS}
    for case in cases:
        sid0 = case['id']
        sid = sid0
        lab = run / 'labels' / sid
        if not completed(lab):
            raise ValueError(f'Missing training labels for {sid}')
        source = torch.load(run / 'inputs' / sid / 'cache.pt', map_location='cpu', weights_only=True)['source_z'].squeeze(2).float()
        target = torch.load(lab / 'target.pt', map_location='cpu', weights_only=True).squeeze(2).float()
        aa, pp, ff = map(mask, [lab / 'A.png', lab / 'P.png', lab / 'FOV.png'])
        for task in ['E', 'K3'] if case['identity'] else ['E']:
            path = run / 'cache' / sid / task
            if not completed(path):
                raise ValueError(f'Missing training states for {sid}/{task}')
            if task == 'E' and (not read(lab / 'quality.json')['edit_usable']):
                continue
            for step, snap in torch.load(path / 'states.pt', map_location='cpu', weights_only=True)['states'].items():
                pred = snap['clean']
                clean = pred[task].float()
                features = raw_features(source, clean, pred['K'], pred['K2'], snap['sigma'])
                item = dict(id=sid0, task=task, step=step, features=features, source=source, clean=clean, target=target if task == 'E' else source, A=aa if task == 'E' else torch.zeros_like(ff), P=pp if task == 'E' else ff)
                items.append(item)
                means.append(features.mean((0, 2, 3), keepdim=True))
                squares.append(features.square().mean((0, 2, 3), keepdim=True))
                coef = dwt(clean - source)
                for b, ks in GROUPS.items():
                    bands[b].append(float(torch.stack([coef[k].square().mean() for k in ks]).mean()))
    assert len({x['id'] for x in items if x['task'] == 'E'}) >= max(8, n // 4), 'Insufficient usable weak edit supervision'
    mean = torch.stack(means).mean(0)
    scale = (torch.stack(squares).mean(0) - mean.square()).clamp_min(0.0001).sqrt()
    scales = {b: max(0.001, (sum(v) / len(v)) ** 0.5) for b, v in bands.items()}
    if kind == 'LS':
        model = Controller('LS', mean, scale).cuda()
        base = model
    else:
        teacher = load_teacher(run / 'checkpoints/LS/model.pt')
        ck = torch.load(run / 'checkpoints/LS/model.pt', map_location='cpu', weights_only=True)
        mean, scale, scales = (ck['mean'], ck['scale'], ck['band_scales'])
        model = GateController(kind, mean, scale, teacher).cuda()
        base = model.base
    base.train()
    parameters = list(base.parameters())
    opt = torch.optim.AdamW(parameters, lr=0.0003, weight_decay=0.0001)
    batches = math.ceil(len(items) / 8)
    updates = batches * 20
    logs = []
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'definition.json', dict(kind=kind, n=n, training_ids=sources, usable_edit_sources=len({x['id'] for x in items if x['task'] == 'E'}), states=len(items), updates=updates, epochs=20, batch_size=8, lr=0.0003, train_seed=20261115, weak_supervision=True, labels_in_inference=False, normalization_fit_on_train_only=True, retrain_from_scratch_for_scale_comparison=True, gpu_streamed_microbatches=True))
    u = 0
    for epoch in range(20):
        order = list(range(len(items)))
        rng.shuffle(order)
        for offset in range(0, len(order), 8):
            u += 1
            opt.zero_grad(set_to_none=True)
            inds = order[offset:offset + 8]
            total = 0
            factor = min(1, u / max(1, updates * 0.05)) * 0.5 * (1 + math.cos(math.pi * max(0, u - updates * 0.05) / max(1, updates * 0.95)))
            for group in opt.param_groups:
                group['lr'] = 0.0003 * factor
            for idx in inds:
                micro = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in items[idx].items()}
                val, _ = loss(model, micro, scales)
                val = val * 0.5
                assert torch.isfinite(val)
                (val / len(inds)).backward()
                total += float(val.detach()) / len(inds)
            assert all((p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            grad = float(torch.nn.utils.clip_grad_norm_(parameters, 1))
            opt.step()
            if u == 1 or u % 100 == 0:
                rec = dict(update=u, total_updates=updates, loss=total, grad=grad, seconds=time.time() - start)
                logs.append(rec)
                save(out / 'progress.json', logs)
                print(kind, rec, flush=True)
        torch.save(dict(kind=kind, state={k: v.detach().cpu() for k, v in base.state_dict().items()}, mean=mean.cpu(), scale=scale.cpu(), band_scales=scales, epoch=epoch + 1, update=u, training_ids=sources, optimizer=opt.state_dict()), out / 'last.pt')
    ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
    ck.pop('optimizer')
    torch.save(ck, out / 'model.pt')
    save(out / 'training.json', dict(seconds=time.time() - start, updates=u, parameters=sum((p.numel() for p in parameters)), seed=20261115))
    complete(out, 'model.pt', 'definition.json', 'training.json')
    del model, base, opt, items, parameters
    gc.collect()
    torch.cuda.empty_cache()
