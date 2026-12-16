import inspect
import torch
from reuse import dwt

def cfg(cond, negative, scale=4.0):
    combined = negative + scale * (cond - negative)
    return combined * (torch.norm(cond, dim=-1, keepdim=True) / torch.norm(combined, dim=-1, keepdim=True))

def fields(e, k1, k2, source):
    assert e.shape == k1.shape == k2.shape == source.shape
    differences = {'R': e.float() - k1.float(), 'N': k2.float() - k1.float(), 'B': k1.float() - source.float()}
    return {name: {b: values.square().mean(1, keepdim=True).sqrt() for b, values in dwt(delta).items()} for name, delta in differences.items()}

class SameStateProbe:

    def __init__(self, pipe, source, condition, text, task, steps):
        self.pipe, self.source, self.condition, self.text, self.task = (pipe, source, condition, text, task)
        self.steps = set(steps)
        self.records = []
        self.snapshots = {}
        self.count = 0

    def __enter__(self):
        from statebridge import pack, unpack_like, image_layout
        sch = self.pipe.scheduler
        self.original = sch.step

        def step(v, t, z, *args, **kwargs):
            i = self.count
            self.count += 1
            assert torch.equal(t, sch.timesteps[i])
            if sch.step_index is not None:
                assert sch.step_index == i
            sigma = float(sch.sigmas[i])
            assert 0 < sigma <= 1.00001
            row = dict(step=i + 1, sigma=sigma, probed=i + 1 in self.steps, intervention=False)
            if i + 1 in self.steps:
                n, _, h, w = image_layout(self.source)
                _, _, ch, cw = image_layout(self.condition)
                hidden = torch.cat((z, pack(self.condition)), 1)
                raw = {}
                for key in list(dict.fromkeys([self.task, 'K', 'K2', 'N'])):
                    emb, mask = self.text[key]
                    kw = dict(hidden_states=hidden, encoder_hidden_states=emb, encoder_hidden_states_mask=None if mask is not None and bool(mask.all()) else mask, timestep=t.expand(n).to(z.dtype) / 1000, img_shapes=[[(1, h // 2, w // 2), (1, ch // 2, cw // 2)] for _ in range(n)], guidance=None, return_dict=False)
                    if 'txt_seq_lens' in inspect.signature(self.pipe.transformer.forward).parameters:
                        kw['txt_seq_lens'] = mask.sum(1).tolist()
                    raw[key] = self.pipe.transformer(**kw)[0][:, :z.shape[1]]
                guided = {key: cfg(raw[key], raw['N']) for key in set([self.task, 'K', 'K2'])}
                assert all((bool(torch.isfinite(x).all()) for x in guided.values()))
                error = float((guided[self.task].float() - v.float()).abs().max())
                assert torch.equal(guided[self.task], v), ('Native replay mismatch', i + 1, error)
                clean = {key: unpack_like(z.float() - sigma * value.float(), self.source).squeeze(2) for key, value in guided.items()}
                maps = fields(clean[self.task], clean['K'], clean['K2'], self.source.squeeze(2))
                snap = dict(task=self.task, step=i + 1, sigma=sigma, noisy=unpack_like(z, self.source).detach().cpu(), clean={key: x.detach().cpu() for key, x in clean.items()}, fields={name: {band: x.detach().cpu() for band, x in values.items()} for name, values in maps.items()})
                self.snapshots[str(i + 1)] = snap
                row.update(native_replay_max_error=error, field_mean={name: {band: float(x.mean()) for band, x in values.items()} for name, values in maps.items()})
            self.records.append(row)
            return self.original(v, t, z, *args, **kwargs)
        sch.step = step
        return self

    def __exit__(self, *args):
        self.pipe.scheduler.step = self.original
