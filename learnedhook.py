import inspect, torch
from probe import cfg
from learned import raw_features, modify

class LearnedReuse:

    def __init__(self, pipe, source, condition, text, task, model):
        self.pipe, self.source, self.condition, self.text, self.task = (pipe, source, condition, text, task)
        self.model = model
        self.count = 0
        self.maps = None
        self.records = []
        self.snapshots = {}

    def __enter__(self):
        from statebridge import pack, unpack_like, image_layout
        sch = self.pipe.scheduler
        self.original = sch.step

        def step(v, t, z, *a, **kw):
            i = self.count
            self.count += 1
            assert torch.equal(t, sch.timesteps[i])
            sig = float(sch.sigmas[i])
            row = dict(step=i + 1, sigma=sig, active=15 <= i < 30)
            if row['active']:
                clean = unpack_like(z.float() - sig * v.float(), self.source).squeeze(2)
                if self.maps is None or (i - 15) % 5 == 0:
                    n, _, h, w = image_layout(self.source)
                    _, _, ch, cw = image_layout(self.condition)
                    hidden = torch.cat([z, pack(self.condition)], 1)
                    raw = {}
                    for key in list(dict.fromkeys([self.task, 'K', 'K2', 'N'])):
                        e, m = self.text[key]
                        args = dict(hidden_states=hidden, encoder_hidden_states=e, encoder_hidden_states_mask=None if m is not None and bool(m.all()) else m, timestep=t.expand(n).to(z.dtype) / 1000, img_shapes=[[(1, h // 2, w // 2), (1, ch // 2, cw // 2)] for _ in range(n)], guidance=None, return_dict=False)
                        if 'txt_seq_lens' in inspect.signature(self.pipe.transformer.forward).parameters:
                            args['txt_seq_lens'] = m.sum(1).tolist()
                        raw[key] = self.pipe.transformer(**args)[0][:, :z.shape[1]]
                    guided = {k: cfg(raw[k], raw['N']) for k in set([self.task, 'K', 'K2'])}
                    assert torch.equal(guided[self.task], v), 'Native CFG mismatch'
                    preds = {k: unpack_like(z.float() - sig * p.float(), self.source).squeeze(2) for k, p in guided.items()}
                    feature = raw_features(self.source.squeeze(2), preds[self.task], preds['K'], preds['K2'], sig)
                    _, self.maps = self.model(feature)
                    row['native_replay_max_error'] = 0.0
                    self.snapshots[str(i + 1)] = {b: v.detach().cpu() for b, v in self.maps.items()}
                if not any((bool(v.any()) for v in self.maps.values())):
                    row.update(correction_rms=0.0, zero_weight_exact_bypass=True)
                    self.records.append(row)
                    return self.original(v, t, z, *a, **kw)
                new = modify(clean, self.source.squeeze(2), self.maps)
                value = pack(((unpack_like(z, self.source).squeeze(2).float() - new) / sig).to(v.dtype).unsqueeze(2))
                assert torch.isfinite(value).all()
                row.update(correction_rms=float((value.float() - v.float()).square().mean().sqrt()), alpha={b: float(v.mean()) for b, v in self.maps.items()})
                v = value
            self.records.append(row)
            return self.original(v, t, z, *a, **kw)
        sch.step = step
        return self

    def __exit__(self, *args):
        self.pipe.scheduler.step = self.original
