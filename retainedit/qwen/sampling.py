import inspect

import torch

from ..config import GUIDANCE_SCALE, REFRESH_STEPS, REUSE_END
from ..model.features import raw_features
from ..model.wavelets import dwt, modify
from .latents import image_layout, pack, unpack_like


def cfg(conditional, negative, scale=GUIDANCE_SCALE):
    combined = negative + scale * (conditional - negative)
    return combined * (
        torch.norm(conditional, dim=-1, keepdim=True) / torch.norm(combined, dim=-1, keepdim=True)
    )


def fields(edit, keep, alternate, source):
    differences = {
        "R": edit.float() - keep.float(),
        "N": alternate.float() - keep.float(),
        "B": keep.float() - source.float(),
    }
    return {
        name: {
            band: values.square().mean(1, keepdim=True).sqrt()
            for band, values in dwt(delta).items()
        }
        for name, delta in differences.items()
    }


class SamplingHook:
    def __init__(self, pipe, source, condition, text, task, controller=None):
        self.scheduler = pipe.scheduler
        self.transformer = pipe.transformer
        self.source = source
        self.condition = condition
        self.text = text
        self.task = task
        self.controller = controller
        self.count = 0
        self.snapshots = {}
        self.records = []
        self.maps = None

    def __enter__(self):
        self.original_step = self.scheduler.step
        self.scheduler.step = self.step
        return self

    def __exit__(self, *args):
        self.scheduler.step = self.original_step

    def predict(self, noisy, timestep, sigma, velocity):
        batch, _, height, width = image_layout(self.source)
        _, _, cond_height, cond_width = image_layout(self.condition)
        hidden = torch.cat([noisy, pack(self.condition)], 1)
        shapes = [(1, height // 2, width // 2), (1, cond_height // 2, cond_width // 2)]
        needs_lengths = "txt_seq_lens" in inspect.signature(self.transformer.forward).parameters
        predictions = {}
        for key in (self.task, "K", "K2", "N"):
            embeddings, mask = self.text[key]
            kwargs = {
                "hidden_states": hidden,
                "encoder_hidden_states": embeddings,
                "encoder_hidden_states_mask": None if mask is None or bool(mask.all()) else mask,
                "timestep": timestep.expand(batch).to(noisy.dtype) / 1000,
                "img_shapes": [shapes for _ in range(batch)],
                "guidance": None,
                "return_dict": False,
            }
            if needs_lengths:
                kwargs["txt_seq_lens"] = mask.sum(1).tolist()
            predictions[key] = self.transformer(**kwargs)[0][:, : noisy.shape[1]]

        clean = {}
        for key in (self.task, "K", "K2"):
            guided = cfg(predictions[key], predictions["N"])
            if not torch.isfinite(guided).all():
                raise FloatingPointError(f"Non-finite prediction for {key} at step {self.count}")
            if key == self.task and not torch.equal(guided, velocity):
                error = float((guided.float() - velocity.float()).abs().max())
                raise RuntimeError(f"Qwen replay mismatch at step {self.count}: {error}")
            estimate = noisy.float() - sigma * guided.float()
            clean[key] = unpack_like(estimate, self.source).squeeze(2)
        return clean

    def capture(self, row, noisy, predictions):
        bands = fields(
            predictions[self.task], predictions["K"], predictions["K2"], self.source.squeeze(2)
        )
        self.snapshots[str(self.count)] = {
            "task": self.task,
            "step": self.count,
            "sigma": row["sigma"],
            "noisy": unpack_like(noisy, self.source).detach().cpu(),
            "clean": {key: value.detach().cpu() for key, value in predictions.items()},
            "fields": {
                name: {band: x.detach().cpu() for band, x in values.items()}
                for name, values in bands.items()
            },
        }
        row["field_mean"] = {
            name: {band: float(x.mean()) for band, x in values.items()}
            for name, values in bands.items()
        }

    def correct(self, row, noisy, velocity):
        if not any(bool(weight.any()) for weight in self.maps.values()):
            row.update(correction_rms=0.0, zero_weight_exact_bypass=True)
            return velocity
        sigma = row["sigma"]
        current = unpack_like(noisy.float() - sigma * velocity.float(), self.source).squeeze(2)
        mixed = modify(current, self.source.squeeze(2), self.maps)
        state = unpack_like(noisy, self.source).squeeze(2).float()
        corrected = pack(((state - mixed) / sigma).to(velocity.dtype).unsqueeze(2))
        if not torch.isfinite(corrected).all():
            raise FloatingPointError(f"Non-finite velocity at step {self.count}")
        row.update(
            correction_rms=float((corrected.float() - velocity.float()).square().mean().sqrt()),
            alpha={band: float(weight.mean()) for band, weight in self.maps.items()},
        )
        return corrected

    def step(self, model_output, timestep, sample, *args, **kwargs):
        index = self.count
        self.count += 1
        scheduler = self.scheduler
        if not torch.equal(timestep, scheduler.timesteps[index]):
            raise RuntimeError(f"Unexpected Qwen timestep at step {self.count}")
        if scheduler.step_index is not None and scheduler.step_index != index:
            raise RuntimeError(f"Unexpected scheduler index at step {self.count}")
        sigma = float(scheduler.sigmas[index])
        if not 0 < sigma <= 1.00001:
            raise ValueError(f"Invalid noise level at step {self.count}: {sigma}")
        refresh = self.count in REFRESH_STEPS
        row = {"step": self.count, "sigma": sigma}
        if self.controller is None:
            row.update(probed=refresh, intervention=False)
        else:
            row["active"] = REFRESH_STEPS[0] <= self.count <= REUSE_END

        if refresh:
            predictions = self.predict(sample, timestep, sigma, model_output)
            row["native_replay_max_error"] = 0.0
            if self.controller is None:
                self.capture(row, sample, predictions)
            else:
                features = raw_features(
                    self.source.squeeze(2),
                    predictions[self.task],
                    predictions["K"],
                    predictions["K2"],
                    sigma,
                )
                _, self.maps = self.controller(features)
                self.snapshots[str(self.count)] = {
                    band: weight.detach().cpu() for band, weight in self.maps.items()
                }
        if row.get("active"):
            model_output = self.correct(row, sample, model_output)
        self.records.append(row)
        return self.original_step(model_output, timestep, sample, *args, **kwargs)
