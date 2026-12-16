import gc
import time
import types
from contextlib import nullcontext

import torch
from PIL import Image

from ..artifacts import complete, completed, save
from ..config import GUIDANCE_SCALE, INFERENCE_STEPS, KEEP, MODEL, REFRESH_STEPS, REVISION
from .latents import pack
from .sampling import SamplingHook


@torch.no_grad()
def encode_cases(cases, run):
    from diffusers import QwenImageEditPipeline

    pending = [case for case in cases if not completed(run / "inputs" / case["id"])]
    if not pending:
        return
    pipe = QwenImageEditPipeline.from_pretrained(
        MODEL, revision=REVISION, transformer=None, torch_dtype=torch.bfloat16
    )
    pipe.vae.eval().requires_grad_(False).cuda()
    pipe.text_encoder.eval().requires_grad_(False).cuda()
    for case in pending:
        folder = run / "inputs" / case["id"]
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(case["source"]) as source:
            image = source.convert("RGB")
        conditioned = pipe.image_processor.resize(image, 1024, 1024)
        pixels = pipe.image_processor.preprocess(image, 768, 768)
        source_z = pipe._encode_vae_image(
            pixels.unsqueeze(2).to("cuda", torch.bfloat16), generator=None
        )
        condition_z = pipe._encode_vae_image(
            pipe.image_processor.preprocess(conditioned, 1024, 1024)
            .unsqueeze(2)
            .to("cuda", torch.bfloat16),
            generator=None,
        )
        prompts = {"E": case["prompt"], "N": " ", "K": KEEP["K"], "K2": KEEP["K2"]}
        if case.get("identity"):
            prompts["K3"] = KEEP["K3"]
        text = {}
        for name, prompt in prompts.items():
            embedding, mask = pipe.encode_prompt(
                prompt=prompt, image=conditioned, device="cuda", max_sequence_length=512
            )
            if mask is None:
                mask = torch.ones(embedding.shape[:2], dtype=torch.long, device=embedding.device)
            text[name] = (embedding.cpu(), mask.cpu())
        source_rgb = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0)
        Image.fromarray(source_rgb.round().byte().numpy()).save(folder / "source.png")
        torch.save(
            {"source_z": source_z.cpu(), "condition_z": condition_z.cpu(), "text": text},
            folder / "cache.pt",
        )
        complete(folder, "source.png", "cache.pt")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


class Engine:
    def __init__(self):
        from diffusers import QwenImageEditPipeline

        self.pipe = QwenImageEditPipeline.from_pretrained(
            MODEL, revision=REVISION, text_encoder=None, torch_dtype=torch.bfloat16
        )
        self.pipe.vae.eval().requires_grad_(False).cuda()
        self.pipe.transformer.eval().requires_grad_(False).cuda()
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def generate(self, case, inputs, out, task="E", capture=False, controller=None):
        if completed(out):
            return
        out.mkdir(parents=True, exist_ok=True)
        data = torch.load(inputs / "cache.pt", map_location="cpu", weights_only=True)
        source = data["source_z"].cuda()
        condition = data["condition_z"].cuda()
        text = {name: tuple(value.cuda() for value in pair) for name, pair in data["text"].items()}
        noise = torch.randn(
            data["source_z"].shape,
            generator=torch.Generator().manual_seed(case["seed"]),
            dtype=source.dtype,
        ).cuda()
        pipe = self.pipe
        hook = None
        if capture or controller is not None:
            hook = SamplingHook(pipe, source, condition, text, task, controller)
        with Image.open(case["source"]) as original_image:
            image = pipe.image_processor.resize(original_image.convert("RGB"), 1024, 1024)
        original_encode = pipe._encode_vae_image
        calls = 0

        def cached(pipeline, image, generator=None):
            nonlocal calls
            assert image.shape[-2:] == (1024, 1024)
            calls += 1
            return condition

        pipe._encode_vae_image = types.MethodType(cached, pipe)
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            with hook if hook is not None else nullcontext():
                result = pipe(
                    image=image,
                    height=768,
                    width=768,
                    prompt_embeds=text[task][0],
                    prompt_embeds_mask=text[task][1],
                    negative_prompt_embeds=text["N"][0],
                    negative_prompt_embeds_mask=text["N"][1],
                    true_cfg_scale=GUIDANCE_SCALE,
                    guidance_scale=None,
                    num_inference_steps=INFERENCE_STEPS,
                    max_sequence_length=512,
                    latents=pack(noise),
                    generator=torch.Generator().manual_seed(case["seed"]),
                ).images[0]
            torch.cuda.synchronize()
        finally:
            pipe._encode_vae_image = original_encode
        assert calls == 1 and (hook is None or hook.count == INFERENCE_STEPS)
        elapsed = time.perf_counter() - start
        result.save(out / "output.png")
        save(
            out / "result.json",
            {
                "seed": case["seed"],
                "seconds": elapsed,
                "trace": hook.records if hook is not None else [],
            },
        )
        files = ["output.png", "result.json"]
        if capture:
            assert set(hook.snapshots) == {str(step) for step in REFRESH_STEPS}
            torch.save({"states": hook.snapshots}, out / "states.pt")
            files.append("states.pt")
        complete(out, *files)
