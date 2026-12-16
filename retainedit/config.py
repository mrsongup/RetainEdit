MODEL = "Qwen/Qwen-Image-Edit"
REVISION = "ac7f9318f633fc4b5778c59367c8128225f1e3de"
SEGMENTER = "ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d"
SEGMENTER_REVISION = "a2cfcb594e483d8baa17f24e1152009641cb9847"
KEEP = {
    "K": "Keep this image unchanged. Preserve all existing structures, colors, textures, and details.",
    "K2": "Keep the provided fundus photograph exactly as it is. Do not add, remove, move, recolor, or redraw any structures or details.",
    "K3": "Return the supplied retinal photograph without any edits. Keep every visible vessel, background pattern, color, brightness, and image detail exactly as in the input; do not introduce or remove any findings.",
}


REFRESH_STEPS = (16, 21, 26)
REUSE_END = 30
INFERENCE_STEPS = 50
GUIDANCE_SCALE = 4.0
TRAINING_TARGET = "paired_reference"
