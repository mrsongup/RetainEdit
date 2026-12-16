def image_layout(z):
    if z.ndim != 5 or z.shape[2] != 1:
        raise ValueError("Expected N,C,1,H,W image latent")
    n, c, _, h, w = z.shape
    if min(n, c, h, w) <= 0 or h % 2 or w % 2:
        raise ValueError("Positive dimensions and even latent H/W required")
    return (n, c, h, w)


def pack(z):
    n, c, h, w = image_layout(z)
    return (
        z.reshape(n, c, h // 2, 2, w // 2, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(n, h * w // 4, 4 * c)
    )


def unpack_like(tokens, template):
    n, c, h, w = image_layout(template)
    if tokens.shape != (n, h * w // 4, c * 4):
        raise ValueError("Token count/channels do not match the recorded latent grid")
    return (
        tokens.reshape(n, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(n, c, 1, h, w)
    )
