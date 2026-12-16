GROUPS = {"H1": ["H1a", "H1b", "H1c"], "H2": ["H2a", "H2b", "H2c"], "L2": ["L2"]}


def split(x):
    assert x.ndim == 4 and x.shape[-1] % 2 == x.shape[-2] % 2 == 0
    a, b, c, d = (x[..., ::2, ::2], x[..., ::2, 1::2], x[..., 1::2, ::2], x[..., 1::2, 1::2])
    return [(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2]


def join(bands):
    low, horizontal, vertical, diagonal = bands
    y = low.new_empty((*low.shape[:-2], low.shape[-2] * 2, low.shape[-1] * 2))
    y[..., ::2, ::2] = (low + horizontal + vertical + diagonal) / 2
    y[..., ::2, 1::2] = (low - horizontal + vertical - diagonal) / 2
    y[..., 1::2, ::2] = (low + horizontal - vertical - diagonal) / 2
    y[..., 1::2, 1::2] = (low - horizontal - vertical + diagonal) / 2
    return y


def dwt(x):
    q = split(x)
    r = split(q[0])
    return {
        "L2": r[0],
        "H2a": r[1],
        "H2b": r[2],
        "H2c": r[3],
        "H1a": q[1],
        "H1b": q[2],
        "H1c": q[3],
    }


def idwt(c):
    return join(
        [join([c[k] for k in ["L2", "H2a", "H2b", "H2c"]])] + [c[k] for k in ["H1a", "H1b", "H1c"]]
    )


def modify(clean, source, alpha):
    c, s = (dwt(clean.float()), dwt(source.float()))
    for b, keys in GROUPS.items():
        for k in keys:
            c[k] = c[k] + alpha[b] * (s[k] - c[k])
    return idwt(c)
