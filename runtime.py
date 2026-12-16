import hashlib
import json
import os
import re
from contextlib import contextmanager

MODEL = "Qwen/Qwen-Image-Edit"
REVISION = "ac7f9318f633fc4b5778c59367c8128225f1e3de"
SEGMENTER = "ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d"
SEGMENTER_REVISION = "a2cfcb594e483d8baa17f24e1152009641cb9847"
KEEP = {
    "K": "Keep this image unchanged. Preserve all existing structures, colors, textures, and details.",
    "K2": "Keep the provided fundus photograph exactly as it is. Do not add, remove, move, recolor, or redraw any structures or details.",
    "K3": "Return the supplied retinal photograph without any edits. Keep every visible vessel, background pattern, color, brightness, and image detail exactly as in the input; do not introduce or remove any findings.",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def completed(folder):
    marker = folder / "complete.json"
    if not marker.exists():
        return False
    for name, expected in read(marker).items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Completed artifact has changed: {path}")
    return True


def complete(folder, *filenames):
    save(folder / "complete.json", {name: digest(folder / name) for name in filenames})


def bind(path, definition):
    if path.exists() and read(path) != definition:
        raise ValueError(f"Run inputs changed: {path}. Use a new work directory.")
    if not path.exists():
        save(path, definition)


def load_cases(path, require_reference=False):
    path = path.resolve()
    rows = read(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of cases.")
    cases = []
    seen = set()
    for row in rows:
        case = {key: row[key] for key in ("id", "source", "prompt", "seed")}
        sid = case["id"]
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in seen:
            raise ValueError(f"Invalid or repeated case id: {sid}")
        if not isinstance(case["prompt"], str) or not case["prompt"].strip():
            raise ValueError(f"Expected an edit prompt for {sid}")
        if type(case["seed"]) is not int or not 0 <= case["seed"] < 2**63:
            raise ValueError(f"Expected an integer seed in [0, 2**63) for {sid}")
        source = (path.parent / case["source"]).resolve()
        case.update(source=str(source), source_sha256=digest(source))
        if require_reference:
            reference = (path.parent / row["reference"]).resolve()
            case.update(reference=str(reference), reference_sha256=digest(reference))
            identity = row.get("identity", False)
            if type(identity) is not bool:
                raise ValueError(f"identity must be a Boolean for {sid}")
            case["identity"] = identity
        seen.add(sid)
        cases.append(case)
    return cases


@contextmanager
def run_lock(work):
    import fcntl

    work.mkdir(parents=True, exist_ok=True)
    with (work / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
