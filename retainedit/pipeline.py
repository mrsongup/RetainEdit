from statistics import mean

from .artifacts import bind, completed, digest, load_cases, read, save
from .config import MODEL, REVISION, TRAINING_TARGET


def training_manifest(run):
    definition = read(run / "manifest.json")
    if definition.get("training_target") != TRAINING_TARGET:
        raise ValueError(
            "This run uses a different training target. Cache and train in a new work directory."
        )
    return definition


def cache(manifest, work):
    from .qwen.engine import Engine, encode_cases
    from .training.labels import Labeler

    cases = load_cases(manifest, require_reference=True)
    run = work / "train"
    bind(
        run / "manifest.json",
        {"model": MODEL, "revision": REVISION, "training_target": TRAINING_TARGET, "cases": cases},
    )
    encode_cases(cases, run)
    pending = []
    for case in cases:
        sid = case["id"]
        labels = run / "labels" / sid
        tasks = ["E", "K3"] if case["identity"] else ["E"]
        if not completed(labels) or any(
            not completed(run / "cache" / sid / task) for task in tasks
        ):
            pending.append(case)
    if not pending:
        return
    engine = Engine()
    labeler = Labeler()
    for case in pending:
        sid = case["id"]
        inputs = run / "inputs" / sid
        native = run / "cache" / sid / "E"
        engine.generate(case, inputs, native, capture=True)
        labeler.build(case, inputs / "source.png", run / "labels" / sid, pipe=engine.pipe)
        if case["identity"]:
            engine.generate(case, inputs, run / "cache" / sid / "K3", task="K3", capture=True)
        print(f"cached {sid}", flush=True)


def train(work):
    from .training.trainer import train as fit

    run = work / "train"
    cases = training_manifest(run)["cases"]
    fit(run, cases, "LS")
    fit(run, cases, "GM")


def infer(manifest, work):
    from .model.controller import load_model, load_teacher
    from .qwen.engine import Engine, encode_cases

    cases = load_cases(manifest)
    run = work / "test"
    train_run = work / "train"
    training_manifest(train_run)
    checkpoints = train_run / "checkpoints"
    for stage in ("LS", "GM"):
        if not completed(checkpoints / stage):
            raise ValueError(f"Missing {stage} checkpoint. Run train first.")
    weights = {stage: digest(checkpoints / stage / "model.pt") for stage in ("LS", "GM")}
    bind(
        run / "manifest.json",
        {"model": MODEL, "revision": REVISION, "cases": cases, "checkpoints": weights},
    )
    encode_cases(cases, run)
    pending = [
        case
        for case in cases
        if any(
            not completed(run / "outputs" / method / case["id"])
            for method in ("base", "retainedit")
        )
    ]
    if not pending:
        return
    controller = load_model(
        checkpoints / "GM" / "model.pt", load_teacher(checkpoints / "LS" / "model.pt")
    )
    engine = Engine()
    for case in pending:
        sid = case["id"]
        inputs = run / "inputs" / sid
        engine.generate(case, inputs, run / "outputs" / "base" / sid)
        engine.generate(case, inputs, run / "outputs" / "retainedit" / sid, controller=controller)
        print(f"edited {sid}", flush=True)


def score(manifest, work):
    from .metrics import mask, rgb
    from .metrics import score as image_score
    from .training.labels import Labeler

    cases = load_cases(manifest, require_reference=True)
    inputs = load_cases(manifest)
    run = work / "test"
    if read(run / "manifest.json")["cases"] != inputs:
        raise ValueError("Scoring cases do not match inference cases.")
    bind(run / "score_definition.json", {"cases": cases})
    labeler = Labeler()
    values = []
    for case in cases:
        sid = case["id"]
        source = run / "inputs" / sid / "source.png"
        base = run / "outputs" / "base" / sid
        full = run / "outputs" / "retainedit" / sid
        if not all(completed(folder) for folder in (source.parent, base, full)):
            raise ValueError(f"Missing paired outputs for {sid}. Run infer first.")
        labels = run / "labels" / sid
        labeler.build(case, source, labels, native=base / "output.png")
        x = rgb(source)
        p = mask(labels / "P.png")
        for name, folder in (("base", base), ("retainedit", full)):
            result = image_score(x, rgb(folder / "output.png"), p)
            row = dict(
                id=sid, method=name, **{key: result[key] for key in ("mae", "ssim", "lpips")}
            )
            row.update({band: result["bands"][band]["mae"] for band in ("H1", "H2", "L2")})
            values.append(row)
    summary = {}
    for method in ("base", "retainedit"):
        summary[method] = {}
        for key in ("mae", "ssim", "lpips", "H1", "H2", "L2"):
            valid = [row[key] for row in values if row["method"] == method and row[key] is not None]
            summary[method][key] = {"mean": mean(valid) if valid else None, "n": len(valid)}
    save(run / "per_image.json", values)
    save(run / "summary.json", summary)
