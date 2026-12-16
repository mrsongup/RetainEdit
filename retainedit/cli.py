import argparse
from pathlib import Path

from .artifacts import run_lock
from .pipeline import cache, infer, score, train


def main():
    parser = argparse.ArgumentParser(
        prog="retainedit", description="RetainEdit on the original Qwen-Image-Edit"
    )
    commands = parser.add_subparsers(dest="stage", required=True)
    stages = {
        "cache": (cache, "Cache Qwen predictions and build reference targets"),
        "train": (train, "Train the spatial and full controllers in sequence"),
        "infer": (infer, "Generate paired base and RetainEdit images"),
        "score": (score, "Evaluate paired images on common protected regions"),
    }
    for stage, (handler, description) in stages.items():
        command = commands.add_parser(stage, help=description, description=description)
        command.set_defaults(handler=handler)
        command.add_argument("--work", required=True, type=Path, help="Shared run directory")
        if stage != "train":
            command.add_argument("--manifest", required=True, type=Path, help="JSON case list")
    args = parser.parse_args()
    work = args.work.resolve()
    with run_lock(work):
        if args.stage == "train":
            args.handler(work)
        else:
            args.handler(args.manifest, work)
