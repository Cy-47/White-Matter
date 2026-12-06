"""Command-line entry point for one strict WhiteMatter training recipe."""

import argparse
import math
from pathlib import Path

from training.recipes import load_recipe


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train one WhiteMatter recipe.")
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--stream-revision", help="FineWeb dataset commit; enables source-order streaming")
    parser.add_argument(
        "--logical-world-size", type=int, help="Preserve streaming microbatch groups from this original world size"
    )
    parser.add_argument("--tokenizer-revision", help="Pinned tokenizer commit for streaming")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--log-every", type=int, default=50)
    cadence = parser.add_mutually_exclusive_group()
    cadence.add_argument("--save-every", type=int, help="Save every N updates; 0 disables periodic saves")
    cadence.add_argument("--save-every-seconds", type=float, help="Seconds between saves (default: 2700)")
    args = parser.parse_args(argv)
    if args.save_every is None and args.save_every_seconds is None:
        args.save_every_seconds = 2700.0
    args.save_every = args.save_every or 0
    args.save_every_seconds = args.save_every_seconds or 0.0
    if not math.isfinite(args.save_every_seconds) or args.save_every_seconds < 0:
        parser.error("--save-every-seconds must be finite and nonnegative")
    if args.log_every <= 0 or args.save_every < 0:
        parser.error("--log-every must be positive; --save-every must be nonnegative")
    if args.logical_world_size is not None and (args.logical_world_size <= 0 or not args.stream_revision):
        parser.error("--logical-world-size requires streaming and a positive value")
    if args.stream_revision:
        if not args.tokenizer_revision or args.data_dir:
            parser.error("streaming requires --tokenizer-revision and omits --data-dir")
    elif args.data_dir is None:
        parser.error("provide --data-dir or --stream-revision")
    args.recipe = args.recipe.expanduser().resolve()
    return args


def main():
    args = parse_args()
    recipe = load_recipe(args.recipe)
    from training.engine import train

    raise SystemExit(train(recipe, args))


if __name__ == "__main__":
    main()
