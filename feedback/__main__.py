"""Command line interface for byte replay and measurements."""
import argparse
from dataclasses import asdict
import json
import sys

from .events import EventReader, encode
from .metrics import evaluate
from .replay import Replay
from .training import Model, predict, train_step
from .workload import example, generate


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("fixture", help="write deterministic event bytes")
    make.add_argument("--size", type=int)
    for name in ("replay", "train", "metrics"):
        command = commands.add_parser(name)
        command.add_argument("--cutoff", type=int, default=20)
        command.add_argument("--chunk", type=int, default=8192)
    train = commands.choices["train"]
    train.add_argument("--workers", type=int, default=1)
    train.add_argument("--parallel", action="store_true")
    train.add_argument("--steps", type=int, default=1)
    train.add_argument("--statistic", choices=("accumulation", "energy"), default="accumulation")
    args = parser.parse_args()
    if args.command == "fixture":
        events = example() if args.size is None else generate(args.size)
        for event in events:
            sys.stdout.buffer.write(encode([event]))
        return
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    try:
        reader = EventReader()
        chunks = iter(lambda:sys.stdin.buffer.read(args.chunk), b"")
        replay = Replay(event for chunk in chunks for event in reader.feed(chunk))
        reader.finish()
        rows = replay.rows(args.cutoff)
        if args.command == "replay":
            for row in rows:
                print(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False))
        elif args.command == "metrics":
            print(json.dumps(evaluate(rows, [row.score for row in rows])))
        else:
            model = Model(statistic=args.statistic)
            history = [train_step(model, rows, args.workers, parallel=args.parallel)
                       for _ in range(args.steps)]
            scores = [predict(model,row) for row in rows]
            print(json.dumps({"history":history,"weights":model.weights,
                              "statistic":model.statistic,"squares":model.accumulation,
                              "energy":model.energy,"evaluation":evaluate(rows,scores)}, allow_nan=False))
    except ValueError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
