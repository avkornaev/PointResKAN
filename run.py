"""CLI for the supervised GA-PINN adaptation of steady Point-ResKAN."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from dataset import PairedData


def positive(s):
    k = int(s)
    if k <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "train", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if name != "inspect":
            cmd.add_argument("--device", default="cpu")
            cmd.add_argument("--chunk", type=positive, default=4096)
        if name == "train":
            # 5000 epochs and batch 8 follow IV.1. Seed 42 and validation
            # every 50 epochs are local defaults, not from the source paper.
            cmd.add_argument("--epochs", type=positive, default=5000)
            cmd.add_argument("--val-every", type=positive, default=50)
            cmd.add_argument("--micro", type=int, choices=range(1, 9), default=8)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--no-skip", action="store_true")
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--lr-schedule", choices=("baseline", "fixed", "plateau"),
                             default="baseline", help="learning-rate schedule (default: baseline)")
            cmd.add_argument("--lr-drop-after", type=positive, metavar="EPOCH",
                             help="last epoch at 0.0004; required with --lr-schedule fixed")
        if name == "evaluate":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--split", choices=("train", "val", "test"), required=True)
            cmd.add_argument("--cases-csv", type=Path, help="v23 FT denominators for train/test only")
            cmd.add_argument("--save-fields", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        fixed_schedule = args.lr_schedule == "fixed"
        if fixed_schedule != (args.lr_drop_after is not None):
            parser.error("--lr-drop-after is required with --lr-schedule fixed and only valid with fixed")
    data = PairedData(args.data)
    if args.out.resolve().is_relative_to(data.root.resolve()):
        parser.error("Use an output path outside the data folder")
    info = dict(cases=Counter(r["split"] for r in data.rows), files=len(data.rows),
                manifest=data.digest, publication_ready=data.publication_ready)
    if args.command == "inspect":
        # Strictly a metadata and file-presence check. Content hashes are checked on load.
        if args.out.suffix != ".json" or args.out.resolve() == (args.data/"manifest.json").resolve():
            parser.error("Output must be a separate JSON file")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(info)
        return
    from engine import train, evaluate, restore, references
    if args.command == "train":
        cfg = dict(seed=args.seed, residual=not args.no_skip, micro=args.micro,
                   nodes=5000, inlet_nodes=300, val_every=args.val_every)
        # Keep the default config identical to existing baseline checkpoints.
        if args.lr_schedule != "baseline":
            cfg["lr_schedule"] = args.lr_schedule
        if fixed_schedule:
            cfg["lr_drop_after"] = args.lr_drop_after
        train(data, args.out, cfg, args.epochs, args.device, args.chunk, args.resume)
        return
    if args.cases_csv and args.split == "val":
        parser.error("No validation denominators in v23")
    refs = references(args.cases_csv, data.split(args.split)) if args.cases_csv else None
    model, scale, state = restore(args.checkpoint, data)
    args.out.mkdir(parents=True, exist_ok=False)
    report = evaluate(model.to(args.device), data, scale, args.split, args.device, args.chunk,
                      refs, args.out if args.save_fields else None)
    report.update(info, checkpoint=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  epoch=state["epoch"], cfg=state["cfg"], scale=scale.as_dict(),
                  denominators=hashlib.sha256(args.cases_csv.read_bytes()).hexdigest()
                  if args.cases_csv else None)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf-8")
    print(report["mean"])


if __name__ == "__main__":
    main()
