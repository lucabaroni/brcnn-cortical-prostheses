"""Repeat a macaque model-selection trial using the first animal's neuron and image splits."""

import argparse
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["brcnn", "cnn", "energy"])
    parser.add_argument("trial", type=int, choices=range(40), metavar="0–39")
    parser.add_argument("--output", type=Path, default=Path("recomputed/training"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch

    from .macaque_data import prepare
    from .trainer import load_source, train

    with Path(__file__).with_name("macaque_selection.csv").open() as stream:
        row = next(
            row for row in csv.DictReader(stream)
            if row["family"] == args.family and int(row["trial"]) == args.trial
        )
    config = json.loads(row["configuration"])
    source = args.output / "macaque_source"
    if not (source / "data.pt").exists():
        prepare(source, Path(os.environ["MACAQUE_DATA"]))
    destination = args.output / "selection" / args.family / f"trial_{args.trial:02d}"
    torch.cuda.set_device(args.device)
    train(config, load_source(source), destination, args.device)


if __name__ == "__main__":
    main()
