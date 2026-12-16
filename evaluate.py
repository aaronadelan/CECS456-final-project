import argparse

import json
import os

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from data import get_loaders
from models import make_custom_cnn
from train import get_device, set_seed

# define command line options
def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained runs on the FER-2013 test set")
    # --runs flag: define which runs of the model to evaulate, or auto-find runs
    parser.add_argument(
        "--runs", nargs="*", default=None,
        help="run folder names under results/ (default: every run that has best_model.pt)",
    )
    # --seed flag sets the seed in the command line
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()

# returns list of subfolders that are runs of the model
def find_runs():
    runs = []
    # scan results to find completed trained runs of a model
    for name in sorted(os.listdir("results")):
        folder = os.path.join("results", name)
        if os.path.isfile(os.path.join(folder, "best_model.pt")) and \
           os.path.isfile(os.path.join(folder, "config.json")):
            runs.append(name)
    return runs

def evaluate_run(run_name, test_loader, classes, device, seed):
    pass

def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print("Using device:", device)

    runs = args.runs if args.runs else find_runs()
    if not runs:
        raise SystemExit("No runs found in results/. Run train.py first.")
    print("Evaluating runs:", runs)

    # same test set for every run, so the comparison is fair
    _, _, test_loader, classes = get_loaders(batch_size=256)
    print("Test images:", len(test_loader.dataset))

    all_metrics = [evaluate_run(r, test_loader, classes, device, args.seed) for r in runs]


if __name__ == "__main__":
    main()