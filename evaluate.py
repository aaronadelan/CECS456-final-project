import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import csv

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
    # --runs flag: define which runs of the model to evaluate, or auto-find runs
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

def predict(model, loader, device):
    # returns predictions, true labels, and images in test-set order
    model.eval()
    all_preds, all_labels, all_images = [], [], []
    # no gradients are needed
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            # pick the high scoring class for each image from the 7 logits
            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(labels)
            all_images.append(images)
    # puts per batch results into an array to cover all test images
    return (torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy(),
            torch.cat(all_images),)

# draw confusion matrix as a heatmap and save as PNG
def plot_confusion_matrix(cm, classes, title, out_path):
    # color = fraction of each true class (row), text = count and percent
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)

    # label both axes with emotion names
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    # write raw count and percentage in each cell
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}",
                    ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

# find biggest mistakes in confusion matrix
# returns a list of (true class, predicted class, count, share of the true class)
def top_confusions(cm, classes, k=5):
    # largest off-diagonal cells: (true, predicted, count, share of the true class)
    pairs = []
    for i in range(len(classes)):        # i = true class (row)
        for j in range(len(classes)):    # j = predicted class (column)
            if i != j:                   # skip the diagonal (correct predictions)
                pairs.append((classes[i], classes[j], int(cm[i, j]), cm[i, j] / cm[i].sum()))
    pairs.sort(key=lambda p: p[2], reverse=True)
    return pairs[:k]

# grid of sample predictions
# top row correct, bottom row incorrect, one per emotion
def plot_examples(images, labels, preds, classes, out_path, seed):
    # fixed seed
    rng = np.random.default_rng(seed)
    n = len(classes)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.6))

    for c in range(n):
        # indices of test images of class c that were right or wrong
        correct = np.where((labels == c) & (preds == c))[0]
        wrong = np.where((labels == c) & (preds != c))[0]

        for row, pool, color in ((0, correct, "green"), (1, wrong, "red")):
            ax = axes[row, c]
            ax.axis("off")
            if len(pool) == 0:
                ax.set_title("none", fontsize=8)
                continue
            # pick one random example from the pool
            i = rng.choice(pool)
            # undo Normalize((0.5,), (0.5,)) so the image shows with normal brightness
            img = images[i].squeeze().numpy() * 0.5 + 0.5
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"true: {classes[labels[i]]}\npred: {classes[preds[i]]}",
                    fontsize=8, color=color)

    # row labels on the left
    axes[0, 0].text(-0.2, 0.5, "Correct", transform=axes[0, 0].transAxes,
            rotation=90, va="center", ha="right", fontsize=11)
    axes[1, 0].text(-0.2, 0.5, "Incorrect", transform=axes[1, 0].transAxes,
            rotation=90, va="center", ha="right", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def evaluate_run(run_name, test_loader, classes, device, seed):
    # the folder for the run being evaluated
    run_dir = os.path.join("results", run_name)

    # read the settings this run was trained with
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)

    # rebuild the same architecture, then load the saved best weights
    model = make_custom_cnn(num_classes=len(classes), batchnorm=config["batchnorm"]).to(device)
    state = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()

    print(f"Loaded {run_name} (batchnorm={config['batchnorm']}, "
        f"best epoch {config.get('best_epoch')})")

    preds, labels, images = predict(model, test_loader, device)
    
    # compute test metrics
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, target_names=classes, digits=3)
    # per-class F1 scores in class order
    per_class_f1 = f1_score(labels, preds, average=None, labels=range(len(classes)))

    print(f"\n=== {run_name} ===")
    print(f"Test accuracy: {acc:.4f}   Macro-F1: {macro_f1:.4f}")
    print(report)

    # rows = true class, columns = predicted class
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))

    # find and print common mistakes
    confusions = top_confusions(cm, classes)
    print("Most confused pairs (true -> predicted):")
    for t, p, n, frac in confusions:
        print(f"  {t} -> {p}: {n} images ({frac:.1%} of {t})")

    # save heatmap into the current run's folder
    plot_confusion_matrix(cm, classes, f"Confusion matrix (test): {run_name}",
            os.path.join(run_dir, "confusion_matrix.png"))
    # save the correct/incorrect example grid into current run's folder
    plot_examples(images, labels, preds, classes,
            os.path.join(run_dir, "examples.png"), seed)

    # bundle all metrics into a dictionary
    metrics = {
        "run_name": run_name,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "per_class_f1": dict(zip(classes, per_class_f1.round(4).tolist())),
        "top_confusions": [
            {"true": t, "predicted": p, "count": n, "fraction_of_true_class": round(float(fr), 4)}
            for t, p, n, fr in confusions
        ],
        "best_val_acc": config.get("best_val_acc"),
        "best_epoch": config.get("best_epoch"),
        "settings": {
            "batchnorm": config["batchnorm"],
            "augment": config["augment"],
            "class_weights": config["class_weights"],
            "epochs": config["epochs"],
            "lr": config["lr"],
            "batch_size": config["batch_size"],
            "seed": config["seed"],
        },
    }

    # save metrics, the text report, and the raw confusion matrix in current run's folder
    with open(os.path.join(run_dir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(run_dir, "classification_report.txt"), "w") as f:
        f.write(report)
    np.savetxt(os.path.join(run_dir, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",",
            header=",".join(classes), comments="")

    return metrics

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

    # build one row per run for the comparison table
    rows = []
    for m in all_metrics:
        s = m["settings"]
        rows.append({
            "run": m["run_name"],
            "batchnorm": s["batchnorm"],
            "augment": s["augment"],
            "class_weights": s["class_weights"],
            "epochs": s["epochs"],
            "best_epoch": m["best_epoch"],
            "val_acc": round(m["best_val_acc"], 4) if m["best_val_acc"] is not None else "",
            "test_acc": round(m["test_accuracy"], 4),
            "test_macro_f1": round(m["test_macro_f1"], 4),
        })
    # best macro-F1 first
    rows.sort(key=lambda r: r["test_macro_f1"], reverse=True)

    # save the table as a CSV 
    with open("results/comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # print csv table
    print("\n=== Comparison (same test set) ===")
    header = list(rows[0].keys())
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(str(r[h]) for h in header))
    print("\nSaved results/comparison.csv and per-run files in results/<run>/")


if __name__ == "__main__":
    main()