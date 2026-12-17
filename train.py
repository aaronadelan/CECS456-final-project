import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import get_loaders
from models import make_custom_cnn


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN on FER-2013")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batchnorm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--class_weights", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run_name", type=str, default=None)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_class_weights(train_loader, num_classes, device):
    # inverse-frequency weights: rare classes (disgust) get a larger weight
    subset = train_loader.dataset
    targets = [subset.dataset.targets[i] for i in subset.indices]
    counts = np.bincount(targets, minlength=num_classes)
    weights = len(targets) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer=None):
    # one pass over a DataLoader. Pass an optimizer to train; omit it to evaluate.
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss, total_correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, total_correct / total


def plot_history(history, out_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="train")
    plt.plot(epochs, history["val_loss"], marker="o", label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], marker="o", label="train")
    plt.plot(epochs, history["val_acc"], marker="o", label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print("PyTorch:", torch.__version__)
    print("Using device:", device)
    print(args)

    # output folder for the run
    run_name = args.run_name or (
        f"cnn_bn{int(args.batchnorm)}_aug{int(args.augment)}_cw{int(args.class_weights)}_ep{args.epochs}"
    )
    out_dir = os.path.join("results", run_name)
    os.makedirs(out_dir, exist_ok=True)

    # get data and model
    train_loader, val_loader, _, classes = get_loaders(
        batch_size=args.batch_size, augment=args.augment
    )
    model = make_custom_cnn(num_classes=len(classes), batchnorm=args.batchnorm).to(device)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))

    # loss and optimizer
    if args.class_weights:
        weights = compute_class_weights(train_loader, len(classes), device)
        print("Class weights:", dict(zip(classes, weights.cpu().numpy().round(2))))
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_epoch = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch}/{args.epochs}  "
            f"train loss {train_loss:.4f}  acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f}  acc {val_acc:.4f}"
        )

        # keep the best model according to validation accuracy
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))

    print(f"Best val acc {best_val_acc:.4f} at epoch {best_epoch}")

    # save settings, history, and curves
    config = vars(args) | {
        "run_name": run_name,
        "device": device,
        "classes": classes,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, os.path.join(out_dir, "curves.png"))
    print("Saved results to", out_dir)


if __name__ == "__main__":
    main()