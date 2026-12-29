import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from models import MODELS


ROOT = Path(__file__).resolve().parents[1]


def train(net, dataloader, optimizer, epochs):

    net.train()
    criterion = nn.CrossEntropyLoss()
    device = next(net.parameters()).device

    history = []
    start = time.perf_counter()

    for epoch in range(epochs):

        running_loss = 0.0
        correct = 0
        total = 0

        for data in dataloader:

            inputs = data["image"].to(device)
            labels = data["label"].to(device)

            # Reset gradients from the previous batch
            optimizer.zero_grad()

            # Forward pass and weight update
            outputs = net(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            # Keep track of training performance
            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        accuracy = correct / total
        elapsed_time = time.perf_counter() - start

        history.append({
            "epoch": epoch + 1,
            "split": "train",
            "loss": epoch_loss,
            "accuracy": accuracy,
            "elapsed_time_s": elapsed_time
        })

        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"Loss = {epoch_loss:.4f}, "
            f"Accuracy = {accuracy:.2%}"
        )

    elapsed_time = time.perf_counter() - start

    print("Finished Training")
    print(f"Training time: {elapsed_time:.2f} seconds")

    return history


def save_results(net, history, run_name, config):

    results_dir = ROOT / "results"
    checkpoints_dir = ROOT / "checkpoints"

    results_dir.mkdir(exist_ok=True)
    checkpoints_dir.mkdir(exist_ok=True)

    csv_path = results_dir / f"{run_name}.csv"
    checkpoint_path = checkpoints_dir / f"{run_name}.pth"

    # Store the experiment settings alongside the training metrics
    for row in history:
        row.update(config)

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)

    # Save the learned weights for later evaluation
    torch.save(net.state_dict(), checkpoint_path)

    print(f"Results saved to {csv_path}")
    print(f"Model saved to {checkpoint_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=MODELS.keys()
    )

    parser.add_argument("--run", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("The number of epochs must be positive.")

    model_name = args.model
    run_name = args.run or model_name

    # Avoid accidentally replacing a previous experiment
    csv_path = ROOT / "results" / f"{run_name}.csv"
    checkpoint_path = ROOT / "checkpoints" / f"{run_name}.pth"

    if not args.overwrite:
        if csv_path.exists() or checkpoint_path.exists():
            parser.error(
                "This experiment already exists. "
                "Choose another run name or use --overwrite."
            )

    from data_loader import trainloader

    torch.manual_seed(args.seed)

    # Use a GPU if available, otherwise train on the CPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    net = MODELS[model_name]().to(device)

    optimizer = optim.SGD(
        net.parameters(),
        lr=args.lr,
        momentum=args.momentum
    )

    config = {
        "model": model_name,
        "seed": args.seed,
        "lr": args.lr,
        "momentum": args.momentum,
        "batch_size": trainloader.batch_size,
        "parameters": sum(p.numel() for p in net.parameters()),
        "device": str(device)
    }

    print(f"Training {model_name} on {device}")

    history = train(
        net, trainloader, optimizer, args.epochs
    )

    save_results(net, history, run_name, config)


if __name__ == "__main__":
    main()