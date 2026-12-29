import argparse
import csv
from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from models import MODELS
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]


def evaluate(net, dataloader):

    net.eval()
    criterion = nn.CrossEntropyLoss()
    device = next(net.parameters()).device

    correct = 0
    total = 0
    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_scores = []

    with torch.no_grad():
        for data in dataloader:

            inputs = data["image"].to(device)
            labels = data["label"].to(device)

            outputs = net(inputs)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)
            scores = torch.softmax(outputs, dim=1)[:, 0]

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_scores.extend(scores.cpu().tolist())

            running_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    metrics = {
        "loss": running_loss / total,
        "accuracy": correct / total,
        "precision": precision_score(
            all_labels, all_predictions, pos_label=0,
            zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions, pos_label=0,
            zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions, pos_label=0,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            [int(label == 0) for label in all_labels],
            all_scores
        ) if len(set(all_labels)) == 2 else None
    }

    cm = confusion_matrix(
        all_labels, all_predictions, labels=[0, 1]
    )

    return metrics, cm


def save_results(metrics, cm, run_name):

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    csv_path = results_dir / f"{run_name}.csv"

    fieldnames = [
        "epoch", "split", "loss", "accuracy",
        "precision", "recall", "f1", "roc_auc"
    ]

    rows = []

    # Load previous training results
    if csv_path.exists():
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)

            # Preserve any additional training columns
            fieldnames = list(dict.fromkeys(
                fieldnames + reader.fieldnames
            ))

            rows = [
                row for row in reader
                if row.get("split") != "test"
            ]

    for row in rows:
        row["split"] = row.get("split") or "train"

    # Add evaluation results
    rows.append({
        "epoch": rows[-1]["epoch"] if rows else "",
        "split": "test",
        **metrics
    })

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["FAKE", "REAL"]
    )

    display.plot(cmap="Blues")
    plt.title(f"{run_name} - Confusion Matrix")
    plt.savefig(results_dir / f"{run_name}_confusion.png")
    plt.show()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=MODELS.keys()
    )

    parser.add_argument("--run", default=None)

    args = parser.parse_args()

    model_name = args.model
    run_name = args.run or model_name

    from data_loader import testloader

    # Load the trained network
    net = MODELS[model_name]()

    checkpoint_path = ROOT / "checkpoints" / f"{run_name}.pth"

    net.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu",
                   weights_only=True)
    )

    # Evaluate
    metrics, cm = evaluate(net, testloader)

    # Print metrics
    for name, value in metrics.items():
        if value is None:
            print(f"{name}: N/A")
        else:
            print(f"{name}: {value:.4f}")

    # Save results
    save_results(metrics, cm, run_name)


if __name__ == "__main__":
    main()