
"""Model evaluation helpers."""

import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(model, test_loader, class_names=None, num_classes=7):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    correct = 0
    total = 0

    confusion_matrix = torch.zeros(
        num_classes, num_classes, dtype=torch.int64
    )

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

            for true_label, predicted_label in zip(labels, predictions):
                confusion_matrix[true_label.item(), predicted_label.item()] += 1

    if total == 0:
        raise ValueError("Test DataLoader is empty.")

    accuracy = 100 * correct / total

    precision = (
        confusion_matrix.diag().float()
        / confusion_matrix.sum(dim=0).clamp(min=1)
    )

    recall = (
        confusion_matrix.diag().float()
        / confusion_matrix.sum(dim=1).clamp(min=1)
    )

    macro_precision = precision.mean().item()
    macro_recall = recall.mean().item()

    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")

    # Save confusion matrix
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    os.makedirs("results/confusion_matrix", exist_ok=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        confusion_matrix.numpy(),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Baseline CNN - Confusion Matrix")
    plt.tight_layout()

    save_path = "results/confusion_matrix/baseline_confusion_matrix.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Confusion matrix saved to: {save_path}")

    return accuracy, macro_precision, macro_recall, confusion_matrix
