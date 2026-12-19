
"""Model training entry points."""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=20,
    learning_rate=0.001,
    save_path="models/baseline_cnn.pth"
):

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("Training or validation DataLoader is empty.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []

    best_val_accuracy = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())

    # Training loop
    for epoch in range(num_epochs):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_accuracy = 100 * correct / total

        # Validation
        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item()

                predictions = torch.argmax(outputs, dim=1)

                val_total += labels.size(0)
                val_correct += (predictions == labels).sum().item()

        epoch_val_loss = val_running_loss / len(val_loader)
        epoch_val_accuracy = 100 * val_correct / val_total

        # Store metrics
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_accuracy)

        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {epoch_train_loss:.4f} "
            f"Train Accuracy: {epoch_train_accuracy:.2f}% "
            f"Val Loss: {epoch_val_loss:.4f} "
            f"Val Accuracy: {epoch_val_accuracy:.2f}%"
        )

        # Save best model based on validation accuracy
        if epoch_val_accuracy > best_val_accuracy:

            best_val_accuracy = epoch_val_accuracy

            best_model_weights = copy.deepcopy(model.state_dict())

            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

            torch.save(best_model_weights, save_path)

            print("Best model saved successfully!")

    # Restore best model
    model.load_state_dict(best_model_weights)

    print(f"\nBest Validation Accuracy: {best_val_accuracy:.2f}%")

    # Create directory for graphs
    os.makedirs("results/graphs", exist_ok=True)

    epochs = range(1, num_epochs + 1)

    # Training and Validation Accuracy Graph
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, train_accuracies, label="Training Accuracy")
    plt.plot(epochs, val_accuracies, label="Validation Accuracy")

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Baseline CNN - Training and Validation Accuracy")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/graphs/baseline_accuracy.png",
        dpi=300
    )

    plt.close()

    # Training and Validation Loss Graph
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Baseline CNN - Training and Validation Loss")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/graphs/baseline_loss.png",
        dpi=300
    )

    plt.close()

    print("\nTraining and validation graphs saved successfully!")

    print("Accuracy graph: results/graphs/baseline_accuracy.png")
    print("Loss graph: results/graphs/baseline_loss.png")

    return (
        model,
        train_losses,
        train_accuracies,
        val_losses,
        val_accuracies
    )
