
"""Dataset loading and preparation helpers for FER2013."""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def load_datasets(dataset_path, batch_size=64):
    """
    Load FER2013 training and testing datasets.

    Training data is split into 80% training and 20% validation.
    The test dataset remains separate.
    """

    # Dataset paths
    train_path = os.path.join(dataset_path, "train", "train")
    test_path = os.path.join(dataset_path, "test", "test")

    # Check dataset directories
    if not os.path.isdir(train_path):
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    if not os.path.isdir(test_path):
        raise FileNotFoundError(
            f"Testing dataset not found: {test_path}"
        )

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Load training dataset
    full_train_dataset = datasets.ImageFolder(
        root=train_path,
        transform=transform
    )

    # Load testing dataset
    test_dataset = datasets.ImageFolder(
        root=test_path,
        transform=transform
    )

    # Check class consistency
    if full_train_dataset.classes != test_dataset.classes:
        raise ValueError(
            "Training and testing class names or class order do not match."
        )

    # Split training dataset into 80% training and 20% validation
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size

    split_generator = torch.Generator().manual_seed(42)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=split_generator
    )

    # Reproducible training DataLoader shuffling
    train_generator = torch.Generator().manual_seed(42)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print("Dataset loaded successfully!")
    print(f"Classes: {full_train_dataset.classes}")
    print(f"Total training images: {len(full_train_dataset)}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Testing images: {len(test_dataset)}")

    return (
        train_loader,
        val_loader,
        test_loader,
        full_train_dataset.classes
    )
