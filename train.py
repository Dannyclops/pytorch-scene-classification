"""Train the coursework scene classifiers on an ImageFolder dataset."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from models import CustomCNN, CustomResNet


IMAGE_SIZE = 112
CHANNEL_MEAN = (0.485, 0.456, 0.406)
CHANNEL_STD = (0.229, 0.224, 0.225)
MODELS = {"cnn": CustomCNN, "resnet": CustomResNet}


def make_loaders(data_dir, batch_size, seed):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CHANNEL_MEAN, CHANNEL_STD),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize(128),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(CHANNEL_MEAN, CHANNEL_STD),
    ])
    training_images = ImageFolder(data_dir, transform=train_transform)
    evaluation_images = ImageFolder(data_dir, transform=evaluation_transform)
    rng = np.random.default_rng(seed)
    targets = np.asarray(training_images.targets)
    train_indices, validation_indices = [], []
    for label, name in enumerate(training_images.classes):
        indices = rng.permutation(np.flatnonzero(targets == label))
        if len(indices) < 2:
            raise ValueError(f"Class {name!r} needs at least two images for the split.")
        split = min(max(1, round(0.8 * len(indices))), len(indices) - 1)
        train_indices.extend(indices[:split].tolist())
        validation_indices.extend(indices[split:].tolist())

    train = DataLoader(Subset(training_images, train_indices), batch_size=batch_size,
                       shuffle=True, generator=torch.Generator().manual_seed(seed))
    train_eval = DataLoader(Subset(evaluation_images, train_indices), batch_size=batch_size)
    validation = DataLoader(Subset(evaluation_images, validation_indices), batch_size=batch_size)
    return train, train_eval, validation, len(training_images.classes)


def epoch_metrics(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = samples = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            samples += labels.numel()
    return total_loss / samples, correct / samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Dataset directory with one subdirectory per class")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("--epochs and --batch-size must be positive")

    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    train, train_eval, validation, classes = make_loaders(args.data_dir, args.batch_size, args.seed)
    model = MODELS[args.model](num_classes=classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / f"best_{args.model}.pth"
    best = (-1.0, -float("inf"))

    print(f"{classes} classes | {len(train.dataset)} train | {len(validation.dataset)} validation")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    for epoch in range(1, args.epochs + 1):
        epoch_metrics(model, train, criterion, device, optimizer)
        train_loss, train_accuracy = epoch_metrics(model, train_eval, criterion, device)
        val_loss, val_accuracy = epoch_metrics(model, validation, criterion, device)
        print(f"Epoch {epoch:02d} | train {train_loss:.4f} / {train_accuracy:.2%}"
              f" | validation {val_loss:.4f} / {val_accuracy:.2%}")
        score = (val_accuracy, -val_loss)
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint)
    print(f"Best validation accuracy: {best[0]:.2%} | checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
