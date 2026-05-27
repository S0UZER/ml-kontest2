import argparse
import os
import random

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DogDataset(Dataset):
    def __init__(self, df, folder, transform=None, has_target=True):
        self.df = df.reset_index(drop=True)
        self.folder = folder
        self.transform = transform
        self.has_target = has_target

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = os.path.join(self.folder, row["id"] + ".jpg")
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        if self.has_target:
            return image, int(row["target"])

        return image, row["id"]


def build_transforms(augmentation="basic", image_size=224):
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if augmentation == "none":
        train_steps = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    elif augmentation == "strong":
        train_steps = [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random"),
        ]
    else:
        train_steps = [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]

    train_transform = transforms.Compose(train_steps)

    valid_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return train_transform, valid_transform


def build_model(architecture, num_classes, dropout=0.0, freeze_backbone=False):
    if architecture == "resnet18":
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except AttributeError:
            model = models.resnet18(pretrained=True)
    elif architecture == "resnet50":
        try:
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        except AttributeError:
            model = models.resnet50(pretrained=True)
    elif architecture == "mobilenet_v3_large":
        try:
            model = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
            )
        except AttributeError:
            model = models.mobilenet_v3_large(pretrained=True)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if architecture in {"resnet18", "resnet50"}:
        in_features = model.fc.in_features
        if dropout > 0:
            model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            model.fc = nn.Linear(in_features, num_classes)
    elif architecture == "mobilenet_v3_large":
        model.classifier[2] = nn.Dropout(p=dropout)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    return model


def train_epoch(model, loader, criterion, optimizer, device, grad_clip=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predicted = outputs.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="valid", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def predict_test(model, test_loader, classes, device, tta_hflip=False):
    model.eval()
    rows = []

    with torch.no_grad():
        for images, image_ids in tqdm(test_loader, desc="predict"):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            if tta_hflip:
                flipped_outputs = model(torch.flip(images, dims=[3]))
                flipped_probabilities = torch.softmax(flipped_outputs, dim=1)
                probabilities = (probabilities + flipped_probabilities) / 2
            probabilities = probabilities.cpu().numpy()

            for image_id, probs in zip(image_ids, probabilities):
                row = {"id": image_id}
                row.update({class_name: prob for class_name, prob in zip(classes, probs)})
                rows.append(row)

    return pd.DataFrame(rows, columns=["id"] + list(classes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=".")
    parser.add_argument(
        "--model",
        choices=["resnet18", "mobilenet_v3_large", "resnet50"],
        default="resnet18",
    )
    parser.add_argument(
        "--augmentation",
        choices=["none", "basic", "strong"],
        default="basic",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--tta-hflip", action="store_true")
    parser.add_argument("--checkpoint", default="resnet18_dogs.pt")
    parser.add_argument("--submission", default="submission.csv")
    parser.add_argument("--history", default="training_history.csv")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(
        f"model: {args.model} | augmentation: {args.augmentation} | "
        f"dropout: {args.dropout} | scheduler: {args.scheduler}"
    )

    labels = pd.read_csv(os.path.join(args.data_dir, "labels.csv"))
    encoder = LabelEncoder()
    labels["target"] = encoder.fit_transform(labels["breed"])
    classes = encoder.classes_

    train_transform, valid_transform = build_transforms(args.augmentation)

    train_df, valid_df = train_test_split(
        labels,
        test_size=args.valid_size,
        random_state=args.seed,
        stratify=labels["target"],
    )

    train_folder = os.path.join(args.data_dir, "train")
    train_dataset = DogDataset(train_df, train_folder, train_transform, has_target=True)
    valid_dataset = DogDataset(valid_df, train_folder, valid_transform, has_target=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(
        architecture=args.model,
        num_classes=len(classes),
        dropout=args.dropout,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    if args.predict_only:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        valid_criterion = nn.CrossEntropyLoss()
        trainable_params = filter(lambda parameter: parameter.requires_grad, model.parameters())
        optimizer = optim.Adam(trainable_params, lr=args.lr)
        scheduler = (
            optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.3, patience=1
            )
            if args.scheduler
            else None
        )

        best_valid_loss = float("inf")
        history = []

        for epoch in range(args.epochs):
            train_loss, train_acc = train_epoch(
                model,
                train_loader,
                train_criterion,
                optimizer,
                device,
                grad_clip=args.grad_clip,
            )
            valid_loss, valid_acc = evaluate(
                model, valid_loader, valid_criterion, device
            )
            current_lr = optimizer.param_groups[0]["lr"]
            history.append(
                {
                    "epoch": epoch + 1,
                    "model": args.model,
                    "augmentation": args.augmentation,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "valid_loss": valid_loss,
                    "valid_acc": valid_acc,
                    "lr": current_lr,
                }
            )
            pd.DataFrame(history).to_csv(args.history, index=False)

            print(
                f"epoch {epoch + 1}/{args.epochs} | "
                f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
                f"valid loss {valid_loss:.4f}, acc {valid_acc:.4f} | "
                f"lr {current_lr:.6g}"
            )

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                torch.save(model.state_dict(), args.checkpoint)
                print(f"saved checkpoint: {args.checkpoint}")

            if scheduler is not None:
                scheduler.step(valid_loss)

        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    sample_submission = pd.read_csv(
        os.path.join(args.data_dir, "sample_submission.csv")
    )
    test_df = sample_submission[["id"]].copy()
    test_dataset = DogDataset(
        test_df,
        os.path.join(args.data_dir, "test"),
        valid_transform,
        has_target=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    submission = predict_test(
        model, test_loader, classes, device, tta_hflip=args.tta_hflip
    )
    submission = submission[sample_submission.columns]
    submission.to_csv(args.submission, index=False)
    print(f"saved submission: {args.submission}")


if __name__ == "__main__":
    main()
