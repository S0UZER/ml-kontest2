import argparse
import os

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


def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    valid_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return train_transform, valid_transform


def build_model(num_classes, freeze_backbone=False):
    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    except AttributeError:
        model = models.resnet18(pretrained=True)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_epoch(model, loader, criterion, optimizer, device):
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


def predict_test(model, test_loader, classes, device):
    model.eval()
    rows = []

    with torch.no_grad():
        for images, image_ids in tqdm(test_loader, desc="predict"):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()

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
    parser.add_argument("--checkpoint", default="resnet18_dogs.pt")
    parser.add_argument("--submission", default="submission.csv")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    labels = pd.read_csv("labels.csv")
    encoder = LabelEncoder()
    labels["target"] = encoder.fit_transform(labels["breed"])
    classes = encoder.classes_

    train_transform, valid_transform = build_transforms()

    train_df, valid_df = train_test_split(
        labels,
        test_size=args.valid_size,
        random_state=42,
        stratify=labels["target"],
    )

    train_dataset = DogDataset(train_df, "train", train_transform, has_target=True)
    valid_dataset = DogDataset(valid_df, "train", valid_transform, has_target=True)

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
        num_classes=len(classes),
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    if args.predict_only:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.lr)

        best_valid_loss = float("inf")

        for epoch in range(args.epochs):
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            valid_loss, valid_acc = evaluate(model, valid_loader, criterion, device)

            print(
                f"epoch {epoch + 1}/{args.epochs} | "
                f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
                f"valid loss {valid_loss:.4f}, acc {valid_acc:.4f}"
            )

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                torch.save(model.state_dict(), args.checkpoint)
                print(f"saved checkpoint: {args.checkpoint}")

        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    sample_submission = pd.read_csv("sample_submission.csv")
    test_df = sample_submission[["id"]].copy()
    test_dataset = DogDataset(test_df, "test", valid_transform, has_target=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    submission = predict_test(model, test_loader, classes, device)
    submission = submission[sample_submission.columns]
    submission.to_csv(args.submission, index=False)
    print(f"saved submission: {args.submission}")


if __name__ == "__main__":
    main()
