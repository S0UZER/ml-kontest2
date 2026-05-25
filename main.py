import os
import pandas as pd
from PIL import Image
from sklearn.preprocessing import LabelEncoder

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


# читаем метки
labels = pd.read_csv("labels.csv")

# переводим названия пород в числа
enc = LabelEncoder()
labels["target"] = enc.fit_transform(labels["breed"])


# класс датасета
class DogDataset(Dataset):
    def __init__(self, df, folder, transform=None):
        self.df = df
        self.folder = folder
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        img_id = self.df.iloc[i]["id"]
        y = self.df.iloc[i]["target"]

        path = os.path.join(
            self.folder,
            img_id + ".jpg"
        )

        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, y


# преобразования
tr = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])


# датасет
ds = DogDataset(
    labels,
    "train",
    tr
)

loader = DataLoader(
    ds,
    batch_size=32,
    shuffle=True
)


# готовая сеть
model = models.resnet18(pretrained=True)

# меняем последний слой
model.fc = torch.nn.Linear(
    model.fc.in_features,
    120
)

loss_fn = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# обучение
for epoch in range(3):

    total = 0

    for x,y in loader:

        pred = model(x)

        loss = loss_fn(pred,y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total += loss.item()

    print(
        "epoch:",
        epoch+1,
        "loss:",
        total
    )