import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =====================================================
# CONFIG
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

TRAIN_DIR = "data/data_train"
VAL_DIR = "data/data_validate"

BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 6

# =====================================================
# NORMALIZE
# =====================================================

NORM = transforms.Normalize(
    [0.6810703277587891,
     0.6628642082214355,
     0.6321644186973572],

    [0.18447555601596832,
     0.18158815801143646,
     0.19578976929187775]
)

# =====================================================
# AUGMENTATION
# =====================================================

train_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.RandomResizedCrop(
        224,
        scale=(0.4, 1.0)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomVerticalFlip(),

    transforms.RandomRotation(120),

    transforms.RandomPerspective(
        distortion_scale=0.2,
        p=0.5
    ),

    transforms.ColorJitter(
        0.4,
        0.4,
        0.4,
        0.1
    ),

    transforms.ToTensor(),

    NORM,

    transforms.RandomErasing(
        p=0.3,
        scale=(0.02, 0.2)
    )
])

val_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    NORM
])

# =====================================================
# DATALOADER
# =====================================================

def get_dataloaders():

    train_ds = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    val_ds = datasets.ImageFolder(
        VAL_DIR,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, val_loader, train_ds.classes

# =====================================================
# BUILD MODEL
# =====================================================

def build_model():

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze toàn bộ
    for param in model.parameters():
        param.requires_grad = False

    # Fine-tune layer4
    for param in model.layer4.parameters():
        param.requires_grad = True

    # FC mới
    in_features = model.fc.in_features

    model.fc = nn.Sequential(

        nn.Linear(in_features, 256),

        nn.ReLU(),

        nn.Dropout(0.3),

        nn.Linear(256, NUM_CLASSES)
    )

    # Train FC
    for param in model.fc.parameters():
        param.requires_grad = True

    return model.to(DEVICE)

# =====================================================
# TRAIN
# =====================================================

def train():

    train_loader, val_loader, class_names = get_dataloaders()

    print("Cac lop nhan dien:", class_names)

    model = build_model()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.0001
    )

    best_acc = 0

    print("\n--- Bat dau huan luyen ---")

    for epoch in range(EPOCHS):

        # TRAIN
        model.train()

        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            _, predicted = torch.max(
                outputs,
                1
            )

            train_total += labels.size(0)

            train_correct += (
                predicted == labels
            ).sum().item()

        # VALIDATION
        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                _, predicted = torch.max(
                    outputs,
                    1
                )

                val_total += labels.size(0)

                val_correct += (
                    predicted == labels
                ).sum().item()

        acc_train = 100 * train_correct / train_total
        acc_val = 100 * val_correct / val_total

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Acc: {acc_train:.2f}% | "
            f"Val Acc: {acc_val:.2f}%"
        )

        if acc_val > best_acc:

            best_acc = acc_val

            torch.save(
                model.state_dict(),
                "resnet18_wastev2.pth"
            )

            print("Best model saved.")

    print(
        f"\nBest Validation Accuracy: "
        f"{best_acc:.2f}%"
    )

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    train()