import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =====================================================
# CONFIG
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TRAIN_DIR = "data/data_train"
VAL_DIR = "data/data_validate"

BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 6
LEARNING_RATE = 1e-4

# =====================================================
# CUSTOM NORMALIZE
# =====================================================

MEAN = [
    0.6810703277587891,
    0.6628642082214355,
    0.6321644186973572
]

STD = [
    0.18447555601596832,
    0.18158815801143646,
    0.19578976929187775
]

# =====================================================
# DATALOADER + AUGMENTATION
# =====================================================

def get_dataloaders(train_dir, val_dir, batch_size):

    train_transform = transforms.Compose([

        transforms.Resize((256, 256)),

        transforms.RandomResizedCrop(
            224,
            scale=(0.5, 1.0)
        ),

        transforms.RandomHorizontalFlip(),

        transforms.RandomVerticalFlip(p=0.3),

        transforms.RandomRotation(30),

        transforms.RandomPerspective(
            distortion_scale=0.2,
            p=0.3
        ),

        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.05
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        ),

        transforms.RandomErasing(
            p=0.3,
            scale=(0.02, 0.15)
        )
    ])

    val_transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])

    train_ds = datasets.ImageFolder(
        train_dir,
        transform=train_transform
    )

    val_ds = datasets.ImageFolder(
        val_dir,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, train_ds.classes

# =====================================================
# IMPROVED CNN
# =====================================================

class SimpleCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Dropout2d(0.3)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(512, 256),

            nn.ReLU(inplace=True),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.avgpool(x)

        x = self.classifier(x)

        return x

# =====================================================
# BUILD MODEL
# =====================================================

def build_model():

    model = SimpleCNN(NUM_CLASSES)

    return model.to(DEVICE)

# =====================================================
# TRAIN
# =====================================================

def train():

    train_loader, val_loader, class_names = get_dataloaders(
        TRAIN_DIR,
        VAL_DIR,
        BATCH_SIZE
    )

    print("Classes:", class_names)

    model = build_model()

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    print("Device:", DEVICE)

    best_val_acc = 0

    patience = 5

    patience_counter = 0

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0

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

            train_loss += loss.item()

            _, predicted = torch.max(
                outputs,
                1
            )

            train_total += labels.size(0)

            train_correct += (
                predicted == labels
            ).sum().item()

        train_acc = 100 * train_correct / train_total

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

        val_acc = 100 * val_correct / val_total

        scheduler.step(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | "
            f"Loss: {train_loss/len(train_loader):.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                "cnn_wastev2_best.pth"
            )

            patience_counter = 0

            print(
                f"Best model saved! "
                f"Val Acc = {val_acc:.2f}%"
            )

        else:

            patience_counter += 1

            if patience_counter >= patience:

                print("\nEarly stopping triggered!")
                break

    print(
        f"\nTraining completed. "
        f"Best Val Acc = {best_val_acc:.2f}%"
    )

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    train()