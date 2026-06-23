import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from aug import get_dataloaders

# 1. Cấu hình
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_DIR = "data/data_train"
VAL_DIR = "data/data_validate"
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 6

# 2. Hàm tạo mô hình
def build_model():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)


    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True


    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, NUM_CLASSES)
    )
    return model.to(DEVICE)

def train():
    train_loader, val_loader, class_names = get_dataloaders(TRAIN_DIR, VAL_DIR, BATCH_SIZE)
    print("Cac lop nhận diện:", class_names)

    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)

    print("\n--- Bat dau huan luyen ---")
    
    for epoch in range(EPOCHS):
        # --- TRAIN ---
        model.train()
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        acc_train = 100 * train_correct / train_total
        acc_val = 100 * val_correct / val_total
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Acc: {acc_train:.2f}% | Val Acc: {acc_val:.2f}%")

    torch.save(model.state_dict(), "resnet50_wastev2.pth")

if __name__ == "__main__":
    train()