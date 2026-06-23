import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Chuẩn hóa theo ImageNet
NORM = transforms.Normalize([0.6810703277587891, 0.6628642082214355, 0.6321644186973572],[0.18447555601596832, 0.18158815801143646, 0.19578976929187775])

def get_dataloaders(train_dir, val_dir, batch_size=32):
    # Augmentation cực mạnh cho ảnh handmade
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(120),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.ToTensor(),
        NORM,
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2))
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        NORM
    ])

    # Khởi tạo Dataset
    train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
    val_ds = datasets.ImageFolder(val_dir, transform=val_transform)

    # Khởi tạo DataLoader
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, train_ds.classes