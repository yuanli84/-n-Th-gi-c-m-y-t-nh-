import os
import torch

from torchvision import datasets
from torchvision import transforms

from torch.utils.data import DataLoader

# ==========================================
# TÍNH MEAN VÀ STD
# ==========================================
def get_mean_and_std(dataset_path):

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = datasets.ImageFolder(
        root=dataset_path,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    print(f"Dataset size: {len(dataset)} images")
    print("Dang tinh Mean va Std...")

    mean = 0.
    std = 0.
    total_images = 0

    with torch.no_grad():

        for images, _ in loader:

            batch_size = images.size(0)

            # shape:
            # [B, C, H, W]
            images = images.view(
                batch_size,
                images.size(1),
                -1
            )

            mean += images.mean(2).sum(0)

            std += images.std(2).sum(0)

            total_images += batch_size

    mean /= total_images
    std /= total_images

    return mean, std

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":

    path_to_train = "data/data_train"

    if os.path.exists(path_to_train):

        mean, std = get_mean_and_std(path_to_train)

        print("\n========== RESULT ==========")

        print("Mean:")
        print(mean.tolist())

        print("\nStd:")
        print(std.tolist())

        print("============================")

        print("\nCopy vao transforms.Normalize(mean, std)")

    else:
        print("Khong tim thay folder:", path_to_train)