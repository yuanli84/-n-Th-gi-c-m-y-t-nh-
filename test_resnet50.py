import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import random
from torchvision import models, datasets, transforms

# =========================
# 1. CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "resnet50_co_phai_la_wastev2.pth"
TEST_DIR = "data/sharpness 3.5"

NUM_CLASSES = 6

MY_MEAN = [0.6810703277587891, 0.6628642082214355, 0.6321644186973572]
MY_STD = [0.18447555601596832, 0.18158815801143646, 0.19578976929187775]

# =========================
# 2. TRANSFORM
# =========================
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MY_MEAN, MY_STD)
])


test_data = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

test_loader = torch.utils.data.DataLoader(
    test_data,
    batch_size=32,
    shuffle=True
)

classes = test_data.classes

print("Classes:", classes)

# =========================
# 4. BUILD MODEL
# =========================
model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

in_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Linear(in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, NUM_CLASSES)
)

model = model.to(DEVICE)

# =========================
# 5. LOAD WEIGHTS
# =========================
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

# nếu file save kiểu checkpoint
if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")

# =========================
# 6. TEST
# =========================
correct = 0
total = 0

show_imgs = []

with torch.no_grad():

    for imgs, labels in test_loader:

        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(imgs)

        _, preds = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (preds == labels).sum().item()

        # lưu vài ảnh để hiển thị
        if len(show_imgs) < 6:

            for i in range(len(imgs)):

                if len(show_imgs) < 6:

                    show_imgs.append((
                        imgs[i].cpu(),
                        labels[i].cpu(),
                        preds[i].cpu()
                    ))

# =========================
# 7. ACCURACY
# =========================
acc = 100 * correct / total

print(f"\n>>> TEST ACCURACY: {acc:.2f}%")

# =========================
# 8. SHOW IMAGES
# =========================
plt.figure(figsize=(15, 10))

# lấy 1 ảnh random của mỗi class
for class_idx, class_name in enumerate(classes):

    # tìm toàn bộ ảnh thuộc class đó
    indices = []

    for i in range(len(test_data.samples)):

        path, label = test_data.samples[i]

        if label == class_idx:
            indices.append(i)

    # chọn random 1 ảnh
    random_idx = random.choice(indices)

    # lấy ảnh
    img_tensor, true_label = test_data[random_idx]

    # predict
    with torch.no_grad():

        output = model(
            img_tensor.unsqueeze(0).to(DEVICE)
        )

        pred_label = torch.argmax(output, dim=1).item()

    # convert tensor -> image
    img = img_tensor.permute(1, 2, 0).numpy()

    img = (
        img * np.array(MY_STD)
        + np.array(MY_MEAN)
    )

    img = np.clip(img, 0, 1)

    # plot
    plt.subplot(2, 3, class_idx + 1)

    plt.imshow(img)

    color = "green" if true_label == pred_label else "red"

    plt.title(
        f"True: {classes[true_label]}\nPred: {classes[pred_label]}",
        color=color
    )

    plt.axis("off")
plt.tight_layout()
plt.show()