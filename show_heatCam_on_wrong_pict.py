import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchvision import models, transforms, datasets
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ==========================================
# 1. CONFIG
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "resnet50_waste.pth"
TEST_DIR = "data/data_test_handmade"

MY_MEAN = [0.6810703277587891, 0.6628642082214355, 0.6321644186973572]
MY_STD = [0.18447555601596832, 0.18158815801143646, 0.19578976929187775]

# ==========================================
# 2. BUILD MODEL
# ==========================================
def build_model():
    model = models.resnet50()

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 6)
    )

    return model


model = build_model()

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

model.load_state_dict(
    state_dict["model_state_dict"]
    if "model_state_dict" in state_dict
    else state_dict
)

model = model.to(DEVICE)
model.eval()

# ==========================================
# 3. DATA
# ==========================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MY_MEAN, std=MY_STD)
])

dataset = datasets.ImageFolder(TEST_DIR, transform=transform)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)

class_names = dataset.classes

print("Classes:", class_names)

# ==========================================
# 4. CHỈ LẤY ẢNH SAI TRONG CLASS PLASTIC
# ==========================================
wrong_plastic_images = []

plastic_idx = class_names.index("plastic")

print("\n--- Đang quét ảnh plastic bị predict sai ---")

with torch.no_grad():

    for idx, (img_tensor, label) in enumerate(loader):

        img_gpu = img_tensor.to(DEVICE)

        output = model(img_gpu)

        pred = torch.argmax(output, dim=1).item()

        true_label = label.item()

        # Chỉ lấy ảnh thuộc class plastic nhưng đoán sai
        if true_label == plastic_idx and pred != plastic_idx:

            image_path = dataset.samples[idx][0]

            wrong_plastic_images.append(
                (
                    img_tensor[0],
                    true_label,
                    pred,
                    image_path
                )
            )

print(f"\nSố ảnh plastic bị đoán sai: {len(wrong_plastic_images)}")

# ==========================================
# 5. GRAD-CAM
# ==========================================
target_layers = [model.layer4[-1]]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

# ==========================================
# 6. SHOW TẤT CẢ ẢNH SAI + MODEL ĐANG NHÌN ĐÂU
# ==========================================
for i, (img_tensor, true_idx, pred_idx, image_path) in enumerate(wrong_plastic_images):

    input_batch = img_tensor.unsqueeze(0).to(DEVICE)

    targets = [ClassifierOutputTarget(pred_idx)]

    grayscale_cam = cam(
        input_tensor=input_batch,
        targets=targets
    )[0, :]

    # Denormalize ảnh
    img_orig = img_tensor.permute(1, 2, 0).numpy()

    img_orig = img_orig * np.array(MY_STD) + np.array(MY_MEAN)

    img_orig = np.clip(img_orig, 0, 1)

    # Overlay heatmap
    visualization = show_cam_on_image(
        img_orig,
        grayscale_cam,
        use_rgb=True
    )

    # ======================================
    # HIỂN THỊ
    # ======================================
    plt.figure(figsize=(10, 5))

    # Ảnh gốc
    plt.subplot(1, 2, 1)
    plt.imshow(img_orig)
    plt.title("Ảnh gốc")
    plt.axis("off")

    # Grad-CAM
    plt.subplot(1, 2, 2)
    plt.imshow(visualization)

    plt.title(
        f"True: {class_names[true_idx]}\n"
        f"Pred: {class_names[pred_idx]}",
        color="red"
    )

    plt.axis("off")

    # In path ảnh
    print("\n==============================")
    print(f"Ảnh: {os.path.basename(image_path)}")
    print(f"True : {class_names[true_idx]}")
    print(f"Pred : {class_names[pred_idx]}")
    print("==============================")

    plt.tight_layout()
    plt.show()