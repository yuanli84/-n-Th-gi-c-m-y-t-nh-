import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import models, transforms, datasets
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# 1. CẤU HÌNH
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "resnet50_waste.pth"
TEST_DIR = "data/data_test_handmade"

MY_MEAN = [0.6810703277587891, 0.6628642082214355, 0.6321644186973572]
MY_STD = [0.18447555601596832, 0.18158815801143646, 0.19578976929187775]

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
model.load_state_dict(state_dict["model_state_dict"] if "model_state_dict" in state_dict else state_dict)
model = model.to(DEVICE).eval()

# 2. CHUẨN BỊ DATA
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MY_MEAN, std=MY_STD)
])

dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
class_names = dataset.classes

# ==========================================
# 3. CHẠY DỰ ĐOÁN VÀ THỐNG KÊ
# ==========================================
y_true = []
y_pred = []
wrong_images = [] 

print("--- Đang quét tập test ---")
with torch.no_grad():
    for img_tensor, label in loader:
        img_gpu = img_tensor.to(DEVICE)
        output = model(img_gpu)
        pred = torch.argmax(output, dim=1).item()
        
        y_true.append(label.item())
        y_pred.append(pred)
        
        if pred != label.item():
            wrong_images.append((img_tensor[0], label.item(), pred))

# ==========================================
# 4. IN BẢO CÁO PRECISION & RECALL (Yêu cầu mới)
# ==========================================
print("\n" + "="*30)
print("BÁO CÁO CHỈ SỐ (PRECISION, RECALL, F1)")
print("="*30)
# Cái này sẽ in ra bảng cực đẹp cho báo cáo Buổi 5
print(classification_report(y_true, y_pred, target_names=class_names))

# ==========================================
# 5. VẼ CONFUSION MATRIX
# ==========================================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Reds')
plt.title('Ma trận nhầm lẫn (Confusion Matrix)')
plt.ylabel('Nhãn thật')
plt.xlabel('Dự đoán')
plt.show()

# ==========================================
# 6. SOI GRAD-CAM ẢNH SAI
# ==========================================
if len(wrong_images) > 0:
    num_to_show = min(len(wrong_images), 6)
    plt.figure(figsize=(15, 10))
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    for i in range(num_to_show):
        img_tensor, true_idx, pred_idx = wrong_images[i]
        input_batch = img_tensor.unsqueeze(0).to(DEVICE)
        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = cam(input_tensor=input_batch, targets=targets)[0, :]
        
        img_orig = img_tensor.permute(1, 2, 0).numpy()
        img_orig = np.clip(img_orig * MY_STD + MY_MEAN, 0, 1)
        visualization = show_cam_on_image(img_orig, grayscale_cam, use_rgb=True)

        plt.subplot(2, 3, i + 1)
        plt.imshow(visualization)
        plt.title(f"Thật: {class_names[true_idx]}\nĐoán SAI: {class_names[pred_idx]}", color="red")
        plt.axis('off')
    plt.tight_layout()
    plt.show()