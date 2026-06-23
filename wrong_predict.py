import os
import shutil
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets

# ==========================================
# 1. CẤU HÌNH
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "resnet50_co_phai_la_wastev2.pth"
TEST_DIR = "data/sharpness 3.5"

# nơi lưu ảnh predict sai
WRONG_DIR = "wrong_predictions_sharpness 3.5 test1"

MY_MEAN = [0.6810703277587891, 0.6628642082214355, 0.6321644186973572]
MY_STD = [0.18447555601596832, 0.18158815801143646, 0.19578976929187775]

# ==========================================
# 2. LOAD MODEL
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
# 3. DATASET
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

# lấy path ảnh gốc
image_paths = dataset.samples

# ==========================================
# 4. TẠO THƯ MỤC SAVE
# ==========================================

os.makedirs(WRONG_DIR, exist_ok=True)

# ==========================================
# 5. QUÉT ẢNH SAI
# ==========================================

print("Đang kiểm tra ảnh predict sai...")

wrong_count = 0

with torch.no_grad():

    for idx, (img_tensor, label) in enumerate(loader):

        img_gpu = img_tensor.to(DEVICE)

        output = model(img_gpu)

        pred = torch.argmax(output, dim=1).item()

        true_label = label.item()

        # ==================================
        # NẾU PREDICT SAI
        # ==================================

        if pred != true_label:

            wrong_count += 1

            # path ảnh gốc
            original_path = image_paths[idx][0]

            # tên file
            file_name = os.path.basename(original_path)

            # class thật
            true_class = class_names[true_label]

            # class predict sai
            pred_class = class_names[pred]

            # tạo folder:
            # wrong_predictions/glass_pred_plastic/
            save_folder = os.path.join(
                WRONG_DIR,
                f"{true_class}_pred_{pred_class}"
            )

            os.makedirs(save_folder, exist_ok=True)

            # copy ảnh sang folder sai
            save_path = os.path.join(save_folder, file_name)

            shutil.copy(original_path, save_path)

            print(f"Sai: {file_name}")
            print(f"True : {true_class}")
            print(f"Pred : {pred_class}")
            print("-" * 30)

# ==========================================
# 6. KẾT QUẢ
# ==========================================

print(f"\nTổng số ảnh predict sai: {wrong_count}")
print(f"Ảnh đã lưu tại: {WRONG_DIR}")