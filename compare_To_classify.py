import os
import shutil

import torch
import torch.nn as nn

from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

# =====================================================
# CONFIG
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

TEST_DIR = "data/sharpness 3.5"

RESNET50_PATH = "resnet50_wastev2.pth"
RESNET18_PATH = "resnet18_wastev2.pth"
CNN_PATH = "cnn_wastev2_best.pth"

SAVE_DIR = "so_sanh"

NUM_CLASSES = 6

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
# DATASET
# =====================================================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)

class_names = dataset.classes
image_paths = dataset.samples

# =====================================================
# CNN
# =====================================================

class SimpleCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3,32,3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,3,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128,256,3,padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(256,512,3,padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Dropout2d(0.3)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(512,256),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256,num_classes)
        )

    def forward(self,x):

        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)

        return x

# =====================================================
# RESNET50
# =====================================================

def build_resnet50():

    model = models.resnet50()

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(in_features,512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512,NUM_CLASSES)
    )

    return model

# =====================================================
# RESNET18
# =====================================================

def build_resnet18():

    model = models.resnet18()

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(in_features,256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256,NUM_CLASSES)
    )

    return model

# =====================================================
# LOAD MODEL
# =====================================================

resnet50 = build_resnet50()
resnet18 = build_resnet18()
cnn = SimpleCNN(NUM_CLASSES)

resnet50.load_state_dict(
    torch.load(RESNET50_PATH, map_location=DEVICE)
)

resnet18.load_state_dict(
    torch.load(RESNET18_PATH, map_location=DEVICE)
)

cnn.load_state_dict(
    torch.load(CNN_PATH, map_location=DEVICE)
)

resnet50 = resnet50.to(DEVICE).eval()
resnet18 = resnet18.to(DEVICE).eval()
cnn = cnn.to(DEVICE).eval()

# =====================================================
# SAVE
# =====================================================

os.makedirs(SAVE_DIR, exist_ok=True)

saved_classes = set()

# =====================================================
# SEARCH
# =====================================================

with torch.no_grad():

    for idx, (image, label) in enumerate(loader):

        true_label = label.item()

        class_name = class_names[true_label]

        if class_name in saved_classes:
            continue

        image_gpu = image.to(DEVICE)

        pred50 = torch.argmax(
            resnet50(image_gpu),
            dim=1
        ).item()

        pred18 = torch.argmax(
            resnet18(image_gpu),
            dim=1
        ).item()

        predcnn = torch.argmax(
            cnn(image_gpu),
            dim=1
        ).item()

        if (
            pred50 == true_label and
            pred18 != true_label and
            predcnn != true_label
        ):

            src = image_paths[idx][0]

            filename = (
                f"{class_name}_"
                f"R50_{class_names[pred50]}_"
                f"R18_{class_names[pred18]}_"
                f"CNN_{class_names[predcnn]}"
                ".jpg"
            )

            shutil.copy(
                src,
                os.path.join(
                    SAVE_DIR,
                    filename
                )
            )

            saved_classes.add(class_name)

            print(
                f"{class_name}: saved"
            )

        if len(saved_classes) == NUM_CLASSES:
            break

print("\nDone.")
print("Saved classes:", saved_classes)