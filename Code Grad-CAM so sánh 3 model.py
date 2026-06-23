import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ====================================
# CONFIG
# ====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

IMAGE_DIR = "so_sanh"

RESNET50_PATH = "resnet50_wastev2.pth"
RESNET18_PATH = "resnet18_wastev2.pth"
CNN_PATH = "cnn_wastev2_best.pth"

NUM_CLASSES = 6

classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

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

# ====================================
# CNN
# ====================================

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

# ====================================
# MODELS
# ====================================

resnet50 = models.resnet50()

resnet50.fc = nn.Sequential(
    nn.Linear(2048,512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512,NUM_CLASSES)
)

resnet50.load_state_dict(
    torch.load(RESNET50_PATH,
               map_location=DEVICE)
)

resnet18 = models.resnet18()

resnet18.fc = nn.Sequential(
    nn.Linear(512,256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256,NUM_CLASSES)
)

resnet18.load_state_dict(
    torch.load(RESNET18_PATH,
               map_location=DEVICE)
)

cnn = SimpleCNN(NUM_CLASSES)

cnn.load_state_dict(
    torch.load(CNN_PATH,
               map_location=DEVICE)
)

resnet50.to(DEVICE).eval()
resnet18.to(DEVICE).eval()
cnn.to(DEVICE).eval()

# ====================================
# TARGET LAYERS
# ====================================

cam50 = GradCAM(
    model=resnet50,
    target_layers=[resnet50.layer4[-1]]
)

cam18 = GradCAM(
    model=resnet18,
    target_layers=[resnet18.layer4[-1]]
)

camcnn = GradCAM(
    model=cnn,
    target_layers=[cnn.features[20]]
)

# ====================================
# TRANSFORM
# ====================================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN,STD)
])

# ====================================
# LOOP IMAGES
# ====================================

files = os.listdir(IMAGE_DIR)

for filename in files:

    path = os.path.join(
        IMAGE_DIR,
        filename
    )

    image = Image.open(path).convert("RGB")

    rgb = np.array(image.resize((224,224)))

    rgb_float = rgb.astype(np.float32)/255

    tensor = transform(image)

    input_tensor = tensor.unsqueeze(0).to(DEVICE)

    # predictions

    pred50 = torch.argmax(
        resnet50(input_tensor),
        dim=1
    ).item()

    pred18 = torch.argmax(
        resnet18(input_tensor),
        dim=1
    ).item()

    predcnn = torch.argmax(
        cnn(input_tensor),
        dim=1
    ).item()

    # heatmaps

    heat50 = cam50(input_tensor)[0]

    heat18 = cam18(input_tensor)[0]

    heatcnn = camcnn(input_tensor)[0]

    vis50 = show_cam_on_image(
        rgb_float,
        heat50,
        use_rgb=True
    )

    vis18 = show_cam_on_image(
        rgb_float,
        heat18,
        use_rgb=True
    )

    viscnn = show_cam_on_image(
        rgb_float,
        heatcnn,
        use_rgb=True
    )

    true_class = filename.split("_")[0]

    plt.figure(figsize=(15,5))

    plt.suptitle(
        f"TRUE: {true_class}",
        fontsize=18
    )

    plt.subplot(1,3,1)
    plt.imshow(vis50)
    plt.title(
        f"ResNet50\nPred: {classes[pred50]}"
    )
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.imshow(vis18)
    plt.title(
        f"ResNet18\nPred: {classes[pred18]}"
    )
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.imshow(viscnn)
    plt.title(
        f"CNN\nPred: {classes[predcnn]}"
    )
    plt.axis("off")

    plt.tight_layout()

    plt.show()