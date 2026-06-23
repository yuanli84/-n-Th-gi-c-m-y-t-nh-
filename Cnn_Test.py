import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =====================================================
# CONFIG
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TEST_DIR = "data/data_test_handmade"

NUM_CLASSES = 6
BATCH_SIZE = 32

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
# TEST TRANSFORM
# =====================================================

test_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=MEAN,
        std=STD
    )
])

# =====================================================
# TEST DATASET
# =====================================================

test_ds = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# =====================================================
# CNN MODEL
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
# LOAD MODEL
# =====================================================

model = SimpleCNN(NUM_CLASSES)

model.load_state_dict(
    torch.load(
        "cnn_wastev2_best.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

# =====================================================
# TEST
# =====================================================

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

accuracy = 100 * correct / total

print("\n==============================")
print(f"Test Accuracy = {accuracy:.2f}%")
print("==============================")