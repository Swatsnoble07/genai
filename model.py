import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Load pretrained CNN (ResNet18)
class DeepfakeDetector:
    def __init__(self):
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image).unsqueeze(0)

        with torch.no_grad():
            output = self.model(image)
            prob = torch.softmax(output, dim=1)

        fake_prob = prob[0][1].item()

        if fake_prob > 0.5:
            return "FAKE", fake_prob
        else:
            return "REAL", 1 - fake_prob