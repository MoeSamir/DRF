import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from torchvision.models import resnet50, efficientnet_b3, googlenet
import torch.nn.functional as F

from .model_definition import BaseModel   

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 8

def build_effnet_b3():
    backbone = efficientnet_b3(weights=None)
    return BaseModel(backbone, NUM_CLASSES)

def build_resnet50():
    backbone = resnet50(weights=None)
    return BaseModel(backbone, NUM_CLASSES)

def build_googlenet():
    backbone = googlenet(weights=None, aux_logits=False)
    return BaseModel(backbone, NUM_CLASSES)

# Load models

EffNet = build_effnet_b3().to(device)
ResNet = build_resnet50().to(device)
GoogLeNet = build_googlenet().to(device)

EffNet.load_state_dict(torch.load("ModelBackend/models/weights/EffNetB3_best.pth", map_location=device))
ResNet.load_state_dict(torch.load("ModelBackend/models/weights/ResNet50_best.pth", map_location=device))
GoogLeNet.load_state_dict(torch.load("ModelBackend/models/weights/googlenet_best.pth", map_location=device))

EffNet.eval()
ResNet.eval()
GoogLeNet.eval()

models = [EffNet, ResNet, GoogLeNet]

# Transforms (match training)

transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# Prediction functions

def ensemble_predict(input_tensor):
    outputs = []
    for model in models:
        outputs.append(model(input_tensor))
    avg_logits = torch.mean(torch.stack(outputs), dim=0)
    probs = F.softmax(avg_logits, dim=1)
    confidence, predicted_class = torch.max(probs, dim=1)
    return {
        "class_id": predicted_class.item(),
        "confidence": confidence.item()
    }

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = []
        for model in models:
            outputs.append(model(input_tensor))

        avg_logits = torch.mean(torch.stack(outputs), dim=0)

        probs = torch.softmax(avg_logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)

    return predicted_class.item(), confidence.item()

