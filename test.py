import torch
from PIL import Image
from torchvision import transforms
import argparse

from models.tinycnn import TinyCNN

# CIFAR-10 class names
CLASSES = [
    "airplane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def main():
    # 1. Command line argument: path to the image
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()

    # 2. Device
    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps") if torch.backends.mps.is_available() else
        torch.device("cpu")
    )
    print("Using device:", device)

    # 3. Load and preprocess the image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # CIFAR-10 image size
        transforms.ToTensor(),
    ])

    img = Image.open(args.image).convert("RGB")  # Ensure 3 channels
    img = transform(img).unsqueeze(0).to(device) # adds batch dimension (PyTorch models expect (B,C,H,W))

    # 4. Load the trained model
    model = TinyCNN().to(device)
    model.load_state_dict(torch.load("tinycnn_cifar10.pth", map_location=device))
    model.eval()

    # 5. Predict
    with torch.no_grad():
        outputs = model(img)
        _, pred = torch.max(outputs, 1)
    print(f"Predicted class: {CLASSES[pred.item()]}")

if __name__ == "__main__":
    main()
