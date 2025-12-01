import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.tinycnn import TinyCNN

# CIFAR-10 class names
CLASSES = [
    "airplane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def main():
    # 1. device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    # 2. Transform: convert images to PyTorch tensors
    transform = transforms.Compose([transforms.ToTensor(),])

    # 3. Load CIFAR-10 test dataset
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

    # 4. Load previously trained model
    model = TinyCNN().to(device=device)
    model.load_state_dict(torch.load("tinycnn_cifar10.pth", map_location=device))
    model.eval()  # Set model to evaluation mode (disables dropout, batchnorm updates)

    # 5. Evaluate
    correct = 0
    total = 0

    # torch.no_grad(): we don't need gradients during evaluation (saves memory & compute)
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)          # Forward pass
            _, predicted = torch.max(outputs, 1)  # Choose class with highest score
            total += labels.size(0)               # Count total images
            correct += (predicted == labels).sum().item()  # Count correct predictions
    accuracy = correct / total * 100
    print(f"Test Accuracy: {accuracy:.2f}%")

    # Print sample predictions with class names
    with torch.no_grad():
        sample_images, sample_labels = next(iter(test_loader))
        sample_images, sample_labels = sample_images.to(device), sample_labels.to(device)
        outputs = model(sample_images)
        _, predicted = torch.max(outputs, 1)
    print("\nSample predictions:")
    for i in range(5):
        print(f"Image {i+1}: True = {CLASSES[sample_labels[i]]}, Predicted = {CLASSES[predicted[i]]}")



if __name__ == "__main__":
    main()
