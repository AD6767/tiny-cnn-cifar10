import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.tinycnn import TinyCNN

''' Example:
python train.py
Using device: mps
Epoch 1/5, Loss: 1.5908     # model is guessing randomly among 10 classes
Epoch 2/5, Loss: 1.2720
Epoch 3/5, Loss: 1.1695
Epoch 4/5, Loss: 1.0923
Epoch 5/5, Loss: 1.0296     # small model, no augmentation, only 5 epochs -> totally normal
Model saved as tinycnn_cifar10.pth
'''

def main():
    # 1. device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    # 2. Transforms
    transform = transforms.Compose([transforms.ToTensor(),])    # ToTensor() converts images from [0,255] to [0.0,1.0] and changes shape (H,W,C) → (C,H,W).

    # 3. Dataset
    train_set = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

    # 4. Model, loss, optimizer
    model = TinyCNN().to(device=device) # move model to the device
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. Training loop
    epochs = 5
    for epoch in range(epochs):
        running_loss = 0.0

        # train_loader gives mini batches of data.
        for images, labels in train_loader:
            # shapes: images->(batch_size, 3, 32, 32), labels->(batch_size,)
            images, labels = images.to(device), labels.to(device) # move data to device. Model and data must be on the same device!

            optimizer.zero_grad()   # Gradients accumulate by default. Here we reset them for each batch.
            outputs = model(images) # forward pass. Send images to through CNN and get logits.
            loss = criterion(outputs, labels)   # compute the loss
            loss.backward() # backprop. Computes gradients w.r.t each parameter. Stores gradients inside every parameter.grad.
            optimizer.step()    # Gradient descent step: param = param - learning_rate * param.grad

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

    # 6. Save the model
    torch.save(model.state_dict(), "tinycnn_cifar10.pth")
    print("Model saved as tinycnn_cifar10.pth")


if __name__ == "__main__":
    main()
