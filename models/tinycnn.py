import torch
import torch.nn as nn

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Feature extracter
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, stride=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier head
        self.fc = nn.Linear(32*8*8, 10) # CIFAR-10 has 10 classes

    def forward(self, x):
        x = torch.relu(self.conv1(x))   # (B, 16, 32, 32)
        x = self.pool(x)                # (B, 16, 16, 16)
        x = torch.relu(self.conv2(x))   # (B, 32, 16, 16)
        x = self.pool(x)               # (B, 32, 8, 8)
        x = x.view(x.size(0), -1)       # flatten 
        x = self.fc(x)                  # (B, 10)
        return x
