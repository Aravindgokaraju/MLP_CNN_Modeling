from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import numpy as np
import time



# Check for GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define transformations
transform_mnist = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load datasets
mnist_train = datasets.MNIST('./data', train=True, download=True, transform=transform_mnist)
mnist_test = datasets.MNIST('./data', train=False, transform=transform_mnist)

cifar_train = datasets.CIFAR10('./data', train=True, download=True, transform=transform_cifar)
cifar_test = datasets.CIFAR10('./data', train=False, transform=transform_cifar)

