import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define transformations for CIFAR-10
transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load CIFAR-10 datasets
cifar_train = datasets.CIFAR10('./data', train=True, download=True, transform=transform_cifar)
cifar_test = datasets.CIFAR10('./data', train=False, transform=transform_cifar)

# Deep CNN Architecture for CIFAR-10
class DeepCNN(nn.Module):
    def __init__(self, in_channels, num_classes, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(dropout),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(dropout),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Sequential(
            nn.Linear(256*4*4, 512),  
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def evaluate(model, loader, criterion):
    model.eval()
    correct = 0
    total_loss = 0
    accuracies = []
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            batch_acc = 100. * pred.eq(target).sum().item() / len(pred)
            accuracies.append(batch_acc)
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / len(loader.dataset)
    std_dev = np.std(accuracies)
    
    return avg_loss, accuracy, std_dev

def train(model, train_loader, val_loader, optimizer, criterion, patience=3):
    model.train()
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    for epoch in range(100):
        total_loss = 0
        model.train()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        print(f'Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}')
        
        # Validation check
        model.eval()
        val_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100. * correct / len(val_loader.dataset)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)
        print(f'Validation Loss: {avg_val_loss:.4f}, Accuracy: {val_acc:.2f}%')
        
        # Early stopping check
        if avg_val_loss < best_val_loss - 0.001:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model_cifar.pth')
        else:
            patience_counter += 1
            print(f'Early stopping counter: {patience_counter}/{patience}')
            if patience_counter >= patience:
                print('\nEarly stopping triggered!')
                model.load_state_dict(torch.load('best_model_cifar.pth'))
                break
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.close()

def main():
    # Hyperparameters
    lr = 0.001
    batch_size = 128
    optimizer_type = 'adam'
    
    # Split train into train/val (80/20)
    train_size = int(0.8 * len(cifar_train))
    val_size = len(cifar_train) - train_size
    train_set, val_set = torch.utils.data.random_split(cifar_train, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(cifar_test, batch_size=batch_size, shuffle=False)
    
    # Initialize model, optimizer, and loss function
    model = DeepCNN(3, 10).to(device)  # 3 input channels for CIFAR-10
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # Print model summary
    print(model)
    
    # Train the model
    print("\nStarting training...")
    train(model, train_loader, val_loader, optimizer, criterion, patience=5)
    
    # Evaluate on test set
    test_loss, test_acc, test_std = evaluate(model, test_loader, criterion)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"Accuracy Std: ±{test_std:.2f}%")
    
    # Save the trained model
    torch.save(model.state_dict(), 'cifar10_deepcnn.pth')
    print("Model saved to cifar10_deepcnn.pth")

if __name__ == "__main__":
    main()