import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define transformations
transform_mnist = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Load datasets
mnist_train = datasets.MNIST('./data', train=True, download=True, transform=transform_mnist)
mnist_test = datasets.MNIST('./data', train=False, transform=transform_mnist)

# Deep CNN Architecture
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
            nn.Linear(256*3*3, 512),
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

def evaluate(model, loader, criterion=None):
    model.eval()
    correct = 0
    total_loss = 0 if criterion else None
    batch_accuracies = []
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            if criterion:
                loss = criterion(output, target)
                total_loss += loss.item()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            batch_acc = 100. * pred.eq(target).sum().item() / len(pred)
            batch_accuracies.append(batch_acc)
    
    accuracy = 100. * correct / len(loader.dataset)
    avg_loss = total_loss / len(loader) if criterion else None
    std_dev = np.std(batch_accuracies)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'std_dev': std_dev
    }

def train(model, train_loader, val_loader, optimizer, criterion, patience=3):
    model.train()
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(100):  # Set large max epochs, early stopping will break first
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
        print(f'Validation Loss: {avg_val_loss:.4f}, Accuracy: {val_acc:.2f}%')
        
        # Early stopping check
        if avg_val_loss < best_val_loss - 0.001:  # min_delta=0.001
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            print(f'Early stopping counter: {patience_counter}/{patience}')
            if patience_counter >= patience:
                print('\nEarly stopping triggered!')
                model.load_state_dict(torch.load('best_model.pth'))
                break

def main():
    # Hyperparameters
    lr = 0.001
    batch_size = 256
    optimizer_type = 'adam'
    model_type = 'deep'
    
    # Split train into train/val (80/20)
    train_size = int(0.8 * len(mnist_train))
    val_size = len(mnist_train) - train_size
    train_set, val_set = torch.utils.data.random_split(mnist_train, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=False)
    
    # Initialize model, optimizer, and loss function
    model = DeepCNN(1, 10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # Train the model
    print("Starting training...")
    train(model, train_loader, val_loader, optimizer, criterion, patience=5)
    
     # Evaluate on test set
    test_metrics = evaluate(model, test_loader, criterion)
    print(f"\nTest Metrics:")
    print(f"- Accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"- Accuracy Std: ±{test_metrics['std_dev']:.2f}%")
    print(f"- Loss: {test_metrics['loss']:.4f}")

if __name__ == "__main__":
    main()