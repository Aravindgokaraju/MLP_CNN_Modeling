import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import KFold
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set device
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

# CNN Architectures
class BaselineCNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64*7*7 if in_channels == 1 else 64*8*8, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv1(x)))
        x = self.pool(nn.functional.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = nn.functional.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class EnhancedCNN(nn.Module):
    def __init__(self, in_channels, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(64*7*7 if in_channels == 1 else 64*8*8, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(nn.functional.relu(self.bn1(self.conv1(x))))
        x = self.dropout(x)
        x = self.pool(nn.functional.relu(self.bn2(self.conv2(x))))
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = nn.functional.relu(self.bn3(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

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
            nn.Linear(256*3*3 if in_channels == 1 else 256*4*4, 512),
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

def validate_batch_size(dataset_size, proposed_batch_size):
    """Ensure batch size is valid for the dataset"""
    batch_size = int(proposed_batch_size)
    if batch_size <= 0:
        batch_size = 32  # Default fallback
    return min(batch_size, dataset_size)

# Training and evaluation functions
def train(model, loader, optimizer, criterion, val_loader=None, patience=3, min_delta=0.001):
    model.train()
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(100):  # Set large max epochs, early stopping will break first
        total_loss = 0
        model.train()
        
        for batch_idx, (data, target) in enumerate(loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.4f}')
        
        avg_train_loss = total_loss / len(loader)
        print(f'Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}')
        
        # Validation check
        if val_loader:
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
            if avg_val_loss < best_val_loss - min_delta:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                print(f'Early stopping counter: {patience_counter}/{patience}')
                if patience_counter >= patience:
                    print('\nEarly stopping triggered!')
                    print('Final Validation Metrics:')
                    print(f'- Loss: {avg_val_loss:.4f}')
                    print(f'- Accuracy: {val_acc:.2f}%')
                    print('Model Parameters at Early Stopping:')
                    # Load best model
                    model.load_state_dict(torch.load('best_model.pth'))
                    break
        else:
            # If no validation loader, just run for fixed epochs
            if epoch == 99:  # Reached max epochs
                print('Reached maximum epochs')


def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
    return 100. * correct / len(loader.dataset)

# Experiment setup
# Modified experiment function
def run_experiment(dataset, in_channels, model_type, lr=0.001, batch_size=128, 
                  optimizer_type='adam', momentum=0.9, patience=3,weight_decay=1e-4):
    kfold = KFold(n_splits=3, shuffle=True)
    results = []

    print("\n" + "="*50)
    print("EXPERIMENT CONFIGURATION")
    print("="*50)
    print(f"Model Type: {model_type}")
    print(f"Optimizer: {optimizer_type.upper()}")
    if optimizer_type.lower() == 'sgd':
        print(f"- Momentum: {momentum}")
    print(f"Learning Rate: {lr}")
    print(f"Batch Size: {batch_size}")
    print(f"Early Stopping Patience: {patience}")
    print("="*50 + "\n")
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        print(f"\nFold {fold+1}/3")
        train_subsampler = Subset(dataset, train_idx)
        val_subsampler = Subset(dataset, val_idx)
        
        # Validate batch sizes
        train_batch_size = validate_batch_size(len(train_subsampler), batch_size)
        val_batch_size = validate_batch_size(len(val_subsampler), batch_size)
        
        train_loader = DataLoader(train_subsampler, batch_size=train_batch_size, shuffle=True)
        val_loader = DataLoader(val_subsampler, batch_size=val_batch_size)
        
        if model_type == 'baseline':
            model = BaselineCNN(in_channels, 10).to(device)
        elif model_type == 'enhanced':
            model = EnhancedCNN(in_channels, 10).to(device)
        else:
            model = DeepCNN(in_channels, 10).to(device)
            
        if optimizer_type.lower() == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay) 
            
        criterion = nn.CrossEntropyLoss()
        torch.cuda.empty_cache()
        
        # Train with early stopping
        train(model, train_loader, optimizer, criterion, val_loader, patience)
        
        val_acc = evaluate(model, val_loader)
        results.append(val_acc)
        mean_acc = np.mean(results)
        std_acc = np.std(results)
        print("\n" + "="*50)
        print("EXPERIMENT SUMMARY")
        print("="*50)
        print(f"Model Type: {model_type}")
        print(f"Optimizer: {optimizer_type.upper()}")
        if optimizer_type.lower() == 'sgd':
            print(f"- Momentum: {momentum}")
        print(f"Learning Rate: {lr}")
        print(f"Batch Size: {batch_size}")
        print(f"\nMean Validation Accuracy: {mean_acc:.2f}%")
        print(f"Standard Deviation: {std_acc:.2f}%")
        print("="*50 + "\n")
    return mean_acc, std_acc


def quick_test():
    # Use larger subset (e.g., 5000 samples)
    small_mnist = Subset(mnist_train, range(5000))
    # Split into train/val
    train_size = int(0.8 * len(small_mnist))
    val_size = len(small_mnist) - train_size
    train_set, val_set = torch.utils.data.random_split(small_mnist, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32)
    
    model = BaselineCNN(1, 10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # Added regularization
    criterion = nn.CrossEntropyLoss()
    
    # Train with validation
    train(model, train_loader, optimizer, criterion, val_loader, patience=3)
    
    # Evaluate on both train and val for comparison
    train_acc = evaluate(model, train_loader)
    val_acc = evaluate(model, val_loader)
    print(f"Train accuracy: {train_acc:.2f}%")
    print(f"Validation accuracy: {val_acc:.2f}%")
    return val_acc > 50  # Check validation accuracy

def main():
    if not quick_test():
            raise ValueError("Model failed basic sanity check!")
    # Run experiments
    # Hyperparameter search space
    # learning_rates = [0.001, 0.0005, 0.0001]
    # batch_sizes = [64, 128, 256]
    # optimizers = ['adam', 'sgd']
    # models = ['baseline', 'enhanced', 'deep']

    # Replace your current hyperparameters with these smaller sets
    learning_rates = [0.001,0.0001]  # Test just one learning rate initially
    batch_sizes = [128,256]       # Test one moderate batch size
    optimizers = ['adam','sgd']     # Start with Adam only
    models = ['enhanced']     # Test simplest model first

    # Full experiment with hyperparameter tuning
    results = []



    for model_type in models:
        for lr in learning_rates:
            for batch_size in batch_sizes:
                for optimizer in optimizers:
                    # MNIST
                    mean_acc, std_acc = run_experiment(
                        mnist_train, 1, model_type, 
                        lr=lr, batch_size=batch_size,
                        optimizer_type=optimizer
                    )
                    results.append({
                        'Dataset': 'MNIST',
                        'Model': model_type,
                        'Optimizer': optimizer.upper(),
                        'Learning Rate': lr,
                        'Batch Size': batch_size,
                        'Accuracy': f"{mean_acc:.2f} ± {std_acc:.2f}"
                    })
                    
                    # CIFAR-10
                    mean_acc, std_acc = run_experiment(
                        cifar_train, 3, model_type, 
                        lr=lr, batch_size=batch_size,
                        optimizer_type=optimizer,
                        patience=5
                    )
                    results.append({
                        'Dataset': 'CIFAR-10',
                        'Model': model_type,
                        'Optimizer': optimizer.upper(),
                        'Learning Rate': lr,
                        'Batch Size': batch_size,
                        'Accuracy': f"{mean_acc:.2f} ± {std_acc:.2f}"
                    })

    # Display results
    results_df = pd.DataFrame(results)
    print("\nHyperparameter Tuning Results:")
    print(results_df.sort_values(['Dataset', 'Accuracy'], ascending=[True, False]))

    # Find best configuration for each dataset
    best_mnist = results_df[results_df['Dataset'] == 'MNIST'].iloc[0]
    best_cifar = results_df[results_df['Dataset'] == 'CIFAR-10'].iloc[0]

    print("\nBest Configurations:")
    print(f"MNIST: {best_mnist['Model']} with {best_mnist['Optimizer']} (lr={best_mnist['Learning Rate']}, bs={best_mnist['Batch Size']}) - {best_mnist['Accuracy']}")
    print(f"CIFAR-10: {best_cifar['Model']} with {best_cifar['Optimizer']} (lr={best_cifar['Learning Rate']}, bs={best_cifar['Batch Size']}) - {best_cifar['Accuracy']}")

    # Final evaluation function with SGD support
    def final_evaluation(dataset, test_set, in_channels, model_type, 
                        optimizer_type='adam', lr=0.001, batch_size=128, patience=3,momentum=0.9,weight_decay=1e-4):
        # Ensure batch_size doesn't exceed dataset size
        batch_size = validate_batch_size(len(dataset), batch_size)
        test_batch_size = validate_batch_size(len(test_set), batch_size)
        
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        val_batch_size = validate_batch_size(len(val_set), batch_size)
        
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=val_batch_size)
        test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False)
           
        # Initialize model
        if model_type == 'baseline':
            model = BaselineCNN(in_channels, 10).to(device)
        elif model_type == 'enhanced':
            model = EnhancedCNN(in_channels, 10).to(device)
        else:
            model = DeepCNN(in_channels, 10).to(device)
        
        # Initialize optimizer
        if optimizer_type.lower() == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)  # Added weight decay

        
        criterion = nn.CrossEntropyLoss()
        torch.cuda.empty_cache()
        
        # Train with early stopping on VALIDATION set
        train(model, train_loader, optimizer, criterion, val_loader, patience)
        
        # Final evaluation on TEST set (unseen during training)
        test_acc = evaluate(model, test_loader)
        print(f"\nFinal Test Accuracy: {test_acc:.2f}%")
        
        return test_acc
    # Evaluate best configurations on test set
    print("\nTest Set Performance:")
    mnist_acc = final_evaluation(
        mnist_train, mnist_test, 1,
        model_type=best_mnist['Model'].lower(),
        optimizer_type=best_mnist['Optimizer'],
        lr=best_mnist['Learning Rate'],
        batch_size=best_mnist['Batch Size'],
        patience = 5
    )

    cifar_acc = final_evaluation(
        cifar_train, cifar_test, 3,
        model_type=best_cifar['Model'].lower(),
        optimizer_type=best_cifar['Optimizer'],
        lr=best_cifar['Learning Rate'],
        batch_size=best_cifar['Batch Size']
    )

    print(f"MNIST Test Accuracy: {mnist_acc:.2f}%")
    print(f"CIFAR-10 Test Accuracy: {cifar_acc:.2f}%")

if __name__ == "__main__":
    main()