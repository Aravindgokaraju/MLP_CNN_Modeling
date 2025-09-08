from datetime import datetime
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.amp import GradScaler, autocast
from torchvision import datasets, transforms
from sklearn.model_selection import KFold
import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
%matplotlib inline


class ExperimentLogger:
    def __init__(self):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_filename = f"mlp_experiment_{self.timestamp}.log"
        self.pdf_filename = f"mlp_experiment_{self.timestamp}.pdf"
        self.pdf_pages = PdfPages(self.pdf_filename)
        
        # Set up text logging
        self.terminal = sys.stdout
        self.log_file = open(self.log_filename, "a", buffering=1)
        
    def write(self, message):
        """Handle text output"""
        self.terminal.write(message)
        self.log_file.write(message)
        
    def flush(self):
        """Required for file handler"""
        self.terminal.flush()
        self.log_file.flush()
        
    def save_plot(self, fig=None):
        """Save matplotlib figures to PDF"""
        if fig is None:
            fig = plt.gcf()
        self.pdf_pages.savefig(fig)
        plt.close(fig)
        
    def close(self):
        """Clean up resources"""
        self.log_file.close()
        self.pdf_pages.close()
        sys.stdout = self.terminal

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Data transformations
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

# Optimized MLP Model
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.5):
        super(MLP, self).__init__()
        layers = []
        sizes = [input_size] + hidden_sizes
        
        for i in range(len(sizes)-1):
            layers.append(nn.Linear(sizes[i], sizes[i+1]))
            layers.append(nn.BatchNorm1d(sizes[i+1]))  # Added for stability
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
        
        layers.append(nn.Linear(sizes[-1], output_size))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)

# Live plotting function

def live_plot(train_losses, val_losses, train_accs, val_accs, logger, dataset_name=None, config=None, 
              optimizer_name=None, learning_rate=None, batch_size=None, epochs=None, fold=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss curve
    ax1.plot(train_losses, label='Train')
    ax1.plot(val_losses, label='Validation')
    ax1.set_title('Loss Curve')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Plot accuracy curve
    ax2.plot(train_accs, label='Train')
    ax2.plot(val_accs, label='Validation')
    ax2.set_title('Accuracy Curve') 
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    # Add experiment details as a multi-line suptitle
    if dataset_name and config:
        fold_text = f", Fold {fold}" if fold is not None else ""
        batch_text = f", Batch Size: {batch_size}" if batch_size is not None else ""
        suptitle_text = f"\n\n\n\nDataset: {dataset_name}{fold_text}\nModel: {config}\nOptimizer: {optimizer_name}, LR: {learning_rate}{batch_text} Epochs: {len(train_losses)}/{epochs}"
        plt.suptitle(suptitle_text, fontsize=12, y=1.08)
        plt.tight_layout(rect=[0, 0, 1, 0.9])  # Reserve top 10% for the title

        
        
        # Add best accuracy annotation
        best_val_acc = max(val_accs)
        best_epoch = val_accs.index(best_val_acc) + 1
        ax2.annotate(f'Best: {best_val_acc:.2f}% (Epoch {best_epoch})',
                    xy=(best_epoch-1, best_val_acc),
                    xytext=(best_epoch-1, best_val_acc+5),
                    arrowprops=dict(facecolor='black', shrink=0.05))
    
    # Adjust layout to make room for the detailed suptitle
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    logger.save_plot(fig)
    plt.show()


# Optimized training function

def train_model(model, train_loader, val_loader, optimizer, criterion, epochs, logger, dataset_name=None, 
               config=None, optimizer_name=None, learning_rate=None, batch_size=None, fold=None):    
    if SANITY_CHECK:
        epochs = min(3, epochs)  # Run max 3 epochs for sanity check
        print("⚠️ SANITY CHECK: Reduced to 3 epochs max")

    scaler = GradScaler('cuda', enabled=device.type == 'cuda')
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    
    # Early stopping parameters
    best_val_acc = 0
    patience = 3
    patience_counter = 0
    best_model_weights = None
    
      # NEW: Print training header
    print("\n" + "▁"*50)
    print(f"🚀 Training Started:")
    print(f"  Model Depth: {len(list(model.children()))} layers")
    print(f"  Optimizer: {optimizer.__class__.__name__}")
    print(f"  Initial LR: {optimizer.param_groups[0]['lr']:.0e}")
    print("▁"*50 + "\n")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        # Training phase with mixed precision
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)  # Faster zero_grad
            
            with autocast(device_type='cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            correct_train += predicted.eq(targets).sum().item()
            total_train += targets.size(0)
        
        train_loss /= len(train_loader)
        train_acc = 100. * correct_train / total_train
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                correct_val += predicted.eq(targets).sum().item()
                total_val += targets.size(0)
        
        val_loss /= len(val_loader)
        val_acc = 100. * correct_val / total_val
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Update learning rate        
        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss  # NEW: Track corresponding loss
            patience_counter = 0
            # Save best model weights (in memory)
            best_model_weights = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                model.load_state_dict(best_model_weights)  # Restore best weights
                final_train_loss = train_losses[-1]
                final_train_acc = train_accs[-1]
                print("\n" + "▔"*50)
                print(f"🏁 Training Complete:")
                print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
                print(f"  Corresponding Val Loss: {best_val_loss:.4f}")
                print(f"  Final Train Accuracy: {final_train_acc:.2f}%")
                print(f"  Final Train Loss: {final_train_loss:.4f}")
                print(f"  Final LR: {optimizer.param_groups[0]['lr']:.2e}")
                print("▔"*50 + "\n")
                break
        
        # Print stats and update plot
        print(f'Epoch {epoch+1}/{epochs}: '
              f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | '
              f'Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | '
              f'LR: {optimizer.param_groups[0]["lr"]:.2e}')
        
    live_plot(train_losses, val_losses, train_accs, val_accs, logger, dataset_name, config, optimizer_name, learning_rate, batch_size, epochs, fold)
    
    return best_val_acc  # Return the best validation accuracy achieved

# Optimized DataLoader
def get_loaders(dataset, batch_size=128, k_folds=3):
    kfold = KFold(n_splits=k_folds, shuffle=True)
    loaders = []
     # SANITY CHECK: Use only 1% of data
    if SANITY_CHECK:
        subset_indices = np.random.choice(len(dataset), len(dataset)//100, replace=False)
        dataset = Subset(dataset, subset_indices)
        print(f"⚠️ SANITY CHECK MODE: Using {len(dataset)} samples")
    for train_idx, val_idx in kfold.split(dataset):
        train_loader = DataLoader(
            Subset(dataset, train_idx),
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,        # Parallel data loading
            pin_memory=True,      # Faster transfers to GPU
            persistent_workers=True  # Maintain workers between epochs
        )
        
        val_loader = DataLoader(
            Subset(dataset, val_idx),
            batch_size=batch_size*2,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        loaders.append((train_loader, val_loader))
    
    return loaders

# Main experiment function

# Modified run_experiment function
def run_experiment(dataset, input_size, output_size, configs, learning_rates, optimizers, batch_sizes, epochs=10, logger=None):
    results = []
    
    print("\n" + "="*80)
    print(f"STARTING EXPERIMENT | Dataset: {'MNIST' if dataset == mnist_train else 'CIFAR-10'}")
    print("="*80 + "\n")
    
    for config in configs:
        for lr in learning_rates:
            for opt_name in optimizers:
                for batch_size in batch_sizes:  # Add new loop for batch sizes
                    # Pre-training header
                    print("\n" + "-"*60)
                    print(f"⚙️ CONFIGURATION:")
                    print(f"  Model Depth: {len(config)} layers ({config})")
                    print(f"  Optimizer: {opt_name}")
                    print(f"  Learning Rate: {lr}")
                    print(f"  Batch Size: {batch_size}")  # Add batch size to logging
                    print(f"  Epochs: {epochs}")
                    print("-"*60 + "\n")

                    loaders = get_loaders(dataset, batch_size=batch_size)  # Pass batch size parameter
                    fold_accuracies = []
                    fold_losses = []
                
                    for fold, (train_loader, val_loader) in enumerate(loaders):
                        model = MLP(input_size, config, output_size).to(device)
                        
                        # Optimizer selection
                        if opt_name == 'AdamW':
                            optimizer = optim.AdamW(model.parameters(), lr=lr, fused=True)
                        else:  # SGD
                            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
                        
                        criterion = nn.CrossEntropyLoss()
                        
                        start_time = time.time()
                        val_acc = train_model(
                            model, 
                            train_loader, 
                            val_loader, 
                            optimizer, 
                            criterion, 
                            epochs,
                            logger,
                            {'MNIST' if dataset == mnist_train else 'CIFAR-10'},
                            "Medium",
                            opt_name,
                            lr,
                            batch_size,
                            fold
                            )
                        fold_time = time.time() - start_time
                        
                        # Store fold results
                        results.append({
                            'Architecture': str(config),
                            'Depth': len(config),
                            'Learning Rate': lr,
                            'Batch Size': batch_size,
                            'Optimizer': opt_name,
                            'Fold': fold+1,
                            'Accuracy': val_acc,
                            'Time (s)': fold_time
                        })
                        fold_accuracies.append(val_acc)
                        
                        print(f"\nFold {fold+1} completed in {fold_time:.1f}s")
                        print(f"  → Validation Accuracy: {val_acc:.2f}%")
                    
                    # Post-configuration summary
                    avg_acc = np.mean(fold_accuracies)
                    print("\n" + "★"*60)
                    print(f"BEST RESULTS FOR THIS CONFIGURATION:")
                    print(f"  Model Depth: {len(config)} layers ({config})")
                    print(f"  Optimizer: {opt_name}")
                    print(f"  Learning Rate: {lr}")
                    print(f"  Batch Size: {batch_size}")  # Add to summary
                    print(f"  Avg. Validation Accuracy: {avg_acc:.2f}%")
                    print("★"*60 + "\n")
        
    return pd.DataFrame(results)


SANITY_CHECK = True
# Run experiments
if __name__ == "__main__":
    logger = ExperimentLogger()
    sys.stdout = logger
    torch.backends.cudnn.benchmark = True  # Enable cuDNN auto-tuner
    try:
    
        hidden_configs = [
            #[128],                          # Shallow
            [512, 256, 128],                # Medium
            #[512, 512, 256, 128, 64]       # Deep
        ]
        
        learning_rates = [0.001, 0.0001]  # Add more if needed
        optimizers_to_test = ['AdamW', 'SGD']  # Will test both
        batch_sizes = [128, 256]  # Add two batch sizes to test


        print("Running MNIST experiments...")
        mnist_results = run_experiment(
            mnist_train, 
            input_size=28*28, 
            output_size=10, 
            configs=hidden_configs,
            learning_rates=learning_rates,
            optimizers=optimizers_to_test,
            batch_sizes=batch_sizes,
            epochs=10,
            logger=logger
        )
        
        print("\nRunning CIFAR-10 experiments...")
        cifar_results = run_experiment(
            cifar_train,
            input_size=3*32*32,
            output_size=10,
            configs=hidden_configs,
            learning_rates=learning_rates,
            optimizers=optimizers_to_test,
            batch_sizes=batch_sizes,
            epochs=10,
            logger=logger,
            
        )
    finally:
        # This ensures the PDF is properly closed even if exceptions occur
        logger.close()
        mnist_results.to_csv('mlp_mnist_results.csv', index=False)
        cifar_results.to_csv('mlp_cifar_results.csv', index=False)
