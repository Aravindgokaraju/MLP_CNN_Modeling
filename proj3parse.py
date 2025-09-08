import re
import matplotlib.pyplot as plt
import numpy as np

def extract_fold_data(text):
    """Extract validation metrics from all folds."""
    # Find all validation metrics
    metrics_pattern = r"Epoch (\d+) - Train Loss: [\d\.]+\nValidation Loss: ([\d\.]+), Accuracy: ([\d\.]+)%"
    
    # Find all fold headers with their positions
    fold_pattern = r"Fold (\d+)/(\d+)"
    fold_headers = [(m.start(), int(m.group(1)), int(m.group(2))) for m in re.finditer(fold_pattern, text)]
    
    if not fold_headers:
        return []
    
    # Find all metrics with their positions
    metric_positions = [(m.start(), int(m.group(1)), float(m.group(2)), float(m.group(3))) 
                        for m in re.finditer(metrics_pattern, text)]
    
    # Organize metrics by fold
    fold_data = {}
    for pos, epoch, val_loss, val_acc in metric_positions:
        # Find which fold this metric belongs to
        fold_idx = 0
        while fold_idx + 1 < len(fold_headers) and pos > fold_headers[fold_idx + 1][0]:
            fold_idx += 1
        
        _, fold_num, total_folds = fold_headers[fold_idx]
        fold_key = (fold_num, total_folds)
        
        if fold_key not in fold_data:
            fold_data[fold_key] = {
                'fold_number': fold_num,
                'total_folds': total_folds,
                'epochs': [],
                'val_loss': [],
                'val_acc': []
            }
        
        fold_data[fold_key]['epochs'].append(epoch)
        fold_data[fold_key]['val_loss'].append(val_loss)
        fold_data[fold_key]['val_acc'].append(val_acc)
    
    return list(fold_data.values())

def group_folds_by_experiment(fold_data):
    """Group folds by total_folds (experiment)."""
    experiments = {}
    for fold in fold_data:
        key = fold['total_folds']
        if key not in experiments:
            experiments[key] = []
        experiments[key].append(fold)
    
    # Sort folds within each experiment
    for key in experiments:
        experiments[key] = sorted(experiments[key], key=lambda x: x['fold_number'])
    
    return list(experiments.items())

def plot_experiment_results(experiments):
    """Create plots for all experiments."""
    for i, (total_folds, folds) in enumerate(experiments):
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        title = f"Experiment {i+1}: {total_folds}-Fold Cross-Validation"
        fig.suptitle(title, fontsize=16)
        
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
        
        # Plot validation loss
        for j, fold in enumerate(folds):
            color = colors[j % len(colors)]
            axes[0].plot(fold['epochs'], fold['val_loss'], color=color, marker='o', 
                        label=f"Fold {fold['fold_number']}")
        
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Validation Loss")
        axes[0].set_title("Validation Loss vs. Epoch")
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot validation accuracy
        for j, fold in enumerate(folds):
            color = colors[j % len(colors)]
            axes[1].plot(fold['epochs'], fold['val_acc'], color=color, marker='o', 
                        label=f"Fold {fold['fold_number']}")
        
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Accuracy (%)")
        axes[1].set_title("Validation Accuracy vs. Epoch")
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f"experiment_{i+1}_results.png")
        plt.show()

def main():
    # Get input data from user
    print("Paste your experiment data (press Ctrl+D or Ctrl+Z when finished):")
    text_data = ""
    try:
        while True:
            line = input()
            text_data += line + "\n"
    except EOFError:
        pass
    
    # Extract all fold data
    fold_data = extract_fold_data(text_data)
    
    if not fold_data:
        print("No valid fold data found in the input.")
        return
    
    # Group folds by experiment
    experiments = group_folds_by_experiment(fold_data)
    
    # Plot results
    plot_experiment_results(experiments)

if __name__ == "__main__":
    main()
