import os
import re
import matplotlib.pyplot as plt
import numpy as np
import argparse

def parse_log_file(file_path):
    """
    Parse CNN training log file to extract metrics for each fold
    """
    print(f"Parsing log file: {file_path}")
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Extract experiment configurations with their respective data
    experiments = []
    
    # Split by experiment configuration headers
    exp_blocks = re.split(r'==+\s*EXPERIMENT CONFIGURATION\s*==+', content)
    
    # Skip first block which is anything before the first configuration
    for i, block in enumerate(exp_blocks[1:], 1):
        # Extract configuration
        config_lines = block.split('\n')
        config = {}
        for line in config_lines:
            if line.startswith('Model Type:'):
                config['model_type'] = line.split('Model Type:')[1].strip()
            elif line.startswith('Optimizer:'):
                config['optimizer'] = line.split('Optimizer:')[1].strip()
            elif line.startswith('Learning Rate:'):
                try:
                    config['learning_rate'] = float(line.split('Learning Rate:')[1].strip())
                except:
                    config['learning_rate'] = line.split('Learning Rate:')[1].strip()
            elif line.startswith('Batch Size:'):
                try:
                    config['batch_size'] = int(line.split('Batch Size:')[1].strip())
                except:
                    config['batch_size'] = line.split('Batch Size:')[1].strip()
            elif line.startswith('Early Stopping Patience:'):
                try:
                    config['patience'] = int(line.split('Early Stopping Patience:')[1].strip())
                except:
                    config['patience'] = line.split('Early Stopping Patience:')[1].strip()
        
        # Extract the experiment summary if available
        summary_match = re.search(r'EXPERIMENT SUMMARY.*?Mean Validation Accuracy: ([\d\.]+)%\s*Standard Deviation: ([\d\.]+)%', block, re.DOTALL)
        if summary_match:
            config['mean_val_accuracy'] = float(summary_match.group(1))
            config['std_val_accuracy'] = float(summary_match.group(2))
        
        # Find all folds in this experiment
        fold_blocks = re.split(r'Fold (\d+)/\d+', block)
        
        # Skip first element which is configuration info
        for j in range(1, len(fold_blocks), 2):
            if j >= len(fold_blocks):
                break
                
            fold_num = int(fold_blocks[j])
            fold_content = fold_blocks[j+1] if j+1 < len(fold_blocks) else ""
            
            # Parse training data line by line to account for the specific format
            epochs = []
            train_losses = []
            val_losses = []
            val_accuracies = []
            
            lines = fold_content.split('\n')
            current_epoch = None
            current_train_loss = None
            
            for line in lines:
                # Extract epoch and training loss
                epoch_match = re.search(r'Epoch (\d+) - Train Loss: ([\d\.]+)', line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                    current_train_loss = float(epoch_match.group(2))
                    epochs.append(current_epoch)
                    train_losses.append(current_train_loss)
                
                # Extract validation metrics
                val_match = re.search(r'Validation Loss: ([\d\.]+), Accuracy: ([\d\.]+)%', line)
                if val_match and current_epoch is not None:
                    val_loss = float(val_match.group(1))
                    val_acc = float(val_match.group(2))
                    val_losses.append(val_loss)
                    val_accuracies.append(val_acc)
            
            # Ensure all arrays have the same length
            min_len = min(len(epochs), len(train_losses), len(val_losses), len(val_accuracies))
            if min_len > 0:
                experiments.append({
                    'config': config.copy(),
                    'fold': fold_num,
                    'epochs': epochs[:min_len],
                    'train_losses': train_losses[:min_len],
                    'val_losses': val_losses[:min_len],
                    'val_accuracies': val_accuracies[:min_len]
                })
    
    print(f"Found {len(experiments)} experiment configurations with data")
    return experiments

def plot_metrics(experiments, output_dir='plots', dataset_name=None):
    """
    Generate plots for each experiment configuration
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Group by configuration
    grouped_experiments = {}
    for exp in experiments:
        config = exp['config']
        key = (
            config.get('model_type', ''), 
            config.get('optimizer', ''), 
            config.get('learning_rate', ''), 
            config.get('batch_size', ''),
            config.get('patience', '')
        )
        
        if key not in grouped_experiments:
            grouped_experiments[key] = []
        grouped_experiments[key].append(exp)
    
    # Generate plots for each configuration
    for config_key, exps in grouped_experiments.items():
        model_type, optimizer, lr, batch_size, patience = config_key
        
        # Make a safe filename
        safe_name = f"{model_type}_{optimizer}_lr{lr}_bs{batch_size}_p{patience}".replace('.', 'p').replace(' ', '_')
        if dataset_name:
            safe_name = f"{dataset_name}_{safe_name}"
        
        # Create a readable title prefix
        title_prefix = f"{dataset_name} - " if dataset_name else ""
        
        # Check if we have summary statistics
        if 'mean_val_accuracy' in exps[0]['config']:
            mean_acc = exps[0]['config']['mean_val_accuracy']
            std_acc = exps[0]['config']['std_val_accuracy']
            summary_text = f"Final Validation: {mean_acc:.2f}% ± {std_acc:.2f}%"
        else:
            summary_text = ""
        
        # 1. Plot training and validation loss for each fold
        plt.figure(figsize=(10, 6))
        for exp in exps:
            fold = exp['fold']
            plt.plot(exp['epochs'], exp['train_losses'], label=f'Train Loss (Fold {fold})')
            plt.plot(exp['epochs'], exp['val_losses'], label=f'Val Loss (Fold {fold})', linestyle='--')
        
        title = f'{title_prefix}Training & Validation Loss\nModel: {model_type}, Optimizer: {optimizer}, LR: {lr}, BS: {batch_size}, Patience: {patience}'
        if summary_text:
            title += f'\n{summary_text}'
        
        plt.title(title)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f'loss_{safe_name}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Plot validation accuracy for each fold
        plt.figure(figsize=(10, 6))
        for exp in exps:
            fold = exp['fold']
            plt.plot(exp['epochs'], exp['val_accuracies'], label=f'Val Accuracy (Fold {fold})')
        
        title = f'{title_prefix}Validation Accuracy\nModel: {model_type}, Optimizer: {optimizer}, LR: {lr}, BS: {batch_size}, Patience: {patience}'
        if summary_text:
            title += f'\n{summary_text}'
        
        plt.title(title)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f'accuracy_{safe_name}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Create average plots for cross-validation summary
        max_epoch = max(max(exp['epochs']) for exp in exps)
        avg_train_loss = np.zeros(max_epoch)
        avg_val_loss = np.zeros(max_epoch)
        avg_val_acc = np.zeros(max_epoch)
        counts = np.zeros(max_epoch)
        
        for exp in exps:
            for i, epoch in enumerate(exp['epochs']):
                idx = epoch - 1  # 0-based indexing
                avg_train_loss[idx] += exp['train_losses'][i]
                avg_val_loss[idx] += exp['val_losses'][i]
                avg_val_acc[idx] += exp['val_accuracies'][i]
                counts[idx] += 1
        
        # Normalize by count
        for i in range(max_epoch):
            if counts[i] > 0:
                avg_train_loss[i] /= counts[i]
                avg_val_loss[i] /= counts[i]
                avg_val_acc[i] /= counts[i]
        
        # Plot average metrics
        plt.figure(figsize=(10, 6))
        x = np.arange(1, max_epoch + 1)
        mask = counts > 0
        
        plt.plot(x[mask], avg_train_loss[mask], label='Avg Train Loss', linewidth=2)
        plt.plot(x[mask], avg_val_loss[mask], label='Avg Val Loss', linewidth=2, linestyle='--')
        
        plt.title(f'{title_prefix}Average Losses\n{summary_text}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f'avg_loss_{safe_name}.png'), dpi=300, bbox_inches='tight')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description='Generate plots from CNN training logs')
    parser.add_argument('--log-files', nargs='+', default=['EnhancedCNNOutput.txt', 'deepCNNdata.txt'], 
                        help='List of log files to parse')
    parser.add_argument('--output-dir', default='cnn_plots', 
                        help='Directory to save plots (default: cnn_plots)')
    parser.add_argument('--dataset', default=None, 
                        help='Dataset name to include in plot titles (e.g., MNIST, CIFAR)')
    
    args = parser.parse_args()
    
    all_experiments = []
    for file_path in args.log_files:
        if os.path.exists(file_path):
            experiments = parse_log_file(file_path)
            all_experiments.extend(experiments)
        else:
            print(f"Warning: Log file {file_path} not found")
    
    if all_experiments:
        plot_metrics(all_experiments, output_dir=args.output_dir, dataset_name=args.dataset)
        print(f"Done! Check the '{args.output_dir}' directory for the generated visualizations.")
    else:
        print("No data found to plot.")

if __name__ == "__main__":
    main()
