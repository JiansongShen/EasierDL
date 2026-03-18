import kagglehub
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path

# Download latest version
path = kagglehub.dataset_download("hojjatk/mnist-dataset")

print("Path to dataset files:", path)


def load_idx_images(filepath: str) -> np.ndarray:
    with open(filepath, 'rb') as f:
        # Read header
        int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')

        # Read image data
        res = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows, cols)

    return res


def load_idx_labels(filepath: str) -> np.ndarray:
    with open(filepath, 'rb') as f:
        # Read header
        int.from_bytes(f.read(4), 'big')
        int.from_bytes(f.read(4), 'big')

        # Read label data
        labels = np.frombuffer(f.read(), dtype=np.uint8)

    return labels


class MNISTLoader:
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)

        # Find all idx files
        self.train_images_path = None
        self.train_labels_path = None
        self.test_images_path = None
        self.test_labels_path = None

        self._find_idx_files()

    def _find_idx_files(self):
        for file in self.dataset_path.iterdir():
            filename = file.name.lower()

            if 'train' in filename and 'images' in filename:
                self.train_images_path = file
            elif 'train' in filename and 'labels' in filename:
                self.train_labels_path = file
            elif ('t10k' in filename or 'test' in filename) and 'images' in filename:
                self.test_images_path = file
            elif ('t10k' in filename or 'test' in filename) and 'labels' in filename:
                self.test_labels_path = file

    def load_train_data(self, normalize: bool = True) -> tuple:
        train_datas = load_idx_images(self.train_images_path)
        train_labels = load_idx_labels(self.train_labels_path)

        if normalize:
            train_datas = train_datas / 255.0

        return train_datas, train_labels

    def load_test_data(self, normalize: bool = True) -> tuple:
        test_datas = load_idx_images(self.test_images_path)
        test_labels = load_idx_labels(self.test_labels_path)
        if normalize:
            test_datas = test_datas / 255.0
        return test_datas, test_labels

    def load_all_data(self, normalize: bool = True) -> tuple:

        train_images, train_labels = self.load_train_data(normalize)
        test_images, test_labels = self.load_test_data(normalize)

        return train_images, train_labels, test_images, test_labels

    def load_train_iter(self, batch_size, shuffle=True, normalize: bool = True):
        train_images, train_labels = self.load_train_data(normalize)
        
        # Convert to tensors and reshape for CNN: (N, 28, 28) -> (N, 1, 28, 28)
        train_images_tensor = torch.tensor(train_images).unsqueeze(1).float()
        train_labels_tensor = torch.tensor(train_labels).long()
        
        # Create dataset
        train_dataset = torch.utils.data.TensorDataset(train_images_tensor, train_labels_tensor)
        
        # Create dataloader
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )
        
        return train_loader
    
    def load_test_iter(self, batch_size, normalize: bool = True):
        test_images, test_labels = self.load_test_data(normalize)
        
        # Convert to tensors and reshape for CNN: (N, 28, 28) -> (N, 1, 28, 28)
        test_images_tensor = torch.tensor(test_images).unsqueeze(1).float()
        test_labels_tensor = torch.tensor(test_labels).long()
        
        # Create dataset
        test_dataset = torch.utils.data.TensorDataset(test_images_tensor, test_labels_tensor)
        
        # Create dataloader
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        return test_loader




class SimpleNN(nn.Module):
    """Simple Neural Network for MNIST classification"""

    def __init__(self):
        super(SimpleNN, self).__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), # 28 -> 28
            nn.MaxPool2d(2, 2), # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=0), # 14 -> 12
            nn.MaxPool2d(2, 2), # 12 -> 6
            nn.Conv2d(64, 128, kernel_size=3, padding=0), # 6 -> 4
            nn.MaxPool2d(2, 2), # 4 -> 2
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(128 * 2 * 2, 256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(train_loader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(test_loader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def predict_and_save(model, test_loader, device, output_file='submission.csv'):

    model.eval()
    all_predictions = []
    
    print("\nGenerating predictions...")
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
    
    # Create submission DataFrame
    import pandas as pd
    submission = pd.DataFrame({
        'ImageId': list(range(1, len(all_predictions) + 1)),
        'Label': all_predictions
    })
    
    # Save to CSV
    submission.to_csv(output_file, index=False)
    print(f"Submission saved to {output_file}")
    print(f"Total predictions: {len(all_predictions)}")
    
    return submission


def main():
    # Configuration
    batch_size = 64
    num_epochs = 10
    learning_rate = 0.001
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {device}")

    # Load MNIST data
    print("\nLoading MNIST dataset...")
    mnist_loader = MNISTLoader(path)
    train_loader = mnist_loader.load_train_iter(
        batch_size=batch_size,
        shuffle=True,
        normalize=True
    )
    test_loader = mnist_loader.load_test_iter(
        batch_size=batch_size,
        normalize=True
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # Initialize model
    model = SimpleNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    print("\nStarting training...")
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Test Loss:  {test_loss:.4f}, Test Acc:  {test_acc:.2f}%")

    print("\nTraining completed!")
    
    # Generate and save Kaggle submission
    print("\nGenerating Kaggle submission file...")
    submission = predict_and_save(model, test_loader, device, 'mnist_submission.csv')



if __name__ == "__main__":
    main()