import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import mlflow
import mlflow.pytorch
import onnx
import os
import shutil
import numpy as np
import time

# --- 1. Define Model, Data, and Hyperparameters (No changes here) ---

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 8 * 8)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def get_dataloaders(batch_size):
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader, testloader

def main():
    # Hyperparameters
    EPOCHS = 3
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    MLFLOW_MODEL_NAME = "cifar10-classifier"
    TRITON_MODEL_NAME = "cifar10_onnx"
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    # Simplified MLflow connection - the wait script already handled waiting.
    print(f"Connecting to MLflow at {MLFLOW_TRACKING_URI}...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("CIFAR-10 Training")
    print("Successfully connected to MLflow.")

    trainloader, testloader = get_dataloaders(BATCH_SIZE)
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 2. Training and MLflow Tracking (No changes here) ---
    with mlflow.start_run() as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        mlflow.log_params({"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE})
        best_accuracy = 0.0
        for epoch in range(EPOCHS):
            model.train()
            running_loss = 0.0
            for data in trainloader:
                inputs, labels = data
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            mlflow.log_metric("train_loss", running_loss / len(trainloader), step=epoch)
            model.eval()
            correct, total, val_loss = 0, 0, 0
            with torch.no_grad():
                for data in testloader:
                    images, labels = data
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            accuracy = 100 * correct / total
            print(f'Epoch {epoch+1}/{EPOCHS} | Val Accuracy: {accuracy:.2f}%')
            mlflow.log_metrics({"val_loss": val_loss / len(testloader), "val_accuracy": accuracy}, step=epoch)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                mlflow.pytorch.log_model(
                    pytorch_model=model,
                    artifact_path="model",
                    registered_model_name=MLFLOW_MODEL_NAME
                )
                print(f"New best model with accuracy {accuracy:.2f}% registered.")

        # --- 3. Convert Champion Model to ONNX ---
        print("\n--- Converting best model to ONNX ---")

        champion_model_uri = f"models:/{MLFLOW_MODEL_NAME}/latest"
        loaded_model = mlflow.pytorch.load_model(champion_model_uri)
        loaded_model.eval()

        dummy_input = torch.randn(1, 3, 32, 32)

        # Triton repository paths
        repo_path = "triton_model_repository"
        model_path = os.path.join(repo_path, TRITON_MODEL_NAME)
        version_path = os.path.join(model_path, "1")

        # Ensure directories exist
        os.makedirs(version_path, exist_ok=True)

        # Export directly to Triton directory
        onnx_model_path = os.path.join(version_path, "model.onnx")

        torch.onnx.export(
            loaded_model,
            dummy_input,
            onnx_model_path,
            input_names=["input__0"],
            output_names=["output__0"],
            opset_version=11,
            dynamic_axes={
                "input__0": {0: "batch_size"},
                "output__0": {0: "batch_size"},
            },
        )

        print(f"Model successfully converted to ONNX file: {onnx_model_path}")

        # --- 4. Create Triton config ---
        print("\n--- Preparing Triton model repository ---")

        config_pbtxt = f"""
        name: "{TRITON_MODEL_NAME}"
        platform: "onnxruntime_onnx"
        max_batch_size: 128
        input [ {{ name: "input__0", data_type: TYPE_FP32, dims: [ 3, 32, 32 ] }} ]
        output [ {{ name: "output__0", data_type: TYPE_FP32, dims: [ 10 ] }} ]
        """

        with open(os.path.join(model_path, "config.pbtxt"), "w") as f:
            f.write(config_pbtxt)

        print("Triton model repository created successfully.")
        print(f"Check the '{repo_path}' directory on your host machine.")

if __name__ == '__main__':
    main()
