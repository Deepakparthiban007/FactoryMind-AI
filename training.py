from pathlib import Path
import random
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATASET = Path(
    r"C:\Users\deepa\Downloads\archive\casting_data\casting_data"
)

TRAIN_DIR = DATASET / "train"
TEST_DIR = DATASET / "test"

MODEL_DIR = Path(r"C:\Users\deepa\OneDrive\Desktop\arm_factory_monoting")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "factorymind_cv.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001

VALIDATION_SIZE = 0.20
RANDOM_SEED = 42

NUM_WORKERS = 0  # Safe default for Windows

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

print("\n========== FACTORYMIND AI TRAINING ==========\n")

print("Device:", DEVICE)
print("Dataset:", DATASET)
print("Model output:", MODEL_PATH)


# --------------------------------------------------
# 3. CHECK DATASET PATHS
# --------------------------------------------------

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Training directory not found: {TRAIN_DIR}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Testing directory not found: {TEST_DIR}"
    )


# --------------------------------------------------
# 4. IMAGE TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=10),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


validation_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# --------------------------------------------------
# 5. LOAD DATASETS
# --------------------------------------------------

# Separate dataset objects allow different transformations
# for training and validation.

train_dataset_augmented = datasets.ImageFolder(
    root=TRAIN_DIR,
    transform=train_transform
)

train_dataset_normal = datasets.ImageFolder(
    root=TRAIN_DIR,
    transform=validation_transform
)

test_dataset = datasets.ImageFolder(
    root=TEST_DIR,
    transform=validation_transform
)

class_names = train_dataset_augmented.classes
num_classes = len(class_names)

print("\nClasses:", class_names)
print("Number of classes:", num_classes)

if num_classes < 2:
    raise ValueError("Expected at least two classes.")

if train_dataset_normal.classes != test_dataset.classes:
    raise ValueError(
        "Training and test class folders do not match."
    )

print("\nTraining images:", len(train_dataset_augmented))
print("Testing images:", len(test_dataset))


# --------------------------------------------------
# 6. TRAIN / VALIDATION SPLIT
# --------------------------------------------------

all_indices = np.arange(len(train_dataset_augmented))
all_labels = np.array(train_dataset_augmented.targets)

train_indices, val_indices = train_test_split(
    all_indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    stratify=all_labels
)

train_subset = Subset(
    train_dataset_augmented,
    train_indices
)

val_subset = Subset(
    train_dataset_normal,
    val_indices
)

print("\nTraining samples:", len(train_subset))
print("Validation samples:", len(val_subset))


# --------------------------------------------------
# 7. DATA LOADERS
# --------------------------------------------------

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


# --------------------------------------------------
# 8. LOAD MOBILENETV3-SMALL
# --------------------------------------------------

print("\nLoading MobileNetV3-Small...")

weights = models.MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(
    weights=weights
)

# Freeze feature extraction layers
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Replace the final classifier layer
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    num_classes
)

model = model.to(DEVICE)

print("MobileNetV3-Small loaded successfully.")


# --------------------------------------------------
# 9. CLASS WEIGHTS
# --------------------------------------------------

train_labels = all_labels[train_indices]

class_counts = np.bincount(
    train_labels,
    minlength=num_classes
)

if np.any(class_counts == 0):
    raise ValueError(
        "At least one class has no training samples."
    )

class_weights = len(train_labels) / (
    num_classes * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# --------------------------------------------------
# 10. OPTIMIZER
# --------------------------------------------------

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 11. TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples

    epoch_accuracy = (
        correct_predictions / total_samples
    ) * 100

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# 12. VALIDATION FUNCTION
# --------------------------------------------------

def validate_model(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples

    epoch_accuracy = (
        correct_predictions / total_samples
    ) * 100

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# 13. TRAINING LOOP
# --------------------------------------------------

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = -1.0
best_model_weights = copy.deepcopy(model.state_dict())

print("\n========== STARTING TRAINING ==========\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    val_loss, val_accuracy = validate_model(
        model,
        val_loader,
        criterion
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(
        f"Training Loss: {train_loss:.4f} | "
        f"Training Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        print("Best model updated.")


# --------------------------------------------------
# 14. LOAD BEST MODEL
# --------------------------------------------------

model.load_state_dict(best_model_weights)

print("\nBest validation accuracy:", best_val_accuracy)


# --------------------------------------------------
# 15. FINAL TEST EVALUATION
# --------------------------------------------------

print("\n========== FINAL TEST EVALUATION ==========\n")

model.eval()

all_predictions = []
all_actual_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_actual_labels.extend(
            labels.numpy()
        )


test_accuracy = accuracy_score(
    all_actual_labels,
    all_predictions
) * 100

print(f"\nTest Accuracy: {test_accuracy:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        all_actual_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)


# --------------------------------------------------
# 16. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_actual_labels,
    all_predictions,
    labels=list(range(num_classes))
)

plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title("FactoryMind - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    range(num_classes),
    class_names,
    rotation=45
)

plt.yticks(
    range(num_classes),
    class_names
)

for i in range(num_classes):
    for j in range(num_classes):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    MODEL_DIR / "confusion_matrix.png"
)

plt.show()


# --------------------------------------------------
# 17. TRAINING GRAPHS
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    train_losses,
    label="Training Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    MODEL_DIR / "loss_graph.png"
)

plt.show()


plt.figure(figsize=(10, 5))

plt.plot(
    train_accuracies,
    label="Training Accuracy"
)

plt.plot(
    val_accuracies,
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.tight_layout()

plt.savefig(
    MODEL_DIR / "accuracy_graph.png"
)

plt.show()


# --------------------------------------------------
# 18. SAVE TRAINED MODEL
# --------------------------------------------------

checkpoint = {

    "model_name": "MobileNetV3-Small",

    "model_state_dict": model.state_dict(),

    "class_names": class_names,

    "class_to_idx": train_dataset_augmented.class_to_idx,

    "image_size": IMAGE_SIZE,

    "test_accuracy": test_accuracy,

    "best_validation_accuracy": best_val_accuracy

}

torch.save(
    checkpoint,
    MODEL_PATH
)

print("\n========== TRAINING COMPLETED ==========\n")

print("Model saved at:", MODEL_PATH)

print("Test Accuracy:", f"{test_accuracy:.2f}%")

print("\nFactoryMind computer vision model is ready.")