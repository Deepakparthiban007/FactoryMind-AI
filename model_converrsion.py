
from pathlib import Path
import json

import torch
import torch.nn as nn
from torchvision import models

from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackPartitioner
)
from executorch.exir import to_edge_transform_and_lower


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(r"C:\Users\deepa\OneDrive\Desktop\arm_factory_monoting")

MODEL_DIR = PROJECT_DIR / "models"

CHECKPOINT_PATH = MODEL_DIR / "factorymind_cv.pth"

OUTPUT_PATH = MODEL_DIR / "factorymind_cv_xnnpack.pte"

CLASS_INFO_PATH = MODEL_DIR / "factorymind_cv_classes.json"

IMAGE_SIZE = 224


# --------------------------------------------------
# 2. CHECK CHECKPOINT
# --------------------------------------------------

print("\n========== FACTORYMIND EXECUTORCH EXPORT ==========\n")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Trained checkpoint not found: {CHECKPOINT_PATH}"
    )

print("Loading checkpoint:", CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

class_names = checkpoint["class_names"]

num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)


# --------------------------------------------------
# 3. RECREATE MOBILENETV3-SMALL
# --------------------------------------------------

print("\nCreating MobileNetV3-Small architecture...")

model = models.mobilenet_v3_small(
    weights=None
)

input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Trained weights loaded successfully.")


# --------------------------------------------------
# 4. CREATE SAMPLE INPUT
# --------------------------------------------------

sample_input = torch.randn(
    1,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE,
    dtype=torch.float32
)

sample_inputs = (sample_input,)


# --------------------------------------------------
# 5. VERIFY PYTORCH MODEL
# --------------------------------------------------

print("\nVerifying original PyTorch model...")

with torch.inference_mode():
    pytorch_output = model(*sample_inputs)

print("PyTorch output shape:", pytorch_output.shape)


# --------------------------------------------------
# 6. EXPORT PYTORCH MODEL
# --------------------------------------------------

print("\nExporting model using torch.export...")

exported_program = torch.export.export(
    model,
    sample_inputs
)

print("torch.export completed.")


# --------------------------------------------------
# 7. LOWER MODEL TO XNNPACK
# --------------------------------------------------

print("\nLowering model to ExecuTorch XNNPACK...")

edge_program = to_edge_transform_and_lower(
    exported_program,
    partitioner=[XnnpackPartitioner()]
)

executorch_program = edge_program.to_executorch()

print("ExecuTorch conversion completed.")


# --------------------------------------------------
# 8. SAVE PTE MODEL
# --------------------------------------------------

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "wb") as file:
    file.write(executorch_program.buffer)

print("\nPTE model saved:", OUTPUT_PATH)


# --------------------------------------------------
# 9. SAVE CLASS METADATA
# --------------------------------------------------

metadata = {
    "model_name": "MobileNetV3-Small",
    "backend": "XNNPACK",
    "image_size": IMAGE_SIZE,
    "class_names": class_names
}

with open(CLASS_INFO_PATH, "w") as file:
    json.dump(metadata, file, indent=4)

print("Class metadata saved:", CLASS_INFO_PATH)


# --------------------------------------------------
# 10. EXPORT SUMMARY
# --------------------------------------------------

print("\n========== EXPORT COMPLETED ==========")

print("Model:", OUTPUT_PATH.name)
print("Backend: XNNPACK")
print("Input shape:", tuple(sample_input.shape))
print("Classes:", class_names)

print("\nFactoryMind model is ready for ExecuTorch inference.")
