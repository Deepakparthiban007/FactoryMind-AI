
from pathlib import Path
import importlib
import pkgutil
import shutil
import gc

from transformers import AutoTokenizer
from optimum.executorch import ExecuTorchModelForCausalLM

# --------------------------------------------------
# 1. Skip CoreML recipe on Windows
# --------------------------------------------------

import optimum.exporters.executorch.recipe_registry as registry
import optimum.exporters.executorch.convert as convert


def discover_recipes_without_coreml():
    package_name = "optimum.exporters.executorch.recipes"
    package = importlib.import_module(package_name)

    for _, module_name, _ in pkgutil.iter_modules(package.__path__):
        if module_name == "coreml":
            print("Skipping CoreML recipe")
            continue

        importlib.import_module(
            f"{package_name}.{module_name}"
        )


registry.discover_recipes = discover_recipes_without_coreml
convert.discover_recipes = discover_recipes_without_coreml


# --------------------------------------------------
# 2. Paths
# --------------------------------------------------

SOURCE_DIR = Path(
    r"C:\Users\deepa\OneDrive\Desktop\arm_factory_monoting\models\llm_hf"
)

OUTPUT_DIR = Path(
    r"C:\Users\deepa\OneDrive\Desktop\arm_factory_monoting\models\llm"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------

print("\n[1/5] Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(SOURCE_DIR),
    local_files_only=True
)


# --------------------------------------------------
# 4. Export Qwen
# --------------------------------------------------

print("\n[2/5] Exporting Qwen to ExecuTorch XNNPACK...")

model = ExecuTorchModelForCausalLM.from_pretrained(
    str(SOURCE_DIR),
    task="text-generation",
    recipe="xnnpack"
)


# --------------------------------------------------
# 5. Copy PTE from temporary folder
# --------------------------------------------------

print("\n[3/5] Locating exported PTE...")

temp_dir = model._temp_dir

if temp_dir is None:
    raise RuntimeError("ExecuTorch temporary export directory not found.")

temp_path = Path(temp_dir.name)

pte_files = list(temp_path.rglob("*.pte"))

if not pte_files:
    raise FileNotFoundError("No PTE model found after export.")

for pte_file in pte_files:
    destination = OUTPUT_DIR / pte_file.name
    shutil.copy2(pte_file, destination)

    print("Copied:", destination)
    print("Size:", round(destination.stat().st_size / (1024 * 1024), 2), "MB")


# --------------------------------------------------
# 6. Save tokenizer and configuration
# --------------------------------------------------

print("\n[4/5] Saving tokenizer and configuration...")

tokenizer.save_pretrained(str(OUTPUT_DIR))

for filename in ["config.json", "generation_config.json"]:
    source_file = SOURCE_DIR / filename

    if source_file.exists():
        shutil.copy2(source_file, OUTPUT_DIR / filename)


# --------------------------------------------------
# 7. Release temporary model and cleanup
# --------------------------------------------------

print("\n[5/5] Cleaning temporary export files...")

model._temp_dir = None
del model
gc.collect()

temp_dir.cleanup()

print("\n====================================")
print("SUCCESS: QWEN EXPORTED AND SAVED!")
print("====================================")
print("Location:", OUTPUT_DIR)

for file in OUTPUT_DIR.iterdir():
    print(file.name)
