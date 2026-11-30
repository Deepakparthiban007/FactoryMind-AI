
import json
import time
from pathlib import Path
from datetime import datetime

from transformers import AutoTokenizer
from optimum.executorch import ExecuTorchModelForCausalLM


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(
    r"C:\Users\deepa\OneDrive\Desktop\arm_factory_monoting"
)

MODEL_DIR = BASE_DIR / "models" / "llm"

CV_REPORT_DIR = BASE_DIR / "data" / "cv_reports"

OUTPUT_DIR = BASE_DIR / "reports" / "llm_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 1. FIND LATEST CV REPORT
# ==================================================

print("\n[1/5] Finding latest CV report...")

json_files = list(CV_REPORT_DIR.glob("*.json"))

if not json_files:
    raise FileNotFoundError(
        f"No CV JSON reports found in {CV_REPORT_DIR}"
    )

latest_report = max(
    json_files,
    key=lambda file: file.stat().st_mtime
)

with open(latest_report, "r", encoding="utf-8") as file:
    cv_data = json.load(file)

print("Loaded:", latest_report.name)


# ==================================================
# 2. EXTRACT AND CALCULATE STATISTICS
# ==================================================

print("\n[2/5] Processing inspection statistics...")

summary = cv_data["inspection_summary"]

total_frames = int(summary["total_frames"])
ok_count = int(summary["ok_predictions"])
defect_count = int(summary["defect_predictions"])
uncertain_count = int(summary["uncertain_predictions"])

if total_frames <= 0:
    raise ValueError("Invalid total frame count.")

if ok_count + defect_count + uncertain_count != total_frames:
    raise ValueError("Prediction counts do not match total frames.")

ok_percentage = ok_count / total_frames * 100
defect_percentage = defect_count / total_frames * 100
uncertain_percentage = uncertain_count / total_frames * 100

statistics = {
    "total_frames": total_frames,
    "ok_predictions": ok_count,
    "defect_predictions": defect_count,
    "uncertain_predictions": uncertain_count,
    "ok_percentage": round(ok_percentage, 2),
    "defect_percentage": round(defect_percentage, 2),
    "uncertain_percentage": round(uncertain_percentage, 2),
    "average_confidence": cv_data.get(
        "prediction_statistics", {}
    ).get("average_confidence"),
    "average_inference_time_ms": cv_data.get(
        "prediction_statistics", {}
    ).get("average_inference_time_ms"),
    "inspection_status": cv_data.get(
        "inspection_status", "UNKNOWN"
    ),
    "camera_connected": cv_data.get(
        "data_quality", {}
    ).get("camera_connected", False),
    "observation_window_seconds": cv_data.get(
        "observation_window_seconds"
    )
}

print(json.dumps(statistics, indent=4))


# ==================================================
# 3. LOAD LOCAL QWEN MODEL
# ==================================================

print("\n[3/5] Loading local Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
)

from optimum.executorch import ExecuTorchModelForCausalLM

model = ExecuTorchModelForCausalLM.from_pretrained(
    str(MODEL_DIR),
    export=False
)


# ==================================================
# 4. GENERATE FACTORYMIND REPORT
# ==================================================

print("\n[4/5] Generating FactoryMind analysis...")

prompt = f"""
You are FactoryMind AI, an offline industrial quality
monitoring assistant.

Analyze the following computer vision inspection data.

INSPECTION DATA:
{json.dumps(statistics, indent=2)}

IMPORTANT RULES:
1. Use only the supplied data.
2. Do not change any counts or percentages.
3. The observations are frame-level predictions, not necessarily
   unique products.
4. Do not describe uncertain predictions as confirmed defects.
5. Do not invent machine failures, root causes or sensor readings.
6. Do not claim that a product is defective without sufficient evidence.
7. Keep the report concise and practical.

Generate the report using exactly these sections:

INSPECTION SUMMARY:
QUALITY OBSERVATIONS:
UNCERTAIN RESULTS:
RECOMMENDED ACTIONS:
DATA LIMITATIONS:
FINAL STATUS:

Use simple industrial language.
Limit the response to approximately 120 words.
"""

start_time = time.time()

response = model.text_generation(
    tokenizer=tokenizer,
    prompt=prompt,
    max_seq_len=180
)

generation_time = time.time() - start_time


# ==================================================
# 5. SAVE REPORT
# ==================================================

print("\n[5/5] Saving FactoryMind report...")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

report_path = OUTPUT_DIR / f"factorymind_{timestamp}.txt"

final_report = f"""
FACTORYMIND AI
INDUSTRIAL QUALITY INSPECTION REPORT

Source CV Report: {latest_report.name}
Generated: {datetime.now().isoformat()}

========================================
VERIFIED INSPECTION STATISTICS
========================================

Total frames: {total_frames}
OK predictions: {ok_count} ({ok_percentage:.2f}%)
Defect predictions: {defect_count} ({defect_percentage:.2f}%)
Uncertain predictions: {uncertain_count} ({uncertain_percentage:.2f}%)

========================================
AI ANALYSIS
========================================

{response}

========================================
MODEL PERFORMANCE
========================================

LLM generation time: {generation_time:.2f} seconds
Model: Qwen2.5-0.5B-Instruct
Runtime: ExecuTorch XNNPACK
"""

report_path.write_text(final_report, encoding="utf-8")

print(final_report)

print("\nReport saved to:")
print(report_path)
