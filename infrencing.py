import argparse
import json
import sqlite3
import time
import threading
import os

from datetime import datetime
from pathlib import Path
from collections import Counter

import cv2
import torch

from PIL import Image
from torchvision import transforms
from executorch.runtime import Runtime


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data"
JSON_DIR = DATA_DIR / "cv_reports"

MODEL_PATH = MODEL_DIR / "factorymind_cv_xnnpack.pte"
CLASS_PATH = MODEL_DIR / "factorymind_cv_classes.json"
DATABASE_PATH = DATA_DIR / "factorymind.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
JSON_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

OBSERVATION_WINDOW = 5.0
CONFIDENCE_THRESHOLD = 0.70

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ============================================================
# 3. SHARED RAW CAMERA BUFFER
# ============================================================

_latest_frame_lock = threading.Lock()
_latest_raw_frame = None
_latest_frame_sequence = 0


def reset_frame_buffer():

    global _latest_raw_frame
    global _latest_frame_sequence

    with _latest_frame_lock:

        _latest_raw_frame = None
        _latest_frame_sequence = 0


# ============================================================
# 4. DATABASE INITIALIZATION
# ============================================================

def initialize_database():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS cv_inference_reports (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            window_seconds REAL NOT NULL,
            dominant_prediction TEXT,
            inspection_status TEXT,
            total_frames INTEGER,
            defect_percentage REAL,
            average_confidence REAL,
            average_inference_time_ms REAL,
            report_json TEXT NOT NULL

        )

    """)

    connection.commit()
    connection.close()

    print("CV inference database initialized")


# ============================================================
# 5. SAVE REPORT TO DATABASE
# ============================================================

def save_report_to_database(report):

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    summary = report["inspection_summary"]
    statistics = report["prediction_statistics"]

    cursor.execute("""

        INSERT INTO cv_inference_reports (

            timestamp,
            window_seconds,
            dominant_prediction,
            inspection_status,
            total_frames,
            defect_percentage,
            average_confidence,
            average_inference_time_ms,
            report_json

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (

        report["timestamp"],
        report["observation_window_seconds"],
        report["dominant_prediction"],
        report["inspection_status"],
        summary["total_frames"],
        summary["defect_percentage"],
        statistics["average_confidence"],
        statistics["average_inference_time_ms"],
        json.dumps(report)

    ))

    connection.commit()
    connection.close()


# ============================================================
# 6. SAVE JSON REPORT
# ============================================================

def save_report_to_file(report):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    file_path = JSON_DIR / f"cv_report_{timestamp}.json"

    temporary_path = file_path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    temporary_path.replace(file_path)

    return file_path


# ============================================================
# 7. LOAD EXECUTORCH MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not CLASS_PATH.exists():

        raise FileNotFoundError(
            f"Class metadata not found: {CLASS_PATH}"
        )

    with open(
        CLASS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    class_names = metadata["class_names"]

    runtime = Runtime.get()

    program = runtime.load_program(
        str(MODEL_PATH)
    )

    method = program.load_method("forward")

    print("\n" + "=" * 60)
    print("EXECUTORCH MODEL LOADED")
    print("=" * 60)

    print("Model:", metadata.get("model_name"))
    print("Backend:", metadata.get("backend"))
    print("Classes:", class_names)

    print("=" * 60)

    return method, class_names


# ============================================================
# 8. PREPROCESS CAMERA FRAME
# ============================================================

def preprocess_frame(frame):

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb_frame)

    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    return tensor.contiguous()


# ============================================================
# 9. EXECUTORCH INFERENCE
# ============================================================

def predict(method, class_names, frame):

    input_tensor = preprocess_frame(frame)

    start_time = time.perf_counter()

    outputs = method.execute([input_tensor])

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    logits = outputs[0]

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    confidence, predicted_index = torch.max(
        probabilities,
        dim=0
    )

    predicted_index = predicted_index.item()
    confidence = confidence.item()

    if predicted_index >= len(class_names):

        raise ValueError(
            "Invalid predicted class index"
        )

    raw_prediction = class_names[predicted_index]

    if confidence < CONFIDENCE_THRESHOLD:

        final_prediction = "uncertain"

    else:

        final_prediction = raw_prediction

    return (
        final_prediction,
        confidence,
        inference_time
    )


# ============================================================
# 10. CREATE INSPECTION REPORT
# ============================================================

def create_json_report(
    predictions,
    confidences,
    inference_times,
    window_start,
    window_end,
    valid_frames
):

    counts = Counter(predictions)

    total = len(predictions)

    if total == 0:

        return None

    ok_count = counts.get("ok_front", 0)
    defect_count = counts.get("def_front", 0)
    uncertain_count = counts.get("uncertain", 0)

    ok_percentage = (ok_count / total) * 100

    defect_percentage = (
        defect_count / total
    ) * 100

    uncertain_percentage = (
        uncertain_count / total
    ) * 100

    average_confidence = (
        sum(confidences) / total
    )

    average_inference_time = (
        sum(inference_times) / total
    )

    classified_counts = {
        "ok_front": ok_count,
        "def_front": defect_count
    }

    if ok_count + defect_count == 0:

        dominant_prediction = "uncertain"

        inspection_status = (
            "INSUFFICIENT_CONFIDENT_PREDICTIONS"
        )

    else:

        dominant_prediction = max(
            classified_counts,
            key=classified_counts.get
        )

        if defect_count == 0:

            inspection_status = "OK"

        elif ok_count == 0:

            inspection_status = "DEFECT"

        else:

            inspection_status = "MIXED"

    report = {

        "system": "FactoryMind AI",

        "module": "computer_vision",

        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),

        "observation_window_seconds": round(
            window_end - window_start,
            2
        ),

        "inspection_summary": {

            "total_frames": total,

            "ok_predictions": ok_count,

            "defect_predictions": defect_count,

            "uncertain_predictions": uncertain_count,

            "ok_percentage": round(
                ok_percentage, 2
            ),

            "defect_percentage": round(
                defect_percentage, 2
            ),

            "uncertain_percentage": round(
                uncertain_percentage, 2
            )

        },

        "prediction_statistics": {

            "average_confidence": round(
                average_confidence, 4
            ),

            "average_inference_time_ms": round(
                average_inference_time, 2
            )

        },

        "dominant_prediction": dominant_prediction,

        "inspection_status": inspection_status,

        "data_quality": {

            "camera_connected": True,

            "valid_frames": valid_frames

        }

    }

    return report


# ============================================================
# 11. DISPLAY REPORT IN TERMINAL
# ============================================================

def display_report(report, json_path):

    summary = report["inspection_summary"]
    statistics = report["prediction_statistics"]

    print("\n" + "=" * 60)
    print("FACTORYMIND CV REPORT")
    print("=" * 60)

    print(
        "Status:",
        report["inspection_status"]
    )

    print(
        "Total frames:",
        summary["total_frames"]
    )

    print(
        "OK predictions:",
        summary["ok_predictions"]
    )

    print(
        "Defect predictions:",
        summary["defect_predictions"]
    )

    print(
        "Uncertain predictions:",
        summary["uncertain_predictions"]
    )

    print(
        "Average confidence:",
        f"{statistics['average_confidence'] * 100:.2f}%"
    )

    print(
        "Average inference time:",
        f"{statistics['average_inference_time_ms']:.2f} ms"
    )

    print("JSON saved:", json_path)

    print("=" * 60)


# ============================================================
# 12. OPEN CAMERA
# ============================================================

def open_camera(camera_index):

    print(f"\nOpening camera index: {camera_index}")

    if os.name == "nt":

        camera = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():

            camera.release()

            camera = cv2.VideoCapture(camera_index)

    else:

        camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            f"Cannot open camera index {camera_index}"
        )

    camera.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        CAMERA_FPS
    )

    print("Camera opened successfully")

    print(
        "Camera width:",
        camera.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    print(
        "Camera height:",
        camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    print(
        "Requested/reported camera FPS:",
        camera.get(cv2.CAP_PROP_FPS)
    )

    return camera


# ============================================================
# 13. CAMERA CAPTURE THREAD
# ============================================================

def camera_capture_worker(
    camera,
    stop_event,
    capture_state
):

    global _latest_raw_frame
    global _latest_frame_sequence

    failed_frames = 0

    try:

        while not stop_event.is_set():

            ret, frame = camera.read()

            if not ret or frame is None:

                failed_frames += 1

                if failed_frames >= 20:

                    capture_state["error"] = (
                        "Camera capture failed"
                    )

                    stop_event.set()

                    break

                stop_event.wait(0.05)

                continue

            failed_frames = 0

            # Store only the latest raw frame.
            # No JPEG encoding.
            # No browser streaming.
            # No accumulating frame queue.

            with _latest_frame_lock:

                _latest_raw_frame = frame

                _latest_frame_sequence += 1

    except Exception as error:

        capture_state["error"] = str(error)

        print("Camera capture error:", error)

        stop_event.set()

    finally:

        camera.release()

        print("Camera capture thread stopped")


# ============================================================
# 14. DASHBOARD INSPECTION WORKER
# ============================================================

def run_dashboard_inspection(
    stop_event,
    status_callback,
    camera_index=1,
    window_seconds=5.0,
    threshold=0.70
):

    global CONFIDENCE_THRESHOLD

    previous_threshold = CONFIDENCE_THRESHOLD

    camera = None
    capture_thread = None

    capture_state = {
        "error": None
    }

    worker_error = None

    try:

        if window_seconds <= 0:

            raise ValueError(
                "Window must be greater than zero"
            )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Threshold must be between 0 and 1"
            )

        CONFIDENCE_THRESHOLD = threshold

        reset_frame_buffer()

        initialize_database()

        # ----------------------------------------------------
        # LOAD MODEL
        # ----------------------------------------------------

        status_callback({

            "status": "LOADING_MODEL",

            "camera_connected": False,

            "message": "Loading ExecuTorch model"

        })

        method, class_names = load_model()

        if stop_event.is_set():

            return

        # ----------------------------------------------------
        # OPEN CAMERA
        # ----------------------------------------------------

        status_callback({

            "status": "OPENING_CAMERA",

            "camera_connected": False,

            "message": f"Opening camera {camera_index}"

        })

        camera = open_camera(camera_index)

        # ----------------------------------------------------
        # START CAMERA CAPTURE THREAD
        # ----------------------------------------------------

        capture_thread = threading.Thread(

            target=camera_capture_worker,

            args=(
                camera,
                stop_event,
                capture_state
            ),

            name="FactoryMind-Camera-Capture",

            daemon=True

        )

        capture_thread.start()

        # ----------------------------------------------------
        # WAIT FOR FIRST RAW CAMERA FRAME
        # ----------------------------------------------------

        deadline = time.monotonic() + 5.0

        while not stop_event.is_set():

            with _latest_frame_lock:

                frame_available = (
                    _latest_raw_frame is not None
                )

            if frame_available:

                break

            if time.monotonic() >= deadline:

                raise RuntimeError(
                    "Camera opened but no raw frame received"
                )

            stop_event.wait(0.05)

        if capture_state["error"]:

            raise RuntimeError(
                capture_state["error"]
            )

        if stop_event.is_set():

            return

        status_callback({

            "status": "RUNNING",

            "camera_connected": True,

            "message": "Background AI inspection running"

        })

        print("\nFactoryMind inspection started")
        print("Browser camera preview disabled")

        # ----------------------------------------------------
        # INITIALIZE STATISTICS
        # ----------------------------------------------------

        predictions = []
        confidences = []
        inference_times = []

        window_start = time.perf_counter()

        valid_frames = 0

        latest_status = "COLLECTING"

        last_sequence = -1

        fps_start = time.perf_counter()

        fps_frame_count = 0

        inference_fps = 0.0

        last_status_update = 0.0

        # ----------------------------------------------------
        # MAIN AI INFERENCE LOOP
        # ----------------------------------------------------

        while not stop_event.is_set():

            with _latest_frame_lock:

                current_sequence = _latest_frame_sequence

                if (
                    _latest_raw_frame is not None
                    and current_sequence != last_sequence
                ):

                    frame = _latest_raw_frame

                else:

                    frame = None

            if frame is None:

                stop_event.wait(0.003)

                continue

            last_sequence = current_sequence

            # ------------------------------------------------
            # EXECUTE AI INFERENCE
            # ------------------------------------------------

            prediction, confidence, inference_time = predict(
                method,
                class_names,
                frame
            )

            predictions.append(prediction)

            confidences.append(confidence)

            inference_times.append(inference_time)

            valid_frames += 1

            fps_frame_count += 1

            current_time = time.perf_counter()

            # ------------------------------------------------
            # CALCULATE AI FPS
            # ------------------------------------------------

            fps_elapsed = current_time - fps_start

            if fps_elapsed >= 1.0:

                inference_fps = (
                    fps_frame_count / fps_elapsed
                )

                fps_start = current_time

                fps_frame_count = 0

            # ------------------------------------------------
            # UPDATE DASHBOARD METRICS
            # ------------------------------------------------

            if current_time - last_status_update >= 0.2:

                status_callback({

                    "status": "RUNNING",

                    "camera_connected": True,

                    "prediction": prediction,

                    "confidence": round(
                        confidence, 4
                    ),

                    "inference_time_ms": round(
                        inference_time, 2
                    ),

                    "fps": round(
                        inference_fps, 2
                    ),

                    "frames_in_window": valid_frames,

                    "inspection_status": latest_status,

                    "message": "Background AI inspection running"

                })

                last_status_update = current_time

            # ------------------------------------------------
            # GENERATE PERIODIC INSPECTION REPORT
            # ------------------------------------------------

            if current_time - window_start >= window_seconds:

                report = create_json_report(

                    predictions,

                    confidences,

                    inference_times,

                    window_start,

                    current_time,

                    valid_frames

                )

                if report is not None:

                    json_path = save_report_to_file(
                        report
                    )

                    save_report_to_database(
                        report
                    )

                    display_report(
                        report,
                        json_path
                    )

                    latest_status = report[
                        "inspection_status"
                    ]

                    status_callback({

                        "latest_report": report,

                        "latest_report_file": json_path.name,

                        "inspection_status": latest_status,

                        "message": "Background AI inspection running"

                    })

                predictions = []

                confidences = []

                inference_times = []

                valid_frames = 0

                window_start = time.perf_counter()

        if capture_state["error"]:

            raise RuntimeError(
                capture_state["error"]
            )

    except Exception as error:

        worker_error = str(error)

        print("\nInspection error:", error)

        status_callback({

            "status": "ERROR",

            "camera_connected": False,

            "message": worker_error

        })

        raise

    finally:

        stop_event.set()

        if capture_thread is not None:

            capture_thread.join(timeout=3.0)

        elif camera is not None:

            camera.release()

        CONFIDENCE_THRESHOLD = previous_threshold

        reset_frame_buffer()

        status_callback({

            "camera_connected": False,

            "message": (
                worker_error
                or capture_state["error"]
                or "Inspection worker stopped"
            )

        })

        print("\nFactoryMind inspection stopped")


# ============================================================
# 15. STANDALONE CAMERA INFERENCE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="FactoryMind Computer Vision"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    parser.add_argument(
        "--window",
        type=float,
        default=5.0
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.70
    )

    args = parser.parse_args()

    stop_event = threading.Event()

    latest_status = {}

    status_lock = threading.Lock()

    worker_error = []

    def update_status(status):

        with status_lock:

            latest_status.update(status)

    def inspection_worker():

        try:

            run_dashboard_inspection(

                stop_event=stop_event,

                status_callback=update_status,

                camera_index=args.camera,

                window_seconds=args.window,

                threshold=args.threshold

            )

        except Exception as error:

            worker_error.append(str(error))

            print("Inspection failed:", error)

            stop_event.set()

    worker = threading.Thread(

        target=inspection_worker,

        daemon=True

    )

    worker.start()

    print("\nFactoryMind standalone inspection")
    print("Press Q to quit")

    try:

        while not stop_event.is_set():

            with _latest_frame_lock:

                frame = _latest_raw_frame

            if frame is not None:

                cv2.imshow(
                    "FactoryMind - Live Camera",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    stop_event.set()

                    break

            else:

                stop_event.wait(0.02)

            if not worker.is_alive():

                break

    except KeyboardInterrupt:

        print("\nStopped by user")

    finally:

        stop_event.set()

        worker.join(timeout=5.0)

        cv2.destroyAllWindows()

        print("FactoryMind stopped")

    if worker_error:

        raise RuntimeError(worker_error[0])


# ============================================================
# 16. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()