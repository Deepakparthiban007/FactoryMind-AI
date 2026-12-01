
import os

os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import time
import threading
import torch

from pathlib import Path
from datetime import datetime

from embedding_engine import get_embedding_engine
from llm_engine import get_llm_engine


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

CV_DIR = BASE_DIR / "data" / "cv_reports"

REPORT_DIR = BASE_DIR / "reports" / "llm_reports"

STATE_PATH = (
    BASE_DIR / "data" / "factorymind_pi_processed.json"
)

CV_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

POLL_INTERVAL = 3

AI_REPORT_INTERVAL = 120

TOP_K = 2

MAX_DOCUMENT_TOKENS = 100

MAX_NEW_TOKENS = 96


# ==========================================================
# FACTORYMIND AI REPORT SERVICE
# ==========================================================

class FactoryMindReportService:

    def __init__(self):

        self.thread = None

        self.stop_event = threading.Event()

        self.lock = threading.RLock()

        self.embedding_engine = None

        self.llm_engine = None

        self.processed_reports = {}

        self.last_generation_started = None

        self.status = {

            "status": "STOPPED",

            "model_loaded": False,

            "embedding_loaded": False,

            "message": "AI report service not started",

            "error": None,

            "last_processed_file": None,

            "last_report_file": None,

            "last_success_at": None,

            "generation_time_seconds": None,

            "retrieval_time_seconds": None,

            "reports_generated": 0,

            "knowledge_chunks": 0,

            "report_interval_seconds": AI_REPORT_INTERVAL,

        }

    # ======================================================
    # STATUS MANAGEMENT
    # ======================================================

    def _set_status(self, **values):

        with self.lock:

            self.status.update(values)

    def get_status(self):

        with self.lock:

            return dict(self.status)

    # ======================================================
    # START SERVICE
    # ======================================================

    def start(self):

        with self.lock:

            if self.thread and self.thread.is_alive():

                return False

            self.stop_event.clear()

            self._set_status(

                status="STARTING",

                message="Initializing AI report service",

                error=None

            )

            self.thread = threading.Thread(

                target=self._run,

                name="FactoryMind-AI-Reports",

                daemon=True

            )

            self.thread.start()

            return True

    # ======================================================
    # STOP SERVICE
    # ======================================================

    def stop(self):

        self.stop_event.set()

        self._set_status(

            status="STOPPING",

            message="Stopping AI report service"

        )

        return True

    # ======================================================
    # LOAD PROCESSING STATE
    # ======================================================

    def _load_state(self):

        if not STATE_PATH.exists():

            self.processed_reports = {}

            return

        try:

            with STATE_PATH.open(

                "r", encoding="utf-8"

            ) as handle:

                state = json.load(handle)

            self.processed_reports = (

                state if isinstance(state, dict) else {}

            )

        except (OSError, ValueError):

            self.processed_reports = {}

    def _save_state(self):

        temporary_path = STATE_PATH.with_suffix(".tmp")

        temporary_path.write_text(

            json.dumps(

                self.processed_reports,

                indent=2

            ),

            encoding="utf-8"

        )

        temporary_path.replace(STATE_PATH)

    # ======================================================
    # LOAD AI RESOURCES
    # ======================================================

    def _load_resources(self):

        torch.set_num_threads(2)

        self._load_state()

        self._set_status(

            status="LOADING_MODEL",

            message="Loading ExecuTorch MiniLM embedding model"

        )

        self.embedding_engine = get_embedding_engine()

        self._set_status(

            embedding_loaded=True,

            knowledge_chunks=int(

                self.embedding_engine.index.ntotal

            ),

            message="Loading quantized Qwen native runner"

        )

        self.llm_engine = get_llm_engine()

        self._set_status(

            status="RUNNING",

            model_loaded=True,

            message="AI report service ready",

            error=None

        )

        print("[FactoryMind] AI resources initialized")

        print(

            "[FactoryMind] Knowledge chunks:",

            self.embedding_engine.index.ntotal

        )

    # ======================================================
    # READ AND VALIDATE CV REPORT
    # ======================================================

    @staticmethod
    def _read_cv_report(file_path):

        with file_path.open(

            "r", encoding="utf-8"

        ) as handle:

            report = json.load(handle)

        summary = report.get("inspection_summary", {})

        statistics = report.get("prediction_statistics", {})

        quality = report.get("data_quality", {})

        total = int(summary.get("total_frames", 0))

        ok = int(summary.get("ok_predictions", 0))

        defect = int(summary.get("defect_predictions", 0))

        uncertain = int(summary.get("uncertain_predictions", 0))

        if total <= 0:

            raise ValueError("No valid inspection frames")

        if min(ok, defect, uncertain) < 0:

            raise ValueError("Negative prediction count")

        if ok + defect + uncertain != total:

            raise ValueError("Invalid CV prediction counts")

        return {

            "timestamp": report.get("timestamp"),

            "observation_window_seconds": report.get(

                "observation_window_seconds"

            ),

            "total_frames": total,

            "ok_predictions": ok,

            "defect_predictions": defect,

            "uncertain_predictions": uncertain,

            "ok_percentage": round(ok / total * 100, 2),

            "defect_percentage": round(

                defect / total * 100, 2

            ),

            "uncertain_percentage": round(

                uncertain / total * 100, 2

            ),

            "average_confidence": statistics.get(

                "average_confidence"

            ),

            "average_inference_time_ms": statistics.get(

                "average_inference_time_ms"

            ),

            "inspection_status": report.get(

                "inspection_status", "UNKNOWN"

            ),

            "dominant_prediction": report.get(

                "dominant_prediction", "UNKNOWN"

            ),

            "camera_connected": quality.get(

                "camera_connected"

            )

        }

    # ======================================================
    # BUILD KNOWLEDGE QUERY
    # ======================================================

    @staticmethod
    def _build_query(cv_data):

        if cv_data["defect_predictions"] > 0:

            return (

                "Metal casting surface defects, "

                "visual quality inspection, "

                "verification of suspected casting defects "

                "and product quality control."

            )

        if cv_data["uncertain_predictions"] > 0:

            return (

                "Visual inspection uncertainty, "

                "inspection reliability and "

                "manual quality verification."

            )

        return (

            "Industrial product quality inspection, "

            "casting quality assurance and "

            "routine inspection practices."

        )

    # ======================================================
    # RETRIEVE DOCUMENTS
    # ======================================================

    def _retrieve_documents(self, cv_data):

        query = self._build_query(cv_data)

        start = time.perf_counter()

        documents = self.embedding_engine.retrieve(

            query,

            top_k=TOP_K

        )

        elapsed = time.perf_counter() - start

        self._set_status(

            retrieval_time_seconds=round(elapsed, 3)

        )

        return documents

    # ======================================================
    # GENERATE AI ANALYSIS
    # ======================================================

    def _generate_analysis(self, cv_data, documents):

        context_parts = []

        for number, doc in enumerate(documents, 1):

            content = self.llm_engine.truncate_text(

                doc["text"],

                MAX_DOCUMENT_TOKENS

            )

            context_parts.append(

                f"[{number}] "

                f"{doc['source']}, "

                f"page {doc['page']}\n"

                f"{content}"

            )

        context = "\n\n".join(context_parts)

        if not context:

            context = "No documents retrieved."

        # Keep the prompt compact for Raspberry Pi.

        observation = (

            f"Frames: {cv_data['total_frames']}\n"

            f"OK predictions: "

            f"{cv_data['ok_predictions']}\n"

            f"Defect predictions: "

            f"{cv_data['defect_predictions']}\n"

            f"Uncertain predictions: "

            f"{cv_data['uncertain_predictions']}\n"

            f"Inspection status: "

            f"{cv_data['inspection_status']}"

        )

        system_prompt = (

            "You are FactoryMind AI. "

            "Analyze frame-level inspection predictions. "

            "Frames are not unique products. "

            "Uncertain predictions are not confirmed defects. "

            "Do not diagnose machine faults or invent causes, "

            "sensor readings, thresholds or procedures. "

            "Use documents only if relevant. "

            "Cite document numbers for documented claims. "

            "If evidence is insufficient, say so. "

            "Give three short sentences, under 45 words."

        )

        user_prompt = (

            f"INSPECTION:\n{observation}\n\n"

            f"DOCUMENTS:\n{context}\n\n"

            "Provide a quality observation, "

            "a verification action and a limitation. "

            "Do not repeat all numerical statistics."

        )

        analysis = self.llm_engine.generate(

            user_prompt=user_prompt,

            system_prompt=system_prompt,

            max_new_tokens=MAX_NEW_TOKENS

        )

        self._set_status(

            generation_time_seconds=round(

                self.llm_engine.last_generation_time, 2

            )

        )

        return analysis

    # ======================================================
    # DETERMINISTIC QUALITY OBSERVATION
    # ======================================================

    @staticmethod
    def _quality_observation(cv_data):

        if cv_data["defect_predictions"] > 0:

            return (

                "The vision model produced suspected defect "

                "predictions. Physical inspection is required "

                "to confirm actual product defects."

            )

        if cv_data["uncertain_predictions"] > 0:

            return (

                "No defect-class predictions were recorded, "

                "but uncertain predictions require verification."

            )

        return (

            "All recorded frames were classified as OK. "

            "This does not establish that every product "

            "is defect-free."

        )

    # ======================================================
    # SAVE FINAL REPORT
    # ======================================================

    def _save_report(

        self,

        file_path,

        cv_data,

        documents,

        analysis

    ):

        timestamp = datetime.now().strftime(

            "%Y%m%d_%H%M%S_%f"

        )

        report_path = REPORT_DIR / (

            f"factorymind_{timestamp}.txt"

        )

        lines = [

            "=" * 65,

            "FACTORYMIND AI",

            "INDUSTRIAL QUALITY INSPECTION REPORT",

            "=" * 65,

            "",

            f"Generated: "

            f"{datetime.now().astimezone().isoformat()}",

            f"Source CV report: {file_path.name}",

            f"Observation timestamp: {cv_data['timestamp']}",

            "",

            "1. VERIFIED INSPECTION STATISTICS",

            "-" * 65,

            f"Observation window: "

            f"{cv_data['observation_window_seconds']} seconds",

            f"Total frames: {cv_data['total_frames']}",

            f"OK predictions: {cv_data['ok_predictions']} "

            f"({cv_data['ok_percentage']:.2f}%)",

            f"Defect predictions: "

            f"{cv_data['defect_predictions']} "

            f"({cv_data['defect_percentage']:.2f}%)",

            f"Uncertain predictions: "

            f"{cv_data['uncertain_predictions']} "

            f"({cv_data['uncertain_percentage']:.2f}%)",

            f"Average confidence: "

            f"{cv_data['average_confidence']}",

            f"Average CV inference latency: "

            f"{cv_data['average_inference_time_ms']} ms",

            f"Inspection status: "

            f"{cv_data['inspection_status']}",

            "",

            "2. QUALITY OBSERVATION",

            "-" * 65,

            self._quality_observation(cv_data),

            "",

            "3. AI-GENERATED ANALYSIS (UNVERIFIED)",

            "-" * 65,

            analysis,

            "",

            "4. RETRIEVED DOCUMENT SOURCES",

            "-" * 65

        ]

        if documents:

            for number, doc in enumerate(documents, 1):

                lines.append(

                    f"[{number}] {doc['source']} | "

                    f"Page: {doc['page']} | "

                    f"Similarity: {doc['score']:.4f}"

                )

        else:

            lines.append("No documents retrieved.")

        lines.extend([

            "",

            "Retrieved sources are candidates for reference.",

            "They do not independently validate AI claims.",

            "",

            "5. DATA LIMITATIONS",

            "-" * 65,

            "Predictions represent frames, not unique products.",

            "Uncertain predictions are not confirmed defects.",

            "No machine fault or root cause has been diagnosed.",

            "No sensor measurements are included.",

            "AI recommendations require human verification.",

            "",

            "6. MODEL PERFORMANCE",

            "-" * 65,

            f"Retrieval time: "

            f"{self.status['retrieval_time_seconds']} seconds",

            f"LLM generation time: "

            f"{self.status['generation_time_seconds']} seconds",

            "CV: MobileNetV3-Small",

            "Embedding: all-MiniLM-L6-v2",

            "LLM: Qwen2.5-0.5B-Instruct (quantized V2)",

            "Runtime: ExecuTorch",

            "Backend: XNNPACK",

            "Processing: Local / Offline",

            "",

            "=" * 65

        ])

        # Atomic write prevents dashboard partial reads.

        temporary_path = report_path.with_suffix(".tmp")

        temporary_path.write_text(

            "\n".join(lines),

            encoding="utf-8"

        )

        temporary_path.replace(report_path)

        return report_path

    # ======================================================
    # PROCESS SINGLE CV REPORT
    # ======================================================

    def _process_report(self, file_path):

        cv_data = self._read_cv_report(file_path)

        self._set_status(

            status="PROCESSING",

            last_processed_file=file_path.name,

            message="Retrieving factory knowledge",

            error=None

        )

        documents = self._retrieve_documents(cv_data)

        if self.stop_event.is_set():

            return None

        self._set_status(

            message="Generating Qwen AI analysis"

        )

        analysis = self._generate_analysis(

            cv_data,

            documents

        )

        report_path = self._save_report(

            file_path,

            cv_data,

            documents,

            analysis

        )

        return report_path

    # ======================================================
    # SELECT LATEST CV REPORT
    # ======================================================

    @staticmethod
    def _get_latest_cv_report():

        files = list(CV_DIR.glob("*.json"))

        if not files:

            return None

        return max(

            files,

            key=lambda path: (

                path.stat().st_mtime_ns,

                path.name

            )

        )

    # ======================================================
    # BACKLOG-AWARE MONITOR
    # ======================================================

    def _monitor_loop(self):

        while not self.stop_event.is_set():

            try:

                now = time.monotonic()

                if self.last_generation_started is not None:

                    elapsed = (

                        now - self.last_generation_started

                    )

                    if elapsed < AI_REPORT_INTERVAL:

                        remaining = int(

                            AI_REPORT_INTERVAL - elapsed

                        )

                        self._set_status(

                            status="RUNNING",

                            message=(

                                f"Next AI report in "

                                f"approximately {remaining}s"

                            )

                        )

                        self.stop_event.wait(POLL_INTERVAL)

                        continue

                latest_file = self._get_latest_cv_report()

                if latest_file is None:

                    self._set_status(

                        status="RUNNING",

                        message="Waiting for CV inspection data"

                    )

                    self.stop_event.wait(POLL_INTERVAL)

                    continue

                file_key = latest_file.name

                file_mtime = latest_file.stat().st_mtime_ns

                if (

                    self.processed_reports.get(file_key)

                    == file_mtime

                ):

                    self._set_status(

                        status="RUNNING",

                        message="Waiting for new CV inspection data"

                    )

                    self.stop_event.wait(POLL_INTERVAL)

                    continue

                # Process only the latest report.
                # Do not queue every historical CV report.

                self.last_generation_started = time.monotonic()

                report_path = self._process_report(

                    latest_file

                )

                if report_path is None:

                    continue

                self.processed_reports[file_key] = file_mtime

                self._save_state()

                with self.lock:

                    count = (

                        self.status["reports_generated"] + 1

                    )

                self._set_status(

                    status="RUNNING",

                    reports_generated=count,

                    last_report_file=report_path.name,

                    last_success_at=(

                        datetime.now().astimezone().isoformat()

                    ),

                    message="AI report generated successfully",

                    error=None

                )

                print(

                    "[FactoryMind] Generated report:",

                    report_path

                )

            except Exception as error:

                self._set_status(

                    status="ERROR",

                    message="AI report processing failed",

                    error=str(error)

                )

                print(

                    "[FactoryMind] Processing error:",

                    error

                )

                self.stop_event.wait(10)

            self.stop_event.wait(POLL_INTERVAL)

    # ======================================================
    # BACKGROUND SERVICE ENTRY
    # ======================================================

    def _run(self):

        try:

            self._load_resources()

            if not self.stop_event.is_set():

                self._monitor_loop()

        except Exception as error:

            self._set_status(

                status="ERROR",

                model_loaded=False,

                message="AI report service failed",

                error=str(error)

            )

            print("[FactoryMind] Service error:", error)

        finally:

            if self.stop_event.is_set():

                self._set_status(

                    status="STOPPED",

                    message="AI report service stopped"

                )


# ==========================================================
# STANDALONE EXECUTION
# ==========================================================

if __name__ == "__main__":

    print("=" * 65)

    print("FACTORYMIND AI - AUTOMATIC REPORT SERVICE")

    print("=" * 65)

    service = FactoryMindReportService()

    service.start()

    try:

        while service.thread and service.thread.is_alive():

            time.sleep(1)

    except KeyboardInterrupt:

        print("\nStopping AI report service...")

        service.stop()

        if service.thread:

            # Allow an active inference to finish safely.

            service.thread.join()

        print("AI report service stopped.")
