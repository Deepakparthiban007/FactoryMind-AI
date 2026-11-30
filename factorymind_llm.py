
"""
FactoryMind AI background report service.

Loads FAISS, the local embedding model and Qwen once in a background
thread, then watches data/cv_reports for new or changed CV JSON reports.
Can also be run directly: python factorymind_llm.py
"""

import json
import threading
import time
from datetime import datetime
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from optimum.executorch import ExecuTorchModelForCausalLM


BASE_DIR = Path(__file__).resolve().parent
CV_DIR = BASE_DIR / "data" / "cv_reports"
VECTOR_DIR = BASE_DIR / "data" / "vector_store"
INDEX_PATH = VECTOR_DIR / "factorymind.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"
EMBEDDING_DIR = BASE_DIR / "models" / "embeddings"
LLM_DIR = BASE_DIR / "models" / "llm"
REPORT_DIR = BASE_DIR / "reports" / "llm_reports"
STATE_FILE = BASE_DIR / "data" / "factorymind_processed.json"

TOP_K = 5
POLL_INTERVAL = 3
MAX_SEQ_LEN = 2048


class FactoryMindReportService:

    def __init__(self):

        self.stop_event = threading.Event()
        self.thread = None
        self.lock = threading.Lock()

        self.status = {
            "status": "STOPPED",
            "model_loaded": False,
            "last_processed_file": None,
            "last_report_file": None,
            "last_success_at": None,
            "message": "AI report service not started",
            "error": None,
        }

        self.index = None
        self.metadata = []
        self.embedding_model = None
        self.tokenizer = None
        self.model = None

        self.processed_reports = self._load_state()

        for directory in (CV_DIR, REPORT_DIR, STATE_FILE.parent):
            directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------
    # STATUS
    # ------------------------------------------------------

    def _set_status(self, **values):

        with self.lock:
            self.status.update(values)

    def get_status(self):

        with self.lock:
            return dict(self.status)

    # ------------------------------------------------------
    # PROCESSED REPORT STATE
    # ------------------------------------------------------

    def _load_state(self):

        if not STATE_FILE.exists():
            return {}

        try:
            data = json.loads(
                STATE_FILE.read_text(encoding="utf-8")
            )

            return data if isinstance(data, dict) else {}

        except (OSError, json.JSONDecodeError):
            return {}

    def _save_state(self):

        temporary = STATE_FILE.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(self.processed_reports, indent=4),
            encoding="utf-8",
        )

        temporary.replace(STATE_FILE)

    # ------------------------------------------------------
    # START / STOP
    # ------------------------------------------------------

    def start(self):

        if self.thread is not None and self.thread.is_alive():
            return False

        self.stop_event.clear()

        self._set_status(
            status="STARTING",
            message="Starting AI report service; loading local models",
            error=None,
        )

        self.thread = threading.Thread(
            target=self._run,
            name="FactoryMind-AI-Report-Service",
            daemon=True,
        )

        self.thread.start()

        return True

    def stop(self):

        self.stop_event.set()

        self._set_status(
            status="STOPPING",
            message="AI report service stopping",
        )

    # ------------------------------------------------------
    # LOAD MODELS AND KNOWLEDGE DATABASE
    # ------------------------------------------------------

    def _load_resources(self):

        self._set_status(
            status="LOADING_MODELS",
            message="Loading FAISS knowledge base",
        )

        if not INDEX_PATH.exists() or not METADATA_PATH.exists():

            raise FileNotFoundError(
                "FAISS index or metadata not found. "
                "Run ingest_knowledge.py first."
            )

        self.index = faiss.read_index(str(INDEX_PATH))

        self.metadata = json.loads(
            METADATA_PATH.read_text(encoding="utf-8")
        )

        if isinstance(self.metadata, dict):

            self.metadata = self.metadata.get(
                "chunks",
                self.metadata.get("metadata", [])
            )

        if self.index.ntotal != len(self.metadata):

            raise ValueError(
                f"FAISS vectors ({self.index.ntotal}) do not match "
                f"metadata chunks ({len(self.metadata)})."
            )

        self._set_status(
            message=f"Loading embedding model ({self.index.ntotal} chunks)",
        )

        cache_dir = (
            EMBEDDING_DIR
            / "models--sentence-transformers--all-MiniLM-L6-v2"
            / "snapshots"
        )

        if not cache_dir.exists():

            raise FileNotFoundError(
                f"Embedding model snapshots not found: {cache_dir}"
            )

        snapshots = [
            p for p in cache_dir.iterdir()
            if p.is_dir() and (p / "modules.json").exists()
        ]

        if not snapshots:

            raise FileNotFoundError(
                "No valid embedding model snapshot found."
            )

        model_path = max(
            snapshots,
            key=lambda p: p.stat().st_mtime
        )

        self.embedding_model = SentenceTransformer(
            str(model_path),
            local_files_only=True,
        )

        self._set_status(
            message="Loading local Qwen ExecuTorch model"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(LLM_DIR),
            local_files_only=True,
        )

        self.model = ExecuTorchModelForCausalLM.from_pretrained(
            str(LLM_DIR),
            export=False,
        )

        self._set_status(
            status="RUNNING",
            model_loaded=True,
            message="AI report service ready; watching for CV reports",
            error=None,
        )

        print("[FactoryMind] Qwen model loaded successfully.")
        print("[FactoryMind] FAISS database loaded:", self.index.ntotal)

    # ------------------------------------------------------
    # WAIT UNTIL CV JSON IS FULLY WRITTEN
    # ------------------------------------------------------

    @staticmethod
    def _wait_for_stable_file(file_path):

        previous_size = -1
        stable_checks = 0

        for _ in range(30):

            if not file_path.exists():

                time.sleep(1)
                continue

            try:

                current_size = file_path.stat().st_size

            except OSError:

                time.sleep(1)
                continue

            if current_size > 0 and current_size == previous_size:

                stable_checks += 1

            else:

                stable_checks = 0

            if stable_checks >= 2:

                return True

            previous_size = current_size

            time.sleep(1)

        return False

    # ------------------------------------------------------
    # READ CV REPORT
    # ------------------------------------------------------

    @staticmethod
    def _read_cv_report(file_path):

        with file_path.open("r", encoding="utf-8") as handle:

            report = json.load(handle)

        summary = report.get("inspection_summary", {})
        statistics = report.get("prediction_statistics", {})
        quality = report.get("data_quality", {})

        total = int(summary.get("total_frames", 0))
        ok = int(summary.get("ok_predictions", 0))
        defect = int(summary.get("defect_predictions", 0))
        uncertain = int(summary.get("uncertain_predictions", 0))

        if total <= 0:

            raise ValueError("CV report has no valid frames.")

        if ok + defect + uncertain != total:

            raise ValueError(
                "CV prediction counts do not match total frames."
            )

        return {

            "timestamp": report.get(
                "timestamp", "Unknown"
            ),

            "observation_window_seconds": report.get(
                "observation_window_seconds", "Unknown"
            ),

            "total_frames": total,

            "ok_predictions": ok,

            "defect_predictions": defect,

            "uncertain_predictions": uncertain,

            "ok_percentage": round(
                ok / total * 100, 2
            ),

            "defect_percentage": round(
                defect / total * 100, 2
            ),

            "uncertain_percentage": round(
                uncertain / total * 100, 2
            ),

            "average_confidence": statistics.get(
                "average_confidence", "Unknown"
            ),

            "average_inference_time_ms": statistics.get(
                "average_inference_time_ms", "Unknown"
            ),

            "dominant_prediction": report.get(
                "dominant_prediction", "Unknown"
            ),

            "inspection_status": report.get(
                "inspection_status", "UNKNOWN"
            ),

            "camera_connected": quality.get(
                "camera_connected", "Unknown"
            ),

            "valid_frames": quality.get(
                "valid_frames", total
            ),
        }

    # ------------------------------------------------------
    # RETRIEVE DOCUMENTS FROM FAISS
    # ------------------------------------------------------

    def _retrieve_documents(self, cv_data):

        query = (
            "Manufacturing product quality inspection, "
            "visual defect identification, inspection procedures, "
            "quality control and documented corrective actions. "
            f"Observed CV prediction: "
            f"{cv_data['dominant_prediction']}. "
            f"Inspection status: {cv_data['inspection_status']}."
        )

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            TOP_K
        )

        documents = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0 or idx >= len(self.metadata):
                continue

            item = self.metadata[idx]

            text = (
                item.get("text")
                or item.get("chunk_text")
                or item.get("content")
                or ""
            )

            source = (
                item.get("source")
                or item.get("source_file")
                or item.get("filename")
                or "Unknown document"
            )

            page = item.get(
                "page",
                item.get("page_number", "Unknown")
            )

            if text.strip():

                documents.append({

                    "text": text,

                    "source": source,

                    "page": page,

                    "score": float(score),

                })

        return documents

    # ------------------------------------------------------
    # GENERATE QWEN ANALYSIS
    # ------------------------------------------------------

    def _generate_analysis(self, cv_data, documents):

        context_parts = []

        for number, doc in enumerate(documents, start=1):

            context_parts.append(

                f"DOCUMENT {number}\n"
                f"Source: {doc['source']}\n"
                f"Page: {doc['page']}\n"
                f"Content:\n{doc['text']}\n"
                "--------------------------------"

            )

        context = (
            "\n\n".join(context_parts)
            or "No relevant documents retrieved."
        )

        prompt = f"""
You are FactoryMind AI, an industrial quality and maintenance documentation assistant.

You have received:
1. Computer vision inspection observations.
2. Retrieved factory documentation.

Analyze them carefully.

COMPUTER VISION OBSERVATIONS:
{json.dumps(cv_data, indent=4)}

RETRIEVED DOCUMENT CONTEXT:
{context}

STRICT RULES:

1. Treat CV results as observations, not confirmed physical product counts. Frames may contain repeated views of the same product.

2. Uncertain predictions are not confirmed defects.

3. Do not invent sensor measurements, machine faults, root causes or machine operating conditions.

4. Do not claim that a CV defect was caused by a machine fault unless evidence establishes that link.

5. Use documentation only when relevant to the observed inspection information.

6. Distinguish documented facts, interpretations, hypotheses and recommendations.

7. Do not invent maintenance procedures, safety thresholds or manufacturer specifications.

8. If documentation does not contain relevant information, explicitly say so.

9. Include document names and page numbers when referring to retrieved information.

10. Keep the report concise and practical.

GENERATE THE REPORT USING THESE SECTIONS:

FACTORYMIND AI REPORT

1. INSPECTION SUMMARY
Summarize the supplied CV statistics.

2. QUALITY OBSERVATIONS
Describe what the CV system actually observed.

3. DOCUMENTATION FINDINGS
Summarize relevant retrieved document information. Mention sources and pages.

4. MAINTENANCE INTERPRETATION
Explain whether retrieved documents provide relevant maintenance guidance. Do not claim a machine fault has been diagnosed.

5. RECOMMENDED ACTIONS
Provide evidence-based next steps. Identify recommendations that require human verification.

6. DATA LIMITATIONS
Mention missing data and uncertainty.

7. FINAL STATUS
Give a cautious summary based only on available evidence.

REPORT:
"""

        response = self.model.text_generation(

            tokenizer=self.tokenizer,

            prompt=prompt,

            max_seq_len=MAX_SEQ_LEN,

        )

        if isinstance(response, dict):

            response = response.get(
                "generated_text",
                str(response)
            )

        return str(response)

    # ------------------------------------------------------
    # SAVE AI REPORT
    # ------------------------------------------------------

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

        with report_path.open("w", encoding="utf-8") as handle:

            handle.write("=" * 70 + "\n")
            handle.write("FACTORYMIND AI - COMBINED REPORT\n")
            handle.write("=" * 70 + "\n\n")

            handle.write(
                f"CV source file: {file_path.name}\n\n"
            )

            handle.write(
                "PYTHON-CALCULATED CV STATISTICS\n"
            )

            handle.write("-" * 70 + "\n")

            handle.write(
                json.dumps(cv_data, indent=4)
            )

            handle.write("\n\nQWEN GENERATED ANALYSIS\n")

            handle.write("-" * 70 + "\n")

            handle.write(analysis)

            handle.write("\n\nRETRIEVED DOCUMENT SOURCES\n")

            handle.write("-" * 70 + "\n")

            if documents:

                for number, doc in enumerate(
                    documents,
                    start=1
                ):

                    handle.write(
                        f"{number}. {doc['source']} | "
                        f"Page: {doc['page']} | "
                        f"Similarity: {doc['score']:.4f}\n"
                    )

            else:

                handle.write(
                    "No documents retrieved.\n"
                )

        return report_path

    # ------------------------------------------------------
    # PROCESS ONE CV REPORT
    # ------------------------------------------------------

    def _process_report(self, file_path):

        self._set_status(

            status="PROCESSING",

            last_processed_file=file_path.name,

            message=f"Generating AI analysis for {file_path.name}",

            error=None,

        )

        cv_data = self._read_cv_report(file_path)

        documents = self._retrieve_documents(cv_data)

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

    # ------------------------------------------------------
    # MONITOR CV REPORT DIRECTORY
    # ------------------------------------------------------

    def _monitor_loop(self):

        while not self.stop_event.is_set():

            try:

                files = sorted(

                    CV_DIR.glob("*.json"),

                    key=lambda path: path.stat().st_mtime

                )

                for file_path in files:

                    if self.stop_event.is_set():
                        break

                    try:

                        file_key = str(file_path.resolve())

                        current_mtime = file_path.stat().st_mtime

                        if (
                            self.processed_reports.get(file_key)
                            == current_mtime
                        ):
                            continue

                        if not self._wait_for_stable_file(file_path):
                            continue

                        report_path = self._process_report(
                            file_path
                        )

                        # Mark processed only after saving the AI report.
                        self.processed_reports[file_key] = (
                            file_path.stat().st_mtime
                        )

                        self._save_state()

                        self._set_status(

                            status="RUNNING",

                            last_report_file=report_path.name,

                            last_success_at=datetime.now().astimezone().isoformat(),

                            message=(
                                f"Latest AI report generated: "
                                f"{report_path.name}"
                            ),

                            error=None,

                        )

                        print(
                            f"[FactoryMind] Generated AI report: "
                            f"{report_path}"
                        )

                    except Exception as error:

                        self._set_status(

                            status="ERROR",

                            message=(
                                f"Could not process {file_path.name}; "
                                f"will retry"
                            ),

                            error=str(error),

                        )

                        print(
                            f"[FactoryMind] Report processing error: "
                            f"{error}"
                        )

                self.stop_event.wait(POLL_INTERVAL)

            except Exception as error:

                self._set_status(

                    status="ERROR",

                    message=(
                        "AI report monitor encountered an error; retrying"
                    ),

                    error=str(error),

                )

                print(
                    f"[FactoryMind] Monitor error: {error}"
                )

                self.stop_event.wait(POLL_INTERVAL)

        self._set_status(
            status="STOPPED",
            message="AI report service stopped",
        )

    # ------------------------------------------------------
    # BACKGROUND SERVICE ENTRY
    # ------------------------------------------------------

    def _run(self):

        try:

            self._load_resources()

            if not self.stop_event.is_set():

                self._monitor_loop()

        except Exception as error:

            self._set_status(

                status="ERROR",

                model_loaded=False,

                message="AI report service failed to start",

                error=str(error),

            )

            print(
                f"[FactoryMind] Startup error: {error}"
            )


# ----------------------------------------------------------
# STANDALONE EXECUTION
# ----------------------------------------------------------

if __name__ == "__main__":

    service = FactoryMindReportService()

    service.start()

    try:

        while service.thread and service.thread.is_alive():

            time.sleep(1)

    except KeyboardInterrupt:

        service.stop()

        if service.thread:

            service.thread.join(timeout=10)
