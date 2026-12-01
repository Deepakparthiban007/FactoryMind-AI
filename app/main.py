
import json

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pydantic import BaseModel, Field

from app import cv_service
from app import sensor_service


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"

CV_REPORT_DIR = DATA_DIR / "cv_reports"

LLM_REPORT_DIR = PROJECT_DIR / "reports" / "llm_reports"

TEMPLATE_DIR = PROJECT_DIR / "app" / "templates"

STATIC_DIR = PROJECT_DIR / "app" / "static"

for directory in (

    CV_REPORT_DIR,
    LLM_REPORT_DIR,
    TEMPLATE_DIR,
    STATIC_DIR

):

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

_ai_report_service = None


# ==========================================================
# 2. APPLICATION LIFESPAN
# ==========================================================

@asynccontextmanager
async def lifespan(application):

    global _ai_report_service

    # Start hardware sensor service

    try:

        sensor_service.start()

        print(
            "[FactoryMind] Sensor service started."
        )

    except Exception as error:

        print(
            f"[FactoryMind] Sensor startup error: {error}"
        )

    # Start AI report service

    try:

        from factorymind_llm import FactoryMindReportService

        _ai_report_service = FactoryMindReportService()

        _ai_report_service.start()

        print(
            "[FactoryMind] AI report service started."
        )

    except Exception as error:

        _ai_report_service = None

        print(
            f"[FactoryMind] AI service startup error: {error}"
        )

    try:

        yield

    finally:

        cv_service.stop_inspection()

        sensor_service.stop()

        if _ai_report_service is not None:

            _ai_report_service.stop()

            if _ai_report_service.thread is not None:

                _ai_report_service.thread.join(
                    timeout=10
                )


# ==========================================================
# 3. FASTAPI APPLICATION
# ==========================================================

app = FastAPI(

    title="FactoryMind AI",

    description="Industrial Intelligence Platform",

    version="1.4.0",

    lifespan=lifespan

)

app.mount(

    "/static",

    StaticFiles(directory=str(STATIC_DIR)),

    name="static"

)

templates = Jinja2Templates(

    directory=str(TEMPLATE_DIR)

)


# ==========================================================
# 4. INSPECTION SETTINGS
# ==========================================================

class InspectionSettings(BaseModel):

    camera_index: int = Field(
        default=0,
        ge=0,
        le=10
    )

    window_seconds: float = Field(
        default=5.0,
        gt=0,
        le=300
    )

    threshold: float = Field(
        default=0.70,
        ge=0,
        le=1
    )


# ==========================================================
# 5. REPORT FILE HELPERS
# ==========================================================

def get_latest_file(directory, extension):

    files = list(
        directory.glob(f"*{extension}")
    )

    if not files:
        return None

    return max(

        files,

        key=lambda file: file.stat().st_mtime

    )


def get_latest_cv_report():

    latest_file = get_latest_file(
        CV_REPORT_DIR,
        ".json"
    )

    if latest_file is None:
        return None

    try:

        with latest_file.open(
            "r",
            encoding="utf-8"
        ) as handle:

            return json.load(handle)

    except (json.JSONDecodeError, OSError) as error:

        print(f"CV report read error: {error}")

        return None


def get_latest_llm_report():

    latest_file = get_latest_file(
        LLM_REPORT_DIR,
        ".txt"
    )

    if latest_file is None:
        return None

    try:

        return {

            "filename": latest_file.name,

            "content": latest_file.read_text(
                encoding="utf-8"
            ),

            "updated_at": datetime.fromtimestamp(
                latest_file.stat().st_mtime
            ).astimezone().isoformat()

        }

    except OSError as error:

        print(f"LLM report read error: {error}")

        return None


# ==========================================================
# 6. DASHBOARD PAGE
# ==========================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):

    return templates.TemplateResponse(

        name="index.html",

        request=request,

        context={}

    )


# ==========================================================
# 7. SYSTEM STATUS API
# ==========================================================

@app.get("/api/status")
async def system_status():

    cv_data = get_latest_cv_report()

    inspection = cv_service.get_status()

    summary = (

        cv_data.get("inspection_summary", {})

        if cv_data else {}

    )

    statistics = {

        "total_frames": summary.get(
            "total_frames", 0
        ),

        "ok": summary.get(
            "ok_predictions", 0
        ),

        "defects": summary.get(
            "defect_predictions", 0
        ),

        "uncertain": summary.get(
            "uncertain_predictions", 0
        ),

        "ok_percentage": summary.get(
            "ok_percentage", 0
        ),

        "defect_percentage": summary.get(
            "defect_percentage", 0
        ),

        "uncertain_percentage": summary.get(
            "uncertain_percentage", 0
        )

    }

    ai_status = (

        _ai_report_service.get_status()

        if _ai_report_service is not None

        else {

            "status": "UNAVAILABLE",

            "model_loaded": False,

            "message": "AI service not initialized",

            "error": None

        }

    )

    return {

        "system": "FactoryMind AI",

        "status": "ONLINE",

        "updated_at": datetime.now().astimezone().isoformat(),

        "inspection": inspection,

        "statistics": statistics,

        "latest_cv_report": cv_data,

        "latest_llm_report": get_latest_llm_report(),

        "ai_report_service": ai_status,

        "sensors": sensor_service.get_status()

    }


# ==========================================================
# 8. SENSOR API
# ==========================================================

@app.get("/api/sensors")
async def sensors():

    return sensor_service.get_status()


# ==========================================================
# 9. START INSPECTION API
# ==========================================================

@app.post("/api/inspection/start")
async def start_inspection(settings: InspectionSettings):

    started = cv_service.start_inspection(

        camera_index=settings.camera_index,

        window_seconds=settings.window_seconds,

        threshold=settings.threshold

    )

    if not started:

        return {

            "success": False,

            "message": "Inspection is already running",

            "inspection": cv_service.get_status()

        }

    return {

        "success": True,

        "message": "Inspection starting",

        "inspection": cv_service.get_status()

    }


# ==========================================================
# 10. STOP INSPECTION API
# ==========================================================

@app.post("/api/inspection/stop")
async def stop_inspection():

    stopped = cv_service.stop_inspection()

    return {

        "success": stopped,

        "message": (

            "Stop requested"

            if stopped

            else "Inspection is not running"

        ),

        "inspection": cv_service.get_status()

    }


# ==========================================================
# 11. REPORTS API
# ==========================================================

@app.get("/api/reports")
async def reports():

    return {

        "latest_cv_report": get_latest_cv_report(),

        "latest_llm_report": get_latest_llm_report()

    }


# ==========================================================
# 12. HEALTH API
# ==========================================================

@app.get("/api/health")
async def health():

    return {

        "status": "healthy",

        "application": "FactoryMind AI",

        "ai_report_service": (

            _ai_report_service.get_status()

            if _ai_report_service is not None

            else {"status": "UNAVAILABLE"}

        ),

        "sensors": sensor_service.get_status()

    }
