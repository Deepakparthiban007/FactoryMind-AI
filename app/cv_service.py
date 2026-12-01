
"""Background webcam inspection worker for the FactoryMind dashboard."""

import threading


_lock = threading.Lock()

_worker = None
_stop_event = None


_status = {

    "status": "STOPPED",

    "camera_connected": False,

    "prediction": "N/A",

    "confidence": 0,

    "inference_time_ms": 0,

    "fps": 0,

    "frames_in_window": 0,

    "inspection_status": "NO DATA",

    "latest_report": None,

    "latest_report_file": None,

    "message": "Inspection not started",

}


# ----------------------------------------------------------
# UPDATE STATUS
# ----------------------------------------------------------

def update_status(values):

    with _lock:

        _status.update(values)


# ----------------------------------------------------------
# GET STATUS
# ----------------------------------------------------------

def get_status():

    with _lock:

        return dict(_status)


# ----------------------------------------------------------
# INSPECTION WORKER
# ----------------------------------------------------------

def _inspection_worker(
    stop_event,
    camera_index,
    window_seconds,
    threshold
):

    try:

        # Import only when inspection is requested.
        import infrencing

        infrencing.run_dashboard_inspection(

            stop_event=stop_event,

            status_callback=update_status,

            camera_index=camera_index,

            window_seconds=window_seconds,

            threshold=threshold,

        )

        update_status({

            "status": "STOPPED",

            "camera_connected": False,

            "message": "Inspection stopped",

        })

    except Exception as error:

        update_status({

            "status": "ERROR",

            "camera_connected": False,

            "message": str(error),

        })


# ----------------------------------------------------------
# START INSPECTION
# ----------------------------------------------------------

def start_inspection(
    camera_index=0,
    window_seconds=5.0,
    threshold=0.70
):

    global _worker, _stop_event

    with _lock:

        if _worker is not None and _worker.is_alive():

            return False

        _stop_event = threading.Event()

        _status.update({

            "status": "STARTING",

            "camera_connected": False,

            "prediction": "N/A",

            "confidence": 0,

            "inference_time_ms": 0,

            "fps": 0,

            "frames_in_window": 0,

            "inspection_status": "NO DATA",

            "message": "Starting inspection",

        })

        _worker = threading.Thread(

            target=_inspection_worker,

            args=(

                _stop_event,

                camera_index,

                window_seconds,

                threshold

            ),

            name="FactoryMind-CV-Inspection",

            daemon=True,

        )

        _worker.start()

    return True


# ----------------------------------------------------------
# STOP INSPECTION
# ----------------------------------------------------------

def stop_inspection():

    with _lock:

        if _worker is None or not _worker.is_alive():

            return False

        _status["status"] = "STOPPING"

        _status["message"] = "Stopping inspection"

        _stop_event.set()

    return True
