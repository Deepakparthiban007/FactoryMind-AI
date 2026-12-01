
import math
import time
import threading

# ==========================================================
# CONFIGURATION
# ==========================================================

# Enable ONLY after verifying electrical compatibility
BUZZER_ENABLED = False

GPIO_CHIP = 0
BUZZER_GPIO = 17

# For an active-high compatible driver
ACTIVE_HIGH = True

DEFECT_CONFIRMATION_COUNT = 3
PREDICTION_TIMEOUT = 1.0

# ==========================================================
# SHARED STATE
# ==========================================================

_lock = threading.RLock()
_stop_event = threading.Event()

_handle = None
_claimed = False
_watchdog = None
_inspection_event = None

_defect_count = 0
_last_prediction = None

_status = {
    "enabled": False,
    "active": False,
    "status": "DISABLED",
    "gpio": BUZZER_GPIO,
    "consecutive_defects": 0,
    "error": None
}


# ==========================================================
# GPIO OUTPUT
# ==========================================================

def _write_output(active):

    if not _claimed:
        return

    try:

        import lgpio

        level = int(active == ACTIVE_HIGH)

        lgpio.gpio_write(
            _handle,
            BUZZER_GPIO,
            level
        )

        _status.update({
            "active": active,
            "status": "ACTIVE" if active else "READY",
            "error": None
        })

    except Exception as error:

        _status.update({
            "active": None,
            "status": "ERROR",
            "error": str(error)
        })


# ==========================================================
# WATCHDOG
# ==========================================================

def _watchdog_worker():

    global _defect_count

    while not _stop_event.wait(0.05):

        with _lock:

            expired = (
                _last_prediction is None
                or time.monotonic() - _last_prediction
                > PREDICTION_TIMEOUT
            )

            inspection_stopped = (
                _inspection_event is None
                or _inspection_event.is_set()
            )

            if expired or inspection_stopped:

                _defect_count = 0

                _status["consecutive_defects"] = 0

                if _status["active"] is not False:

                    _write_output(False)


# ==========================================================
# INITIALIZE BUZZER
# ==========================================================

def start():

    global _handle, _claimed, _watchdog

    with _lock:

        if not BUZZER_ENABLED:

            print("[Buzzer] Hardware output disabled")

            return False

        if _claimed:
            return True

        try:

            import lgpio

            _handle = lgpio.gpiochip_open(
                GPIO_CHIP
            )

            inactive_level = int(not ACTIVE_HIGH)

            lgpio.gpio_claim_output(
                _handle,
                BUZZER_GPIO,
                inactive_level
            )

            _claimed = True

            _status.update({
                "enabled": True,
                "active": False,
                "status": "READY",
                "error": None
            })

            _stop_event.clear()

            _watchdog = threading.Thread(
                target=_watchdog_worker,
                name="Buzzer-Watchdog",
                daemon=True
            )

            _watchdog.start()

            print("[Buzzer] GPIO initialized")

            return True

        except Exception as error:

            if _handle is not None:

                try:
                    lgpio.gpiochip_close(_handle)
                except Exception:
                    pass

            _handle = None
            _claimed = False

            _status.update({
                "enabled": False,
                "active": None,
                "status": "ERROR",
                "error": str(error)
            })

            print("[Buzzer] Initialization error:", error)

            return False


# ==========================================================
# PROCESS EACH CV PREDICTION
# ==========================================================

def process_prediction(
    prediction,
    confidence,
    threshold,
    inspection_event
):

    global _defect_count
    global _last_prediction
    global _inspection_event

    with _lock:

        if not _claimed:
            return

        _inspection_event = inspection_event

        now = time.monotonic()

        if (
            _last_prediction is None
            or now - _last_prediction > PREDICTION_TIMEOUT
        ):

            _defect_count = 0

        _last_prediction = now

        if inspection_event.is_set():

            reset()

            return

        confident_defect = (

            prediction == "def_front"

            and math.isfinite(float(confidence))

            and float(confidence) >= float(threshold)

        )

        if confident_defect:

            _defect_count = min(
                _defect_count + 1,
                DEFECT_CONFIRMATION_COUNT
            )

        else:

            _defect_count = 0

        _status["consecutive_defects"] = _defect_count

        should_activate = (
            _defect_count >= DEFECT_CONFIRMATION_COUNT
        )

        if _status["active"] != should_activate:

            _write_output(should_activate)


# ==========================================================
# RESET ALARM
# ==========================================================

def reset():

    global _defect_count
    global _last_prediction
    global _inspection_event

    with _lock:

        _defect_count = 0
        _last_prediction = None
        _inspection_event = None

        _status["consecutive_defects"] = 0

        if _claimed:

            _write_output(False)


# ==========================================================
# SHUTDOWN
# ==========================================================

def stop():

    global _handle, _claimed, _watchdog

    _stop_event.set()

    reset()

    if _watchdog is not None:

        _watchdog.join()

    with _lock:

        shutdown_error = None

        if _claimed:

            try:

                import lgpio

                _write_output(False)

                shutdown_error = _status["error"]

                lgpio.gpio_free(
                    _handle,
                    BUZZER_GPIO
                )

            except Exception as error:

                shutdown_error = str(error)

        if _handle is not None:

            try:

                import lgpio

                lgpio.gpiochip_close(_handle)

            except Exception as error:

                shutdown_error = str(error)

        _handle = None
        _claimed = False
        _watchdog = None

        _status.update({
            "enabled": False,
            "active": None if shutdown_error else False,
            "status": "ERROR" if shutdown_error else "DISABLED",
            "error": shutdown_error
        })

    print("[Buzzer] Service stopped")


# ==========================================================
# STATUS API
# ==========================================================

def get_status():

    with _lock:

        return dict(_status)
