
import time
import threading
from datetime import datetime

import numpy as np

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

I2C_BUS = 1
MPU_ADDRESS = 0x68

SAMPLE_RATE = 100
WINDOW_SECONDS = 1.0

DHT_INTERVAL = 3.0
DHT_STALE_SECONDS = 10.0
MPU_STALE_SECONDS = 3.0

ACCEL_SCALE = 16384.0
GYRO_SCALE = 131.0

GRAVITY = 9.80665

# ==========================================================
# 2. SHARED SENSOR STATE
# ==========================================================

_lock = threading.RLock()
_stop_event = threading.Event()
_threads = []

_mpu_updated = None
_dht_updated = None

_status = {
    "status": "STOPPED",

    "mpu6050": {
        "connected": False,
        "status": "STOPPED",
        "acceleration_x": None,
        "acceleration_y": None,
        "acceleration_z": None,
        "gyroscope_x": None,
        "gyroscope_y": None,
        "gyroscope_z": None,
        "rms_x": None,
        "rms_y": None,
        "rms_z": None,
        "rms_g": None,
        "peak_g": None,
        "rms_ms2": None,
        "sampling_rate": None,
        "samples": 0,
        "updated_at": None,
        "error": None
    },

    "dht22": {
        "connected": False,
        "status": "STOPPED",
        "temperature": None,
        "humidity": None,
        "updated_at": None,
        "error": None
    },

    "buzzer": {
        "enabled": False,
        "active": False,
        "status": "DISABLED"
    }
}


def timestamp():

    return datetime.now().astimezone().isoformat()


def update_sensor(name, values):

    with _lock:

        _status[name].update(values)


# ==========================================================
# 3. MPU6050 DRIVER
# ==========================================================

class MPU6050:

    def __init__(self):

        from smbus2 import SMBus

        self.bus = SMBus(I2C_BUS)

        try:

            identity = self.bus.read_byte_data(
                MPU_ADDRESS, 0x75
            )

            if identity != 0x68:
                raise RuntimeError(
                    "Invalid MPU6050 identity"
                )

            # Wake up sensor
            self.bus.write_byte_data(
                MPU_ADDRESS, 0x6B, 0x00
            )

            time.sleep(0.1)

            # Digital low-pass filter
            self.bus.write_byte_data(
                MPU_ADDRESS, 0x1A, 0x03
            )

            # 100 Hz sample rate
            self.bus.write_byte_data(
                MPU_ADDRESS, 0x19, 0x09
            )

            # Accelerometer +/- 2g
            self.bus.write_byte_data(
                MPU_ADDRESS, 0x1C, 0x00
            )

            # Gyroscope +/- 250 deg/s
            self.bus.write_byte_data(
                MPU_ADDRESS, 0x1B, 0x00
            )

            time.sleep(0.2)

        except Exception:

            self.bus.close()
            raise

    @staticmethod
    def signed_value(high, low):

        value = (high << 8) | low

        if value >= 32768:
            value -= 65536

        return value

    def read(self):

        data = self.bus.read_i2c_block_data(
            MPU_ADDRESS, 0x3B, 14
        )

        ax = self.signed_value(
            data[0], data[1]
        ) / ACCEL_SCALE

        ay = self.signed_value(
            data[2], data[3]
        ) / ACCEL_SCALE

        az = self.signed_value(
            data[4], data[5]
        ) / ACCEL_SCALE

        gx = self.signed_value(
            data[8], data[9]
        ) / GYRO_SCALE

        gy = self.signed_value(
            data[10], data[11]
        ) / GYRO_SCALE

        gz = self.signed_value(
            data[12], data[13]
        ) / GYRO_SCALE

        return ax, ay, az, gx, gy, gz

    def close(self):

        self.bus.close()


# ==========================================================
# 4. MPU6050 BACKGROUND WORKER
# ==========================================================

def mpu_worker():

    global _mpu_updated

    while not _stop_event.is_set():

        mpu = None

        try:

            mpu = MPU6050()

            update_sensor("mpu6050", {
                "connected": True,
                "status": "STARTING",
                "error": None
            })

            print("[Sensors] MPU6050 initialized")

            while not _stop_event.is_set():

                samples = []
                gyro_samples = []

                start = time.monotonic()
                next_sample = start

                while (
                    time.monotonic() - start
                    < WINDOW_SECONDS
                    and not _stop_event.is_set()
                ):

                    ax, ay, az, gx, gy, gz = mpu.read()

                    samples.append([ax, ay, az])
                    gyro_samples.append([gx, gy, gz])

                    next_sample += 1.0 / SAMPLE_RATE

                    now = time.monotonic()

                    if next_sample < now:
                        next_sample = now

                    delay = max(0, next_sample - now)

                    _stop_event.wait(delay)

                if _stop_event.is_set():
                    break

                if len(samples) < 2:
                    continue

                elapsed = time.monotonic() - start

                acceleration = np.asarray(
                    samples,
                    dtype=np.float64
                )

                gyroscope = np.asarray(
                    gyro_samples,
                    dtype=np.float64
                )

                mean_accel = np.mean(
                    acceleration, axis=0
                )

                mean_gyro = np.mean(
                    gyroscope, axis=0
                )

                # Remove static acceleration
                dynamic = acceleration - mean_accel

                rms_axes = np.sqrt(
                    np.mean(dynamic ** 2, axis=0)
                )

                magnitude = np.linalg.norm(
                    dynamic, axis=1
                )

                rms = float(
                    np.sqrt(np.mean(magnitude ** 2))
                )

                peak = float(np.max(magnitude))

                with _lock:

                    _mpu_updated = time.monotonic()

                    _status["mpu6050"].update({

                        "connected": True,
                        "status": "RUNNING",

                        "acceleration_x": round(
                            float(mean_accel[0]), 4
                        ),

                        "acceleration_y": round(
                            float(mean_accel[1]), 4
                        ),

                        "acceleration_z": round(
                            float(mean_accel[2]), 4
                        ),

                        "gyroscope_x": round(
                            float(mean_gyro[0]), 3
                        ),

                        "gyroscope_y": round(
                            float(mean_gyro[1]), 3
                        ),

                        "gyroscope_z": round(
                            float(mean_gyro[2]), 3
                        ),

                        "rms_x": round(
                            float(rms_axes[0]), 5
                        ),

                        "rms_y": round(
                            float(rms_axes[1]), 5
                        ),

                        "rms_z": round(
                            float(rms_axes[2]), 5
                        ),

                        "rms_g": round(rms, 5),

                        "peak_g": round(peak, 5),

                        "rms_ms2": round(
                            rms * GRAVITY, 5
                        ),

                        "sampling_rate": round(
                            len(samples) / elapsed, 1
                        ),

                        "samples": len(samples),

                        "updated_at": timestamp(),

                        "error": None

                    })

        except Exception as error:

            update_sensor("mpu6050", {
                "connected": False,
                "status": "ERROR",
                "error": str(error)
            })

            print("[Sensors] MPU6050 error:", error)

        finally:

            if mpu is not None:

                try:
                    mpu.close()
                except Exception:
                    pass

        _stop_event.wait(3)

    update_sensor("mpu6050", {
        "connected": False,
        "status": "STOPPED"
    })


# ==========================================================
# 5. DHT22 BACKGROUND WORKER
# ==========================================================

def dht_worker():

    global _dht_updated

    while not _stop_event.is_set():

        dht = None

        try:

            import board
            import adafruit_dht

            dht = adafruit_dht.DHT22(
                board.D4,
                use_pulseio=False
            )

            update_sensor("dht22", {
                "status": "STARTING",
                "error": None
            })

            print("[Sensors] DHT22 initialized")

            consecutive_errors = 0

            while not _stop_event.is_set():

                try:

                    temperature = dht.temperature
                    humidity = dht.humidity

                    if temperature is None or humidity is None:
                        raise RuntimeError(
                            "No valid DHT22 measurement"
                        )

                    if not (
                        np.isfinite(temperature)
                        and np.isfinite(humidity)
                        and 0 <= humidity <= 100
                        and -40 <= temperature <= 80
                    ):
                        raise RuntimeError(
                            "Invalid DHT22 measurement"
                        )

                    consecutive_errors = 0

                    with _lock:

                        _dht_updated = time.monotonic()

                        _status["dht22"].update({

                            "connected": True,
                            "status": "RUNNING",

                            "temperature": round(
                                float(temperature), 1
                            ),

                            "humidity": round(
                                float(humidity), 1
                            ),

                            "updated_at": timestamp(),

                            "error": None

                        })

                except RuntimeError as error:

                    consecutive_errors += 1

                    update_sensor("dht22", {
                        "status": "RETRYING",
                        "error": str(error)
                    })

                    # Reinitialize after repeated failures
                    if consecutive_errors >= 5:
                        raise

                _stop_event.wait(DHT_INTERVAL)

        except Exception as error:

            update_sensor("dht22", {
                "connected": False,
                "status": "ERROR",
                "error": str(error)
            })

            print("[Sensors] DHT22 error:", error)

        finally:

            if dht is not None:

                try:
                    dht.exit()
                except Exception:
                    pass

        _stop_event.wait(3)

    update_sensor("dht22", {
        "connected": False,
        "status": "STOPPED"
    })


# ==========================================================
# 6. START SENSOR SERVICE
# ==========================================================

def start():

    global _mpu_updated, _dht_updated

    with _lock:

        if any(thread.is_alive() for thread in _threads):
            return False

        _threads.clear()
        _stop_event.clear()

        _mpu_updated = None
        _dht_updated = None

        _status["status"] = "RUNNING"

        for name in ("mpu6050", "dht22"):

            for key in _status[name]:

                _status[name][key] = None

            _status[name].update({
                "connected": False,
                "status": "STARTING",
                "error": None
            })

        mpu_thread = threading.Thread(
            target=mpu_worker,
            name="MPU6050-Worker",
            daemon=True
        )

        dht_thread = threading.Thread(
            target=dht_worker,
            name="DHT22-Worker",
            daemon=True
        )

        _threads.extend([
            mpu_thread,
            dht_thread
        ])

        for thread in _threads:
            thread.start()

    print("[Sensors] Sensor service started")

    return True


# ==========================================================
# 7. STOP SENSOR SERVICE
# ==========================================================

def stop():

    _stop_event.set()

    with _lock:

        _status["status"] = "STOPPING"

        threads = list(_threads)

    for thread in threads:

        thread.join(timeout=5)

    with _lock:

        if any(thread.is_alive() for thread in threads):

            _status["status"] = "STOPPING"

        else:

            _status["status"] = "STOPPED"

    print("[Sensors] Stop requested")


# ==========================================================
# 8. SENSOR STATUS API
# ==========================================================

def get_status():

    with _lock:

        result = {

            "status": _status["status"],

            "mpu6050": dict(
                _status["mpu6050"]
            ),

            "dht22": dict(
                _status["dht22"]
            ),

            "buzzer": dict(
                _status["buzzer"]
            )

        }

        now = time.monotonic()

        for name, updated, limit in (

            ("mpu6050", _mpu_updated, MPU_STALE_SECONDS),

            ("dht22", _dht_updated, DHT_STALE_SECONDS)

        ):

            sensor = result[name]

            age = (
                round(now - updated, 2)
                if updated is not None
                else None
            )

            sensor["reading_age_seconds"] = age

            sensor["stale"] = (
                age is None or age > limit
            )

            sensor["valid"] = (
                not sensor["stale"]
                and sensor["connected"]
                and result["status"] == "RUNNING"
            )

            if sensor["stale"]:

                sensor["connected"] = False

                if sensor["status"] in (
                    "RUNNING", "RETRYING"
                ):

                    sensor["status"] = "STALE"

        return result


# ==========================================================
# 9. STANDALONE TEST
# ==========================================================

if __name__ == "__main__":

    import json

    try:

        start()

        while True:

            time.sleep(2)

            print(
                json.dumps(
                    get_status(),
                    indent=4
                )
            )

    except KeyboardInterrupt:

        print("\nStopping sensor service...")

    finally:

        stop()

