
import time
import math
import numpy as np
import board
import adafruit_dht

from smbus2 import SMBus

# ==========================================
# CONFIGURATION
# ==========================================

I2C_BUS = 1
MPU_ADDRESS = 0x68

SAMPLE_RATE = 100
WINDOW_SECONDS = 1
DHT_INTERVAL = 3

ACCEL_SCALE = 16384.0
GYRO_SCALE = 131.0

# ==========================================
# MPU6050
# ==========================================

class MPU6050:

    def __init__(self):
        self.bus = SMBus(I2C_BUS)

        # Wake up sensor
        self.bus.write_byte_data(MPU_ADDRESS, 0x6B, 0x00)
        time.sleep(0.1)

        # Digital low-pass filter
        self.bus.write_byte_data(MPU_ADDRESS, 0x1A, 0x03)

        # Sample rate: 100 Hz
        self.bus.write_byte_data(MPU_ADDRESS, 0x19, 0x09)

        # Accelerometer: +/- 2g
        self.bus.write_byte_data(MPU_ADDRESS, 0x1C, 0x00)

        # Gyroscope: +/- 250 degrees/sec
        self.bus.write_byte_data(MPU_ADDRESS, 0x1B, 0x00)

        identity = self.bus.read_byte_data(
            MPU_ADDRESS, 0x75
        )

        if identity != 0x68:
            self.bus.close()
            raise RuntimeError("Unexpected MPU6050 identity")

        print("MPU6050 initialized successfully")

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

        ax = self.signed_value(data[0], data[1]) / ACCEL_SCALE
        ay = self.signed_value(data[2], data[3]) / ACCEL_SCALE
        az = self.signed_value(data[4], data[5]) / ACCEL_SCALE

        gx = self.signed_value(data[8], data[9]) / GYRO_SCALE
        gy = self.signed_value(data[10], data[11]) / GYRO_SCALE
        gz = self.signed_value(data[12], data[13]) / GYRO_SCALE

        return ax, ay, az, gx, gy, gz

    def close(self):
        self.bus.close()


# ==========================================
# VIBRATION CALCULATION
# ==========================================

def calculate_vibration(samples):

    acceleration = np.asarray(samples, dtype=np.float64)

    # Remove static acceleration, including gravity
    dynamic = acceleration - np.mean(acceleration, axis=0)

    # Individual axis RMS
    rms_axes = np.sqrt(np.mean(dynamic ** 2, axis=0))

    # Combined dynamic acceleration magnitude
    magnitude = np.linalg.norm(dynamic, axis=1)

    rms = float(np.sqrt(np.mean(magnitude ** 2)))
    peak = float(np.max(magnitude))

    return rms, peak, rms_axes


# ==========================================
# MAIN SENSOR TEST
# ==========================================

def main():

    mpu = None
    dht = None

    temperature = None
    humidity = None
    last_dht_read = 0
    last_dht_success = None

    try:

        mpu = MPU6050()

        dht = adafruit_dht.DHT22(
            board.D4,
            use_pulseio=False
        )

        print("DHT22 initialized")
        print("=" * 55)
        print("FACTORYMIND AI - LIVE SENSOR TEST")
        print("=" * 55)
        print("Press CTRL+C to stop")

        while True:

            samples = []
            gyro_samples = []

            start = time.monotonic()
            next_sample = start

            while time.monotonic() - start < WINDOW_SECONDS:

                ax, ay, az, gx, gy, gz = mpu.read()

                samples.append([ax, ay, az])
                gyro_samples.append([gx, gy, gz])

                next_sample += 1.0 / SAMPLE_RATE

                delay = next_sample - time.monotonic()

                if delay > 0:
                    time.sleep(delay)

            elapsed = time.monotonic() - start

            rms, peak, rms_axes = calculate_vibration(samples)

            mean_accel = np.mean(samples, axis=0)
            mean_gyro = np.mean(gyro_samples, axis=0)

            # Read DHT22 separately from vibration sampling
            now = time.monotonic()

            if now - last_dht_read >= DHT_INTERVAL:

                last_dht_read = now

                try:
                    temperature = dht.temperature
                    humidity = dht.humidity

                    if temperature is not None and humidity is not None:
                        last_dht_success = time.monotonic()

                except RuntimeError as error:
                    print("DHT22 retry:", error)

            print("\n" + "=" * 55)

            print("ACCELEROMETER")
            print(f"X: {mean_accel[0]:.4f} g")
            print(f"Y: {mean_accel[1]:.4f} g")
            print(f"Z: {mean_accel[2]:.4f} g")

            print("\nGYROSCOPE")
            print(f"X: {mean_gyro[0]:.2f} deg/s")
            print(f"Y: {mean_gyro[1]:.2f} deg/s")
            print(f"Z: {mean_gyro[2]:.2f} deg/s")

            print("\nMOTOR VIBRATION")
            print(f"RMS X: {rms_axes[0]:.4f} g")
            print(f"RMS Y: {rms_axes[1]:.4f} g")
            print(f"RMS Z: {rms_axes[2]:.4f} g")

            print(f"Combined RMS: {rms:.4f} g")
            print(f"Peak: {peak:.4f} g")

            print(f"RMS acceleration: {rms * 9.80665:.4f} m/s2")

            print("\nENVIRONMENT")

            if (
                temperature is not None
                and humidity is not None
                and last_dht_success is not None
            ):
                age = time.monotonic() - last_dht_success

                print(f"Temperature: {temperature:.1f} C")
                print(f"Humidity: {humidity:.1f} %")
                print(f"Reading age: {age:.1f} seconds")

                if age > 10:
                    print("Warning: DHT22 reading is stale")

            else:
                print("Waiting for valid DHT22 readings")

            print("\nPERFORMANCE")
            print(f"Samples: {len(samples)}")
            print(f"Sampling rate: {len(samples) / elapsed:.1f} Hz")

    except KeyboardInterrupt:

        print("\nSensor test stopped")

    finally:

        if dht is not None:
            dht.exit()

        if mpu is not None:
            mpu.close()

        print("Sensor resources released")


if __name__ == "__main__":
    main()
