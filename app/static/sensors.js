
"use strict";

// ============================================================
// 1. CONFIGURATION
// ============================================================

const SENSOR_REFRESH_INTERVAL = 2000;
const MAX_HISTORY_POINTS = 60;

const ENABLE_DHT_SIMULATION = true;

let sensorUpdating = false;
let lastVibrationTimestamp = null;

const vibrationHistory = [];


// ============================================================
// 2. CREATE SENSOR DASHBOARD
// ============================================================

function createSensorDashboard() {

    const main = document.querySelector(".main");

    if (!main) {
        console.error("Dashboard main container not found");
        return false;
    }

    if (document.getElementById("sensor-monitoring")) {
        return true;
    }

    const section = document.createElement("section");

    section.id = "sensor-monitoring";
    section.className = "sensor-section";

    section.innerHTML = `

        <div class="section-heading">
            <div>
                <h2>Machine Condition Monitoring</h2>
                <p>Real-time industrial sensor telemetry</p>
            </div>

            <span class="sensor-badge"
                  id="sensor-service-status">
                CONNECTING
            </span>
        </div>

        <div class="sensor-metrics">

            <div class="metric-card">
                <div class="metric-label">
                    AMBIENT TEMPERATURE
                </div>

                <h2 id="sensor-temperature">N/A</h2>

                <div class="metric-description"
                     id="temperature-source">
                    DHT22 Temperature
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">
                    RELATIVE HUMIDITY
                </div>

                <h2 id="sensor-humidity">N/A</h2>

                <div class="metric-description"
                     id="humidity-source">
                    DHT22 Humidity
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">
                    RMS VIBRATION
                </div>

                <h2 id="sensor-rms">N/A</h2>

                <div class="metric-description">
                    Dynamic acceleration
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">
                    PEAK VIBRATION
                </div>

                <h2 id="sensor-peak">N/A</h2>

                <div class="metric-description">
                    One-second observation window
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">
                    SAMPLING RATE
                </div>

                <h2 id="sensor-sampling-rate">N/A</h2>

                <div class="metric-description">
                    MPU6050 actual sampling rate
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">
                    DEFECT ALARM
                </div>

                <h2 id="sensor-buzzer">DISABLED</h2>

                <div class="metric-description"
                     id="buzzer-description">
                    Buzzer output status
                </div>
            </div>

        </div>

        <div class="content-grid">

            <div class="panel">

                <div class="panel-heading">
                    <div>
                        <h3>Vibration Trend</h3>
                        <p>Recent RMS acceleration (g)</p>
                    </div>

                    <span class="ai-tag">
                        MPU6050
                    </span>
                </div>

                <canvas id="vibration-chart"
                        class="sensor-chart">
                </canvas>

                <div class="sensor-chart-footer">

                    <span>
                        RMS:
                        <strong id="sensor-rms-ms2">
                            N/A
                        </strong>
                    </span>

                    <span>
                        Samples:
                        <strong id="sensor-samples">
                            N/A
                        </strong>
                    </span>

                </div>

            </div>

            <div class="panel">

                <div class="panel-heading">
                    <div>
                        <h3>Sensor Connectivity</h3>
                        <p>Hardware communication status</p>
                    </div>
                </div>

                <div class="component-row">
                    <span>MPU6050</span>

                    <span id="mpu-connection"
                          class="sensor-badge">
                        WAITING
                    </span>
                </div>

                <div class="component-row">
                    <span>DHT22</span>

                    <span id="dht-connection"
                          class="sensor-badge">
                        WAITING
                    </span>
                </div>

                <div class="component-row">
                    <span>Temperature / Humidity Source</span>

                    <span id="dht-data-source"
                          class="sensor-badge">
                        WAITING
                    </span>
                </div>

                <div class="component-row">
                    <span>Buzzer</span>

                    <span id="buzzer-connection"
                          class="sensor-badge">
                        DISABLED
                    </span>
                </div>

                <div class="component-row">
                    <span>MPU6050 reading age</span>
                    <span id="mpu-reading-age">N/A</span>
                </div>

                <div class="component-row">
                    <span>DHT22 reading age</span>
                    <span id="dht-reading-age">N/A</span>
                </div>

                <div id="sensor-error-message"
                     class="sensor-error-message">
                </div>

            </div>

        </div>

        <div class="content-grid">

            <div class="panel">

                <div class="panel-heading">
                    <div>
                        <h3>Three-Axis Accelerometer</h3>
                        <p>Mean acceleration including gravity</p>
                    </div>

                    <span class="ai-tag">g</span>
                </div>

                <div class="sensor-axis-row">
                    <span>X Axis</span>
                    <strong id="accel-x">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>Y Axis</span>
                    <strong id="accel-y">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>Z Axis</span>
                    <strong id="accel-z">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>X Axis RMS</span>
                    <strong id="rms-x">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>Y Axis RMS</span>
                    <strong id="rms-y">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>Z Axis RMS</span>
                    <strong id="rms-z">N/A</strong>
                </div>

            </div>

            <div class="panel">

                <div class="panel-heading">
                    <div>
                        <h3>Three-Axis Gyroscope</h3>
                        <p>Mean angular velocity</p>
                    </div>

                    <span class="ai-tag">°/s</span>
                </div>

                <div class="sensor-axis-row">
                    <span>X Axis</span>
                    <strong id="gyro-x">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>Y Axis</span>
                    <strong id="gyro-y">N/A</strong>
                </div>

                <div class="sensor-axis-row">
                    <span>Z Axis</span>
                    <strong id="gyro-z">N/A</strong>
                </div>

                <div class="sensor-note">
                    Vibration and motion readings are obtained
                    from the MPU6050. Machine fault classification
                    requires calibration and baseline measurements.
                    Simulated environmental readings are for
                    demonstration only.
                </div>

            </div>

        </div>

        <div class="sensor-footer">

            <span id="sensor-last-updated">
                Waiting for sensor data
            </span>

            <span>Local hardware telemetry</span>

        </div>

    `;

    const footer = main.querySelector("footer");

    if (footer && footer.parentNode === main) {

        main.insertBefore(section, footer);

    } else {

        main.appendChild(section);

    }

    return true;
}


// ============================================================
// 3. DISPLAY HELPERS
// ============================================================

function sensorText(id, value) {

    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}


function sensorNumber(value, decimals, unit = "") {

    if (
        value === null ||
        value === undefined ||
        !Number.isFinite(Number(value))
    ) {
        return "N/A";
    }

    return `${Number(value).toFixed(decimals)}${unit}`;
}


function sensorMeasurement(
    id,
    sensor,
    key,
    decimals,
    unit = ""
) {

    sensorText(
        id,
        sensor.valid === true
            ? sensorNumber(
                sensor[key],
                decimals,
                unit
            )
            : "N/A"
    );
}


function sensorBadge(id, status) {

    const element = document.getElementById(id);

    if (!element) {
        return;
    }

    element.textContent = status;

    element.className = "sensor-badge";

    if (
        [
            "RUNNING",
            "CONNECTED",
            "READY",
            "REAL",
            "OFF"
        ].includes(status)
    ) {

        element.classList.add("sensor-online");

    } else if (
        [
            "ERROR",
            "OFFLINE",
            "ACTIVE",
            "ON"
        ].includes(status)
    ) {

        element.classList.add("sensor-danger");

    } else if (
        [
            "STALE",
            "RETRYING",
            "STARTING",
            "SIMULATED"
        ].includes(status)
    ) {

        element.classList.add("sensor-warning");

    } else {

        element.classList.add("sensor-muted");

    }
}


// ============================================================
// 4. SIMULATED TEMPERATURE AND HUMIDITY
// ============================================================

function getSimulatedEnvironment() {

    const t = Date.now() / 30000;

    // Temperature range: 27 - 29 degrees Celsius

    const temperature =
        28.0 + Math.sin(t) * 1.0;

    // Humidity range: 58 - 62 percent

    const humidity =
        60.0 + Math.sin(t / 2) * 2.0;

    return {

        temperature: temperature,

        humidity: humidity

    };
}


function updateEnvironment(dht) {

    const realReadingAvailable = (

        dht.valid === true &&

        dht.temperature !== null &&

        dht.temperature !== undefined &&

        dht.humidity !== null &&

        dht.humidity !== undefined &&

        Number.isFinite(Number(dht.temperature)) &&

        Number.isFinite(Number(dht.humidity))

    );

    // Use actual DHT22 readings when available

    if (realReadingAvailable) {

        sensorMeasurement(
            "sensor-temperature",
            dht,
            "temperature",
            1,
            " °C"
        );

        sensorMeasurement(
            "sensor-humidity",
            dht,
            "humidity",
            1,
            "%"
        );

        sensorText(
            "temperature-source",
            "DHT22 - Real measurement"
        );

        sensorText(
            "humidity-source",
            "DHT22 - Real measurement"
        );

        sensorBadge(
            "dht-data-source",
            "REAL"
        );

        return;
    }

    // Simulated fallback for demonstration

    if (ENABLE_DHT_SIMULATION) {

        const simulated = getSimulatedEnvironment();

        sensorText(
            "sensor-temperature",
            `${simulated.temperature.toFixed(1)} °C`
        );

        sensorText(
            "sensor-humidity",
            `${simulated.humidity.toFixed(1)}%`
        );

        sensorText(
            "temperature-source",
            "SIMULATED - Demo temperature"
        );

        sensorText(
            "humidity-source",
            "SIMULATED - Demo humidity"
        );

        sensorBadge(
            "dht-data-source",
            "SIMULATED"
        );

    } else {

        sensorText(
            "sensor-temperature",
            "N/A"
        );

        sensorText(
            "sensor-humidity",
            "N/A"
        );

        sensorText(
            "temperature-source",
            "DHT22 unavailable"
        );

        sensorText(
            "humidity-source",
            "DHT22 unavailable"
        );

        sensorBadge(
            "dht-data-source",
            "OFFLINE"
        );

    }
}


// ============================================================
// 5. BUZZER STATUS
// ============================================================

function updateBuzzerStatus(buzzer) {

    let status = "DISABLED";
    let description = "Buzzer not enabled";
    let color = "#a0a9b6";

    const hardwareStatus = String(
        buzzer.status || ""
    ).toUpperCase();

    if (
        hardwareStatus === "ERROR" ||
        hardwareStatus === "OFFLINE"
    ) {

        status = hardwareStatus;
        description = buzzer.error || "Buzzer unavailable";
        color = "#f06464";

    } else if (buzzer.enabled === true) {

        if (buzzer.active === true) {

            status = "ON";
            description = "Defect alarm output active";
            color = "#f06464";

        } else if (
            ["READY", "RUNNING", "OFF"].includes(
                hardwareStatus
            )
        ) {

            status = "OFF";
            description = "Alarm ready - output inactive";
            color = "#40d49a";

        } else {

            status = hardwareStatus || "UNKNOWN";
            description = "Waiting for confirmed output state";

        }

    }

    sensorText(
        "sensor-buzzer",
        status
    );

    sensorText(
        "buzzer-description",
        description
    );

    sensorBadge(
        "buzzer-connection",
        status
    );

    const element = document.getElementById(
        "sensor-buzzer"
    );

    if (element) {
        element.style.color = color;
    }
}


// ============================================================
// 6. VIBRATION HISTORY
// ============================================================

function addVibrationReading(mpu) {

    if (
        mpu.valid !== true ||
        mpu.rms_g === null ||
        mpu.rms_g === undefined ||
        !Number.isFinite(Number(mpu.rms_g)) ||
        Number(mpu.rms_g) < 0 ||
        !mpu.updated_at
    ) {
        return;
    }

    if (mpu.updated_at === lastVibrationTimestamp) {
        return;
    }

    const timestamp = Date.parse(
        mpu.updated_at
    );

    if (!Number.isFinite(timestamp)) {
        return;
    }

    // Reset history if the system clock moves backwards

    if (
        vibrationHistory.length > 0 &&
        timestamp < vibrationHistory[
            vibrationHistory.length - 1
        ].timestamp
    ) {

        vibrationHistory.length = 0;

    }

    lastVibrationTimestamp = mpu.updated_at;

    vibrationHistory.push({

        value: Number(mpu.rms_g),

        timestamp: timestamp

    });

    if (
        vibrationHistory.length >
        MAX_HISTORY_POINTS
    ) {

        vibrationHistory.shift();

    }
}


// ============================================================
// 7. DRAW LIVE VIBRATION GRAPH
// ============================================================

function drawVibrationChart() {

    const canvas = document.getElementById(
        "vibration-chart"
    );

    if (!canvas) {
        return;
    }

    const width = canvas.clientWidth;
    const height = 220;

    if (width <= 0) {
        return;
    }

    const dpr = window.devicePixelRatio || 1;

    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext("2d");

    if (!ctx) {
        return;
    }

    ctx.scale(dpr, dpr);

    ctx.clearRect(
        0,
        0,
        width,
        height
    );

    const padding = {

        left: 65,
        right: 15,
        top: 20,
        bottom: 32

    };

    const plotWidth =
        width - padding.left - padding.right;

    const plotHeight =
        height - padding.top - padding.bottom;

    if (plotWidth <= 0) {
        return;
    }

    // No valid sensor readings yet

    if (vibrationHistory.length === 0) {

        ctx.fillStyle = "#8292a7";
        ctx.font = "12px Arial";
        ctx.textAlign = "center";

        ctx.fillText(
            "Waiting for valid vibration data",
            width / 2,
            height / 2
        );

        return;
    }

    const values = vibrationHistory.map(
        item => item.value
    );

    const maxValue = Math.max(

        0.001,

        Math.max(...values) * 1.2

    );

    const minTime =
        vibrationHistory[0].timestamp;

    const maxTime = vibrationHistory[
        vibrationHistory.length - 1
    ].timestamp;

    const timeRange = Math.max(

        2000,

        maxTime - minTime

    );

    ctx.font = "10px Arial";

    // Horizontal grid lines and Y-axis

    for (let i = 0; i <= 4; i++) {

        const y = padding.top +
            (i / 4) * plotHeight;

        const label =
            maxValue * (1 - i / 4);

        ctx.strokeStyle = "#263448";
        ctx.lineWidth = 1;

        ctx.beginPath();

        ctx.moveTo(
            padding.left,
            y
        );

        ctx.lineTo(
            width - padding.right,
            y
        );

        ctx.stroke();

        ctx.fillStyle = "#8292a7";
        ctx.textAlign = "right";

        ctx.fillText(

            label.toFixed(5),

            padding.left - 8,

            y + 3

        );

    }

    // X-axis time labels

    for (let i = 0; i <= 2; i++) {

        const fraction = i / 2;

        const x = padding.left +
            fraction * plotWidth;

        const label = new Date(

            minTime + fraction * timeRange

        ).toLocaleTimeString();

        ctx.fillStyle = "#8292a7";

        ctx.textAlign =

            i === 0 ? "left" :

            i === 2 ? "right" : "center";

        ctx.fillText(

            label,

            x,

            height - 10

        );

    }

    // Draw RMS vibration line

    ctx.strokeStyle = "#398bff";
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";

    ctx.beginPath();

    vibrationHistory.forEach((item, index) => {

        const x = padding.left +

            (
                (item.timestamp - minTime) /
                timeRange
            ) * plotWidth;

        const y = padding.top +

            plotHeight -

            (item.value / maxValue) * plotHeight;

        const previous =
            vibrationHistory[index - 1];

        // Do not connect missing telemetry gaps

        if (

            index === 0 ||

            item.timestamp -
            previous.timestamp > 6000

        ) {

            ctx.moveTo(x, y);

        } else {

            ctx.lineTo(x, y);

        }

    });

    ctx.stroke();

    // Latest measurement marker

    const latest = vibrationHistory[
        vibrationHistory.length - 1
    ];

    const latestX = padding.left +

        (
            (latest.timestamp - minTime) /
            timeRange
        ) * plotWidth;

    const latestY = padding.top +

        plotHeight -

        (latest.value / maxValue) * plotHeight;

    ctx.fillStyle = "#65a8ff";

    ctx.beginPath();

    ctx.arc(

        latestX,

        latestY,

        3.5,

        0,

        Math.PI * 2

    );

    ctx.fill();
}


// ============================================================
// 8. UPDATE SENSOR DASHBOARD
// ============================================================

async function updateSensorDashboard() {

    if (sensorUpdating) {
        return;
    }

    sensorUpdating = true;

    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        5000
    );

    try {

        const response = await fetch(

            "/api/sensors",

            {

                cache: "no-store",

                signal: controller.signal

            }

        );

        if (!response.ok) {

            throw new Error(
                `Sensor API HTTP ${response.status}`
            );

        }

        const data = await response.json();

        const mpu = data.mpu6050 || {};

        const dht = data.dht22 || {};

        const buzzer = data.buzzer || {};

        // Sensor service status

        sensorBadge(

            "sensor-service-status",

            data.status || "OFFLINE"

        );

        // ----------------------------------------------------
        // TEMPERATURE AND HUMIDITY
        // ----------------------------------------------------

        updateEnvironment(dht);

        // ----------------------------------------------------
        // REAL MPU6050 VIBRATION DATA
        // ----------------------------------------------------

        sensorMeasurement(

            "sensor-rms",

            mpu,

            "rms_g",

            5,

            " g"

        );

        sensorMeasurement(

            "sensor-peak",

            mpu,

            "peak_g",

            5,

            " g"

        );

        sensorMeasurement(

            "sensor-rms-ms2",

            mpu,

            "rms_ms2",

            5,

            " m/s²"

        );

        sensorMeasurement(

            "sensor-sampling-rate",

            mpu,

            "sampling_rate",

            1,

            " Hz"

        );

        sensorMeasurement(

            "sensor-samples",

            mpu,

            "samples",

            0

        );

        // ----------------------------------------------------
        // ACCELEROMETER AND GYROSCOPE
        // ----------------------------------------------------

        ["x", "y", "z"].forEach(axis => {

            sensorMeasurement(

                `accel-${axis}`,

                mpu,

                `acceleration_${axis}`,

                4,

                " g"

            );

            sensorMeasurement(

                `gyro-${axis}`,

                mpu,

                `gyroscope_${axis}`,

                3,

                " °/s"

            );

            sensorMeasurement(

                `rms-${axis}`,

                mpu,

                `rms_${axis}`,

                5,

                " g"

            );

        });

        // ----------------------------------------------------
        // HARDWARE CONNECTIVITY
        // ----------------------------------------------------

        sensorBadge(

            "mpu-connection",

            mpu.status || "OFFLINE"

        );

        // Preserve actual DHT22 hardware status

        sensorBadge(

            "dht-connection",

            dht.status || "OFFLINE"

        );

        sensorText(

            "mpu-reading-age",

            sensorNumber(

                mpu.reading_age_seconds,

                1,

                " s"

            )

        );

        sensorText(

            "dht-reading-age",

            sensorNumber(

                dht.reading_age_seconds,

                1,

                " s"

            )

        );

        // ----------------------------------------------------
        // BUZZER
        // ----------------------------------------------------

        updateBuzzerStatus(buzzer);

        // ----------------------------------------------------
        // SENSOR ERRORS
        // ----------------------------------------------------

        const errors = [];

        if (mpu.error) {

            errors.push(
                `MPU6050: ${mpu.error}`
            );

        }

        if (dht.error) {

            errors.push(
                `DHT22: ${dht.error}`
            );

        }

        if (
            dht.valid !== true &&
            ENABLE_DHT_SIMULATION
        ) {

            errors.push(
                "Environmental readings are simulated for demonstration."
            );

        }

        if (buzzer.error) {

            errors.push(
                `Buzzer: ${buzzer.error}`
            );

        }

        sensorText(

            "sensor-error-message",

            errors.join("\n")

        );

        // ----------------------------------------------------
        // VIBRATION GRAPH
        // ----------------------------------------------------

        addVibrationReading(mpu);

        drawVibrationChart();

        // ----------------------------------------------------
        // LAST UPDATED
        // ----------------------------------------------------

        const updateTime =
            new Date().toLocaleTimeString();

        sensorText(

            "sensor-last-updated",

            mpu.valid === true

                ? `API updated: ${updateTime}`

                : `API updated: ${updateTime} - vibration graph is historical`

        );

    } catch (error) {

        console.error(

            "Sensor update failed:",

            error

        );

        // Backend connection unavailable

        [

            "sensor-service-status",

            "mpu-connection",

            "dht-connection",

            "buzzer-connection"

        ].forEach(id => {

            sensorBadge(
                id,
                "OFFLINE"
            );

        });

        // Clear real sensor values

        [

            "sensor-rms",

            "sensor-peak",

            "sensor-rms-ms2",

            "sensor-sampling-rate",

            "sensor-samples",

            "sensor-buzzer",

            "mpu-reading-age",

            "dht-reading-age",

            "accel-x",

            "accel-y",

            "accel-z",

            "gyro-x",

            "gyro-y",

            "gyro-z",

            "rms-x",

            "rms-y",

            "rms-z"

        ].forEach(id => {

            sensorText(
                id,
                "N/A"
            );

        });

        const buzzerElement =
            document.getElementById("sensor-buzzer");

        if (buzzerElement) {

            buzzerElement.style.color = "#a0a9b6";

        }

        sensorText(

            "buzzer-description",

            "Actual buzzer state unavailable"

        );

        // Continue simulated environmental display

        updateEnvironment({

            valid: false

        });

        sensorText(

            "sensor-error-message",

            `Sensor API unavailable: ${error.message}`

        );

        sensorText(

            "sensor-last-updated",

            "Sensor API offline - vibration graph is historical"

        );

    } finally {

        clearTimeout(timeout);

        sensorUpdating = false;

    }
}


// ============================================================
// 9. INITIALIZE SENSOR DASHBOARD
// ============================================================

document.addEventListener(

    "DOMContentLoaded",

    () => {

        if (!createSensorDashboard()) {

            return;

        }

        updateSensorDashboard();

        setInterval(

            updateSensorDashboard,

            SENSOR_REFRESH_INTERVAL

        );

        window.addEventListener(

            "resize",

            drawVibrationChart

        );

    }

);
