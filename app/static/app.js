// ============================================================
// 1. DASHBOARD CONFIGURATION
// ============================================================

let dashboardUpdating = false;


// ============================================================
// 2. HELPER FUNCTIONS
// ============================================================

function setText(id, value) {

    const element = document.getElementById(id);

    if (element) {

        element.textContent = value;

    }

}


function setWidth(id, value) {

    const element = document.getElementById(id);

    if (element) {

        element.style.width = `${value}%`;

    }

}


// ============================================================
// 3. UPDATE DASHBOARD
// ============================================================

async function updateDashboard() {

    if (dashboardUpdating) return;

    dashboardUpdating = true;

    try {

        const response = await fetch(

            "/api/status",

            { cache: "no-store" }

        );

        if (!response.ok) {

            throw new Error(
                `Dashboard API error: ${response.status}`
            );

        }

        const data = await response.json();

        const stats = data.statistics || {};

        const inspection = data.inspection || {};

        const llmReport = data.latest_llm_report;


        // ----------------------------------------------------
        // INSPECTION METRICS
        // ----------------------------------------------------

        setText(

            "total-frames",

            stats.total_frames ?? 0

        );

        setText(

            "ok-count",

            stats.ok ?? 0

        );

        setText(

            "defect-count",

            stats.defects ?? 0

        );

        setText(

            "uncertain-count",

            stats.uncertain ?? 0

        );


        // ----------------------------------------------------
        // QUALITY DISTRIBUTION
        // ----------------------------------------------------

        const ok = Number(stats.ok_percentage) || 0;

        const defects =
            Number(stats.defect_percentage) || 0;

        const uncertain =
            Number(stats.uncertain_percentage) || 0;

        setText("ok-percent", `${ok}%`);

        setText("defect-percent", `${defects}%`);

        setText("uncertain-percent", `${uncertain}%`);

        setWidth("ok-bar", ok);

        setWidth("defect-bar", defects);

        setWidth("uncertain-bar", uncertain);


        // ----------------------------------------------------
        // INSPECTION STATUS
        // ----------------------------------------------------

        const state = inspection.status || "STOPPED";

        setText("worker-status", state);

        setText(

            "inspection-status",

            data.latest_cv_report

                ? (

                    data.latest_cv_report.inspection_status ||

                    "REPORT AVAILABLE"

                )

                : "WAITING FOR DATA"

        );

        setText(

            "inspection-message",

            inspection.message || "No inspection activity"

        );


        // ----------------------------------------------------
        // LIVE AI INFERENCE RESULTS
        // ----------------------------------------------------

        setText(

            "live-prediction",

            inspection.prediction || "N/A"

        );

        const confidence =

            (Number(inspection.confidence) || 0) * 100;

        setText(

            "live-confidence",

            `${confidence.toFixed(2)}%`

        );

        const inferenceTime =

            Number(inspection.inference_time_ms) || 0;

        setText(

            "live-inference-time",

            `${inferenceTime.toFixed(2)} ms`

        );

        setText(

            "live-fps",

            Number(inspection.fps || 0).toFixed(2)

        );


        // ----------------------------------------------------
        // BACKGROUND CAMERA STATUS
        // ----------------------------------------------------

        const connected = Boolean(

            inspection.camera_connected

        );

        setText(

            "camera-status",

            connected ? "CONNECTED" : "NOT CONNECTED"

        );

        const cameraComponent = document.getElementById(

            "camera-component-status"

        );

        if (cameraComponent) {

            cameraComponent.textContent =

                connected ? "CONNECTED" : "NOT STARTED";

            cameraComponent.className =

                connected

                    ? "component-status"

                    : "component-status muted";

        }


        // ----------------------------------------------------
        // REPORT STATUS
        // ----------------------------------------------------

        setText(

            "cv-storage-status",

            data.latest_cv_report

                ? "DATA AVAILABLE"

                : "NO REPORTS"

        );

        setText(

            "llm-status",

            llmReport

                ? "REPORT AVAILABLE"

                : "NO REPORTS"

        );


        // ----------------------------------------------------
        // LATEST LLM REPORT
        // ----------------------------------------------------

        if (llmReport) {

            setText(

                "report-filename",

                llmReport.filename || "Latest AI report"

            );

            setText(

                "report-content",

                llmReport.content || "Report is empty."

            );

        } else {

            setText(

                "report-filename",

                "Waiting for generated report"

            );

            setText(

                "report-content",

                "No AI report available yet."

            );

        }


        // ----------------------------------------------------
        // START / STOP BUTTONS
        // ----------------------------------------------------

        const active = [

            "STARTING",

            "LOADING_MODEL",

            "OPENING_CAMERA",

            "RUNNING",

            "STOPPING"

        ].includes(state);

        document.getElementById(

            "start-inspection"

        ).disabled = active;

        document.getElementById(

            "stop-inspection"

        ).disabled = !active || state === "STOPPING";


        // ----------------------------------------------------
        // LAST UPDATED
        // ----------------------------------------------------

        setText(

            "last-updated",

            `Updated: ${

                new Date(

                    data.updated_at || Date.now()

                ).toLocaleTimeString()

            }`

        );

    } catch (error) {

        console.error(

            "Dashboard update failed:",

            error

        );

    } finally {

        dashboardUpdating = false;

    }

}


// ============================================================
// 4. START INSPECTION
// ============================================================

async function startInspection() {

    const cameraIndex = Number(

        document.getElementById("camera-index").value

    );

    const windowSeconds = Number(

        document.getElementById("window-seconds").value

    );

    const threshold = Number(

        document.getElementById("confidence-threshold").value

    );


    // --------------------------------------------------------
    // VALIDATE CAMERA INDEX
    // --------------------------------------------------------

    if (

        !Number.isInteger(cameraIndex) ||

        cameraIndex < 0 ||

        cameraIndex > 10

    ) {

        alert("Enter a camera index between 0 and 10.");

        return;

    }


    // --------------------------------------------------------
    // VALIDATE REPORT INTERVAL
    // --------------------------------------------------------

    if (

        !Number.isFinite(windowSeconds) ||

        windowSeconds <= 0 ||

        windowSeconds > 300

    ) {

        alert(
            "Report interval must be between 0 and 300 seconds."
        );

        return;

    }


    // --------------------------------------------------------
    // VALIDATE CONFIDENCE THRESHOLD
    // --------------------------------------------------------

    if (

        !Number.isFinite(threshold) ||

        threshold < 0 ||

        threshold > 1

    ) {

        alert("Confidence threshold must be between 0 and 1.");

        return;

    }

    const button = document.getElementById(

        "start-inspection"

    );

    button.disabled = true;

    try {

        const response = await fetch(

            "/api/inspection/start",

            {

                method: "POST",

                headers: {

                    "Content-Type": "application/json"

                },

                body: JSON.stringify({

                    camera_index: cameraIndex,

                    window_seconds: windowSeconds,

                    threshold: threshold

                })

            }

        );

        const result = await response.json();

        if (!response.ok || result.success === false) {

            throw new Error(

                result.message ||

                result.detail ||

                "Unable to start inspection"

            );

        }

        setText(

            "inspection-message",

            result.message || "Inspection starting"

        );

        await updateDashboard();

    } catch (error) {

        setText(

            "inspection-message",

            `Start failed: ${error.message}`

        );

        button.disabled = false;

    }

}


// ============================================================
// 5. STOP INSPECTION
// ============================================================

async function stopInspection() {

    const button = document.getElementById(

        "stop-inspection"

    );

    button.disabled = true;

    try {

        const response = await fetch(

            "/api/inspection/stop",

            {

                method: "POST"

            }

        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(

                result.detail || "Unable to stop inspection"

            );

        }

        setText(

            "inspection-message",

            result.message || "Stop requested"

        );

        await updateDashboard();

    } catch (error) {

        setText(

            "inspection-message",

            `Stop failed: ${error.message}`

        );

        button.disabled = false;

    }

}


// ============================================================
// 6. CLOCK
// ============================================================

function updateClock() {

    setText(

        "clock",

        new Date().toLocaleTimeString()

    );

}


// ============================================================
// 7. INITIALIZE DASHBOARD
// ============================================================

document.addEventListener(

    "DOMContentLoaded",

    () => {

        document.getElementById(

            "start-inspection"

        ).addEventListener(

            "click",

            startInspection

        );

        document.getElementById(

            "stop-inspection"

        ).addEventListener(

            "click",

            stopInspection

        );

        updateDashboard();

        updateClock();

        // Update dashboard metrics every 2 seconds.

        setInterval(

            updateDashboard,

            2000

        );

        // Update clock every second.

        setInterval(

            updateClock,

            1000

        );

    }

);