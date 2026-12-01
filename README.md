# FactoryMind AI

### On-Device Industrial Quality Inspection and Intelligent Monitoring System

**Bharat AI-SoC Challenge 2026–27 | Problem Statement 5**

## 1. Introduction

FactoryMind AI is an edge AI-based industrial monitoring system developed to assist operators in quality inspection, machine condition monitoring and maintenance-related decision-making.

The project combines computer vision, a Large Language Model (LLM), Retrieval-Augmented Generation (RAG) and hardware sensors into a single application running on a Raspberry Pi 4.

The main objective of this project is to bring artificial intelligence directly to the industrial environment without depending on cloud-based inference services. All three AI models are deployed locally using ExecuTorch with the XNNPACK backend.

The system provides a web-based dashboard through which operators can monitor inspection results, machine sensor readings and automatically generated inspection reports.

## 2. Objectives

- Perform real-time visual quality inspection using computer vision.
- Classify defective and acceptable industrial components.
- Monitor vibration, ambient temperature and humidity using hardware sensors.
- Maintain a local database of inspection results.
- Generate automated inspection reports using a local language model.
- Retrieve relevant technical information from industrial reference documents.
- Optimize AI models for resource-constrained edge devices.
- Operate without requiring cloud connectivity for AI inference.

## 3. System Architecture

```text
                    USB Camera
                         |
                         v
               MobileNetV3-Small
              ExecuTorch / XNNPACK
                         |
                         v
                Defect Classification
                         |
                         v
               Inspection Statistics
                    /         \
                   v           v
             SQLite DB     JSON Reports
                               |
                               v
Industrial Documents     Inspection Context
        |                      |
        v                      |
  MiniLM Embeddings            |
        |                      |
        v                      v
    FAISS Database ----> Context Retrieval
                               |
                               v
                    Qwen2.5-0.5B-Instruct
                     ExecuTorch / XNNPACK
                               |
                               v
                    Automated AI Reports
                               |
                               v
MPU6050 -----------> FastAPI Dashboard
                               ^
DHT22 -------------------------|
```

The computer vision, language model and embedding model execute locally on the Raspberry Pi. Sensor measurements are displayed independently through the monitoring dashboard.

## 4. Key Features

### 4.1 Real-Time Visual Inspection

The computer vision module uses a MobileNetV3-Small model trained on an industrial casting defect dataset.

The model classifies captured images into two categories:

- `ok_front` - Acceptable casting image.
- `def_front` - Defective casting image.

Predictions below the configured confidence threshold are classified as uncertain.

Inspection results are collected over configurable observation windows and stored in JSON format and a local SQLite database.

The inspection statistics include:

- Total inspected frames
- Acceptable predictions
- Defective predictions
- Uncertain predictions
- Defect percentage
- Average prediction confidence
- Average inference latency
- Inspection status

### 4.2 Industrial Knowledge Base

A local knowledge base was created using industrial reference documents related to CNC machines, milling machines, electric motors, machine operation and maintenance.

The documents are divided into smaller text chunks and converted into vector embeddings using the all-MiniLM-L6-v2 model.

FAISS is used to store and retrieve relevant information based on semantic similarity.

The current knowledge base contains 2,933 indexed document chunks.

### 4.3 Local Large Language Model

Qwen2.5-0.5B-Instruct is used as the language model for generating industrial inspection reports.

The model receives inspection statistics along with relevant information retrieved from the local knowledge base.

The generated reports provide inspection summaries, observations and maintenance-related recommendations for operator review.

The model runs locally using the native ExecuTorch runtime without requiring an external LLM API.

### 4.4 Automatic Report Generation

The system periodically processes inspection results and generates AI-assisted reports.

The reports contain:

- Inspection summary
- Quality observations
- Prediction statistics
- AI-generated recommendations
- Retrieved document references
- Processing information

Generated reports are stored locally and can be accessed through the dashboard.

### 4.5 Machine Condition Monitoring

The hardware monitoring module uses an MPU6050 and DHT22 sensor connected to the Raspberry Pi.

The MPU6050 is used to collect acceleration and vibration-related measurements, including:

- X, Y and Z-axis acceleration
- Angular velocity
- RMS vibration
- Peak vibration
- Sampling frequency

The DHT22 is used to measure:

- Ambient temperature
- Relative humidity

Sensor measurements are displayed through the web dashboard. Vibration measurements require calibration and a machine-specific baseline before they can be used for reliable fault diagnosis.

### 4.6 Web Dashboard

The dashboard is developed using FastAPI, HTML, CSS and JavaScript.

It provides a common interface for:

- Starting and stopping visual inspection
- Configuring the camera and confidence threshold
- Viewing inspection statistics
- Monitoring sensor measurements
- Viewing generated AI reports
- Monitoring application status

The dashboard can be accessed from the Raspberry Pi or another computer connected to the same local network.

## 5. Hardware Requirements

| Component | Purpose |
|---|---|
| Raspberry Pi 4 Model B | Edge AI processing |
| Logitech C270 USB Webcam | Image acquisition |
| MPU6050 | Acceleration and vibration monitoring |
| DHT22 | Temperature and humidity monitoring |
| MicroSD Card | Operating system and project storage |
| 5V Raspberry Pi Power Supply | System power |
| Jumper Wires | Sensor connections |

An experimental buzzer service is also included in the source code but is not enabled in the current integrated application.

## 6. Software and Technologies

| Technology | Application |
|---|---|
| Python | Application development |
| PyTorch | Model training and export |
| ExecuTorch | On-device AI inference |
| XNNPACK | ARM CPU inference optimization |
| MobileNetV3-Small | Visual defect classification |
| Qwen2.5-0.5B-Instruct | AI report generation |
| all-MiniLM-L6-v2 | Text embedding generation |
| FAISS | Vector database and similarity search |
| OpenCV | Camera acquisition and image processing |
| SQLite | Local inspection database |
| FastAPI | Backend application |
| Uvicorn | ASGI web server |
| HTML, CSS, JavaScript | Dashboard development |
| Git LFS | Large AI model storage |

## 7. AI Model Configuration

| Parameter | Computer Vision | Embedding Model | Language Model |
|---|---|---|---|
| Model | MobileNetV3-Small | all-MiniLM-L6-v2 | Qwen2.5-0.5B-Instruct |
| Runtime | ExecuTorch | ExecuTorch | ExecuTorch |
| Backend | XNNPACK | XNNPACK | XNNPACK |
| Model Format | PTE | PTE | PTE |
| Input Configuration | 224 x 224 | 256 Tokens | 1024 Token Context |
| Model Size | 5.83 MiB | 86.16 MiB | 785.23 MiB |
| Application | Defect Classification | Document Retrieval | Report Generation |

## 8. Model Optimization

Deploying a language model on a Raspberry Pi requires optimization due to its limited computational resources and available memory.

The original Qwen2.5-0.5B-Instruct model was optimized using quantization and exported to ExecuTorch.

The optimized configuration uses:

- Dynamic INT8 activation quantization
- INT4 linear layer weights
- Quantization group size of 32
- Floating-point embedding weights
- XNNPACK CPU backend
- Maximum context configuration of 1024 tokens

### Language Model Performance Comparison

| Parameter | Original Model | Optimized Model |
|---|---:|---:|
| Model Size | 2404.46 MiB | 785.23 MiB |
| Process Memory Usage (RSS) | 2608.91 MiB | 1216.08 MiB |
| Prefill Throughput | 2.93 tokens/sec | 12.83 tokens/sec |
| Decode Throughput | 0.45 tokens/sec | 1.02 tokens/sec |
| Generation Call Duration | 137.59 sec | 37.15 sec |

The optimized model achieved approximately:

- 67.34% reduction in model size
- 53.39% reduction in process memory usage
- 4.38x improvement in prefill throughput
- 2.28x improvement in decoding throughput
- 3.70x improvement in generation call duration

These results were obtained during development on the Raspberry Pi 4 using a short benchmark consisting of 30 prompt tokens and 31 generated tokens. The original and optimized models use different context configurations.

## 9. System Performance

| Parameter | Observed Result |
|---|---:|
| Computer Vision Model Size | 5.83 MiB |
| Average CV Inference Latency | Approximately 22 ms |
| End-to-End Inspection Throughput | Approximately 8.3 FPS |
| Embedding Model Size | 86.16 MiB |
| Average Embedding Inference Latency | Approximately 478 ms |
| Optimized Language Model Size | 785.23 MiB |
| Indexed Knowledge Chunks | 2933 |
| Default Inspection Window | 5 seconds |
| Default Confidence Threshold | 0.70 |
| MPU6050 Target Sampling Frequency | 100 Hz |

The performance values are measurements obtained during prototype development. Actual performance depends on system load, available memory and input conditions.

Computer vision inference latency does not represent classification accuracy.

## 10. Hardware Connections

### MPU6050

| MPU6050 Pin | Raspberry Pi GPIO | Physical Pin |
|---|---|---:|
| VCC | 3.3V | 1 |
| GND | GND | 6 |
| SDA | GPIO 2 | 3 |
| SCL | GPIO 3 | 5 |

Communication Protocol: I2C

I2C Address: `0x68`

### DHT22

| DHT22 Pin | Raspberry Pi GPIO | Physical Pin |
|---|---|---:|
| VCC | 3.3V | 17 |
| DATA | GPIO 4 | 7 |
| GND | GND | 9 |

A suitable pull-up resistor between DATA and 3.3V is required when using a bare DHT22 sensor.

## 11. Project Structure

```text
FactoryMind_AI/
|
|-- main.py
|-- infrencing.py
|-- factorymind_llm.py
|-- embedding_engine.py
|-- llm_engine.py
|-- llm_infrencing.py
|-- rag_query.py
|-- ingest_knowledge.py
|-- training.py
|-- model_converrsion.py
|
|-- app/
|   |-- __init__.py
|   |-- main.py
|   |-- cv_service.py
|   |-- sensor_service.py
|   |-- buzzer_service.py
|   |
|   |-- templates/
|   |   |-- index.html
|   |
|   |-- static/
|       |-- app.js
|       |-- style.css
|       |-- sensors.js
|       |-- sensors.css
|
|-- models/
|   |-- factorymind_cv_xnnpack.pte
|   |-- factorymind_cv_classes.json
|   |-- llm_quantized_v2/
|   |-- embeddings_executorch/
|
|-- data/
|   |-- knowledge_base/
|   |-- vector_store/
|   |-- cv_reports/
|   |-- factorymind.db
|
|-- reports/
|   |-- llm_reports/
|
|-- .gitignore
|-- .gitattributes
|-- README.md
```

The above structure represents the main project files. Additional model export, training and testing scripts are included in the repository.

## 12. Installation and Setup

### 12.1 System Requirements

- Raspberry Pi 4
- 64-bit Raspberry Pi OS or compatible Debian Linux
- Python 3.11
- Git
- Git LFS
- USB Webcam
- Sufficient storage for AI models

### 12.2 Install System Dependencies

```bash
sudo apt update

sudo apt install -y \
    git \
    git-lfs \
    curl \
    ca-certificates \
    build-essential \
    cmake \
    pkg-config \
    libopenblas-dev \
    libgl1 \
    libglib2.0-0 \
    v4l-utils
```

### 12.3 Clone the Repository

Replace the repository URL with the HTTPS URL available under the GitHub Code button.

```bash
git lfs install

git clone YOUR_REPOSITORY_URL FactoryMind_AI

cd FactoryMind_AI

git lfs pull
```

Git LFS is required to download the complete ExecuTorch model files.

### 12.4 Install UV and Create a Virtual Environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

export PATH="$HOME/.local/bin:$PATH"

uv python install 3.11

uv venv --python 3.11 .venv

source .venv/bin/activate
```

### 12.5 Install ExecuTorch and PyTorch

```bash
uv pip install --only-binary=:all: \
    --index https://download.pytorch.org/whl/cpu \
    "executorch==1.6.0+cpu" \
    "torch==2.15.0+cpu" \
    "torchvision==0.29.2+cpu"
```

### 12.6 Install Application Dependencies

```bash
uv pip install \
    "transformers==5.0.0rc1" \
    "tokenizers==0.22.2" \
    numpy \
    pillow \
    opencv-python \
    faiss-cpu \
    fastapi \
    uvicorn \
    jinja2 \
    pydantic
```

### 12.7 Install Sensor Dependencies

```bash
uv pip install \
    smbus2 \
    adafruit-circuitpython-dht \
    lgpio \
    "gpiod>=2.2.2,<3"
```

Verify the installed dependencies:

```bash
uv pip check
```

The installation commands are based on the development environment. Package compatibility may vary depending on the operating system and hardware architecture.

### 12.8 Enable I2C

Open the Raspberry Pi configuration utility:

```bash
sudo raspi-config
```

Navigate to:

```text
Interface Options -> I2C -> Enable
```

Reboot the Raspberry Pi if required.

Check the connected I2C devices:

```bash
sudo apt install -y i2c-tools

i2cdetect -y 1
```

The MPU6050 should appear at address `0x68`.

## 13. Running the Application

Navigate to the project directory:

```bash
cd FactoryMind_AI
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Start the application:

```bash
python -u -X faulthandler main.py
```

The main launcher starts the integrated application and web dashboard.

Open the following URL in the Raspberry Pi browser:

```text
http://localhost:8000
```

To access the dashboard from another computer, find the Raspberry Pi IP address:

```bash
hostname -I
```

Open the following address in the browser:

```text
http://RASPBERRY_PI_IP:8000
```

Both devices must be connected to the same local network.

## 14. Performing Visual Inspection

1. Connect the USB camera to the Raspberry Pi.
2. Launch the FactoryMind AI application.
3. Open the web dashboard.
4. Set the camera index to 0.
5. Set the observation window to 5 seconds.
6. Set the confidence threshold to 0.70.
7. Start the inspection.
8. Place the sample casting image in front of the camera.
9. Observe the inspection statistics and classification results.
10. View the automatically generated inspection reports.

AI report generation runs asynchronously and may take a few minutes depending on the available computational resources.

## 15. Standalone Computer Vision Inference

The computer vision module can also be executed independently to view the live camera inference.

Stop dashboard inspection before running the standalone camera module.

```bash
source .venv/bin/activate

python infrencing.py \
    --camera 0 \
    --window 5 \
    --threshold 0.70
```

Press `Q` to stop the camera inference.

## 16. Data Storage

FactoryMind AI uses local storage for inspection results, retrieved knowledge and generated reports.

| Data | Storage Location |
|---|---|
| Inspection Database | data/factorymind.db |
| Computer Vision Reports | data/cv_reports/ |
| Industrial Documents | data/knowledge_base/ |
| FAISS Vector Database | data/vector_store/ |
| AI-Generated Reports | reports/llm_reports/ |
| AI Models | models/ |

The application does not require an external database server or cloud inference API.

## 17. Applications

The proposed system can be adapted for applications such as:

- Industrial casting inspection
- Manufacturing quality control
- CNC machine monitoring
- Industrial equipment monitoring
- Maintenance assistance
- Automated inspection documentation
- Edge AI-based factory automation
- Industrial knowledge management

## 18. Advantages

- Local AI inference without cloud dependency.
- Reduced model size through quantization.
- Deployment on resource-constrained ARM hardware.
- Local storage of industrial inspection data.
- Integration of visual inspection and sensor monitoring.
- Automated AI-assisted report generation.
- Access to industrial knowledge through local document retrieval.
- Modular architecture for further industrial applications.

## 19. Current Implementation Scope

FactoryMind AI is an industrial monitoring and quality inspection prototype.

The computer vision model performs binary defect classification rather than defect localization or severity estimation.

The current language model is Qwen2.5-0.5B-Instruct. Sensor measurements are monitored separately from the AI report-generation pipeline.

The DHT22 sensor may produce intermittent communication errors. Vibration measurements require calibration before they can be used for machine fault diagnosis.

The generated AI recommendations are intended to assist industrial operators and should be verified before taking maintenance or safety-related decisions.

The application is intended for demonstration and research purposes and is not a certified industrial safety system.

## 20. Conclusion

FactoryMind AI demonstrates the integration of computer vision, local language models, retrieval-augmented generation and hardware sensor monitoring on an ARM-based edge computing platform.

The use of ExecuTorch and XNNPACK enables the deployment of multiple AI models on a Raspberry Pi 4. Model quantization reduces the memory and storage requirements of the language model while improving its inference performance.

By combining visual quality inspection, local industrial knowledge retrieval, sensor monitoring and automated reporting, the project demonstrates a practical approach towards intelligent and accessible industrial edge AI systems.

## 21. Acknowledgements

This project was developed as part of the Bharat AI-SoC Challenge 2026–27.

The development makes use of the following open-source technologies:

- Arm
- PyTorch
- ExecuTorch
- XNNPACK
- Qwen
- Hugging Face
- Sentence Transformers
- FAISS
- OpenCV
- FastAPI
- Raspberry Pi

The datasets, pretrained models and industrial reference documents used in this project remain subject to their respective licenses and usage permissions.
