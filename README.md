# SATYA-Shield Visual Engine (MVP)

SATYA-Shield is a comprehensive, multi-modal deepfake detection architecture designed to process images, video, audio, and text through independent forensic engines. 

This repository contains the **Visual Engine MVP (Version 0.1)**, an offline-capable, CPU-optimized proof-of-concept demonstrating the core image-processing pipeline. It leverages a state-of-the-art vision encoder fine-tuned on a hyperspherical feature manifold for cross-benchmark generalizability.

## Architecture

* **AI Engine (Research Layer):** Utilizes an OpenAI CLIP ViT-Large backbone.
* **Backend Infrastructure:** Built from the ground up using **FastAPI** to provide a decoupled, production-ready REST API.
* **Hardware Portability:** Engineered specifically for **CPU-only inference**, guaranteeing flawless execution across different hardware architectures without complex GPU/CUDA dependencies.
* **Offline Containerization:** Model weights are fully cached locally, ensuring zero dependency on internet connectivity during deployment.

## Installation & Setup

1. **Prerequisites:** Ensure Python 3.10+ is installed on your machine.
   * *If Python is not installed:* Download it directly from [python.org](https://www.python.org/downloads/) or search for "Python 3" in the Microsoft Store. Ensure you check the box that says **"Add Python to PATH"** during installation.
2. **Install Dependencies:**
   Navigate to the root directory in your terminal and run:
   ```bash
   pip install -r requirements.txt
   ```
3. **Model Weights:**
   This project is configured to load the foundational model weights from the local `models_cache` directory. Ensure this directory is present in the project folder before running.

## Running the API Server

To start the Tier-1 Visual Engine, simply execute the startup script:

**Windows:**
```cmd
.\start_demo.bat
```

**Manual Startup:**
```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## API Documentation & Usage

Once the server is running, the API provides an interactive OpenAPI (Swagger) interface conforming to OAS 3.1 standards.

1. Navigate to [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your web browser.
2. Expand the `POST /predict` endpoint.
3. Click **"Try it out"** and upload an image file.
4. Click **"Execute"**. The engine will return a JSON response containing the mathematical deepfake risk score.

### Example Response
```json
{
  "risk_score_percentage": 98.45,
  "raw_probabilities": {
    "real": 0.0155,
    "fake": 0.9845
  }
}
```
