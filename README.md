# AI-Powered Driver Drowsiness Detection & Car Dashboard

A professional-grade real-time driver drowsiness detection system upgraded with MediaPipe Face Mesh, a Hybrid CNN-LSTM temporal model, and a Streamlit-based "Car App" Dashboard.

## 🚀 2026 Edition Key Features
- **Demo Simulation Mode**: Includes high-fidelity photorealistic scenarios for Drowsiness and Yawning to demonstrate system behavior without a live subject.
- **Neural Vision Engine (v2026)**: Ultra-responsive MediaPipe Face Mesh integration.
- **Head Pose Intelligence**: Detects "micro-napping" and distraction through head-nodding (Pitch) analysis.
- **Futuristic Glassmorphism Dashboard**: A premium, state-of-the-art Streamlit UI with multi-tab navigation and real-time telemetry.
- **Multi-Stage Alert Logic**: Dynamic fatigue scoring (Mild, Moderate, Critical) with adaptive hardware triggers.
- **Smart City V2I Simulation**: Realistic Edge Node communication simulation for autonomous infrastructure.
- **Hybrid CNN-LSTM Model**: Temporal behavior analysis for predictive drowsiness detection.

## 🛠️ Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Hybrid System (Optional)**:
   ```bash
   python train.py
   ```

3. **Launch the Car App Dashboard**:
   ```bash
   streamlit run app.py
   ```
   *This will open the dashboard in your web browser (ideal for car head units/tablets).*

## 📂 Project Structure
- `app.py`: The main Streamlit Dashboard application.
- `drowsiness_detection.py`: The core AI detection engine (MediaPipe + Logic).
- `model.py`: Hybrid CNN-LSTM and SVM architecture definitions.
- `hardware_interface.py`: Logic for car sensor serial communication.
- `train.py`: Training script for temporal behavior analysis.

## ⚙️ How it Works
1. **Landmark Extraction**: MediaPipe Face Mesh extracts eye and mouth landmarks.
2. **Behavioral Metrics**: The system calculates EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio).
3. **Temporal Analysis**: A sliding window of 10 frames is processed to detect prolonged closure or frequent yawning.
4. **Alert Trigger**: If fatigue thresholds are met, the system triggers:
   - On-screen visual warnings.
   - Audio beep alarms.
   - Hardware signals to car sensors (if enabled).

---
*Developed for real-time car safety integration.*
