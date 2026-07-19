# 🏭 Textile Machine Failure Prediction System

![Project Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)
![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)

This repository contains a complete, end-to-end Machine Learning project that predicts the failure of textile machines based on historical sensor data. The project has been restructured from a Colab notebook into a professional Python package with an interactive web dashboard for easy deployment.

---

## 🚀 Features

- **Robust Predictive Model:** Utilizes a Gradient Boosting Classifier optimized through GridSearchCV.
- **Interactive Dashboard:** Built with Gradio to provide real-time, single-machine predictions through an intuitive GUI.
- **Batch Processing:** Allows users to upload a CSV file and get predictions on thousands of machines instantly.
- **Visual Reports:** Automatically generates ROC curves, Confusion Matrices, Precision-Recall curves, and Feature Importance charts during training.

## 📁 Directory Structure

```text
.
├── docs/                                # Projects Docs directory
│   └── Research_Paper_Machine_Learning.pdf
├── data/                                # Dataset directory
│   └── textile_machine_data.csv
├── models/                              # Serialized ML models and scalers
│   └── .gitkeep
├── notebooks/                           # Original Jupyter/Colab notebooks
│   └── Maintaince_Prediction_Model.ipynb
├── reports/                             # Generated visual metrics and graphs
│   └── .gitkeep
├── src/                                 # Source code modules
│   ├── __init__.py
│   ├── app.py                           # Gradio web dashboard
│   ├── train.py                         # Model training and optimization script
│   └── visualization.py                 # Graph plotting utilities
├── .gitignore
├── requirements.txt                     # Project dependencies
└── README.md
```

*Note: The `.pkl` files and `reports/*.png` are generated dynamically and excluded from version control via `.gitignore`.*

---

## 🛠️ Setup & Installation

**1. Clone the repository:**
```bash
git clone https://github.com/HammadIsmail/textile-machine-failure-prediction.git
cd textile-machine-failure-prediction
```

**2. Create a virtual environment (Recommended):**
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## 🧠 Training the Model

Before running the web app, you must train the model so that the `.pkl` artifact files are generated inside the `models/` directory.

To run a fast training pipeline (using pre-optimized parameters):
```bash
python src/train.py
```

To run training with hyperparameter optimization (GridSearchCV):
```bash
python src/train.py --tune
```

The script will:
1. Load data from `data/textile_machine_data.csv`.
2. Train the Gradient Boosting Classifier.
3. Optimize the decision threshold for a high recall score (catching as many failures as possible).
4. Save performance graphs in the `reports/` folder.
5. Serialize the models and scalers into the `models/` folder.

---

## 🖥️ Launching the Dashboard

Once the model is trained, start the interactive Gradio web application:
```bash
python src/app.py
```

This will launch a local server (typically at `http://localhost:7860`). Open that URL in your browser to access the dashboard.

### Dashboard Capabilities:
- **Single Machine Prediction:** Use sliders to input sensor readings (Temperature, Vibration, RPM, etc.) and receive a real-time risk assessment, complete with a gauge chart and feature importance breakdown.
- **Batch Prediction:** Upload a dataset of multiple machines (CSV format) to predict failure risks in bulk. Download the results with predictive probabilities attached.

---

## 📊 Model Information

- **Algorithm:** Gradient Boosting Classifier
- **Key Features Analyzed:** Temperature, Bearing Temperature, Motor Current, Noise Level, Vibration, Power Consumption, Operating Hours, RPM, and Yarn Tension.
- **Performance:** Optimized for high Recall to ensure potential machine failures are flagged for maintenance, minimizing costly unexpected downtime.

