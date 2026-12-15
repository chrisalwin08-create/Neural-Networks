# 🧠 NeuroLab – Neural Network Explorer

An interactive, dual-engine AI/ML virtual laboratory and educational platform covering the complete **UNIT V – Neural Networks** syllabus. Built for college technical demonstrations, academic presentations, and hands-on neural network experimentation.

Live App: https://neural-networks-cvjg6xngduzrgd8lrsp6kd.streamlit.app/  
Repository: https://github.com/chrisalwin08-create/Neural-Networks

---

## Complete UNIT V Syllabus Coverage (15/15 Topics)

Every syllabus topic includes mathematical derivations, user-controlled experiments, interactive Plotly visualizations, and graded MCQ quizzes:

1. **Perceptron** — Rosenblatt binary step neuron, learning rule updates, logic gates (`AND`, `OR`, `NAND`, `XOR`), linear separability analysis
2. **Multilayer Perceptron (MLP)** — Multi-layer dense networks solving non-linear manifolds (`XOR`, `Two Moons`, `Concentric Circles`, `3-Class Spiral`)
3. **Activation Functions** — Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax (with live scalar probe, derivatives, and temperature-scaled Softmax calculator)
4. **Network Training** — Train/validation splits, loss computation (`MSE`, `BCE`, `CCE`), epoch loops, early stopping
5. **Gradient Descent Optimization** — Batch Gradient Descent convergence dynamics and learning rate sensitivity
6. **Stochastic Gradient Descent (SGD)** — Pure SGD (`B=1`), Mini-Batch SGD, SGD + Momentum, and Adam optimization race
7. **Error Backpropagation** — Exact step-by-step numerical trace showing $z^{(l)}, a^{(l)}, \hat{y}, L, \delta^{(l)}, \nabla W^{(l)}$, and $W_{\text{new}}$
8. **Shallow Networks vs Deep Networks** — Width vs depth comparison on non-linear 2D boundaries and parameter efficiency
9. **Unit Saturation** — Pre-activation histograms and local derivative collapse analysis
10. **Vanishing Gradient Problem** — Layer-wise gradient L2 norm $\|\nabla W^{(l)}\|_2$ tracking across 2–12 layers comparing Sigmoid, Tanh, ReLU, and Leaky ReLU
11. **ReLU** — Sparse activation properties, Dying ReLU failure experiment, and Leaky ReLU recovery
12. **Hyperparameter Tuning** — Multi-trial sweep across learning rates, optimizers, architectures, and batch sizes with one-click preset transfer
13. **Batch Normalization** — Mini-batch $\mu_B, \sigma_B^2$, learnable $\gamma, \beta$, before/after distribution histograms, and convergence speedup
14. **Regularization (L1 & L2)** — Weight sparsity (Lasso) vs weight decay (Ridge), train-val gap reduction, and decision boundary smoothing
15. **Dropout** — Inverted dropout masking during training, live disabled-neuron graph visualization, and verified deterministic inference (`p = 0`)

---

## Key Platform Capabilities

### 1. Three Multi-Modal Input Systems
- **Numerical Data:** CSV & Excel (`.xlsx`/`.xls`) upload, 8 built-in benchmark datasets, missing value handling (`mean`, `median`, `mode`, `drop`), feature/target selection, Min-Max / Z-Score scaling, train/test split.
- **Medical Image Data:** PNG/JPG/JPEG & optional DICOM (`.dcm` via `pydicom`) upload, built-in de-identified synthetic educational phantoms (`Chest X-Ray Phantom`, `Brain MRI Phantom`), resizing, normalization, Custom CNN from scratch, Transfer Learning (`MobileNetV2`, `ResNet50`), confusion matrix, and single-image prediction explorer.
- **Live Sensor Data:** Built-in multi-channel IoT/biomedical sensor simulator (works without physical hardware), USB Serial (`pyserial`) for ESP32/Arduino, Wi-Fi/HTTP JSON/CSV polling, MQTT (`paho-mqtt`) snapshot subscriber, real-time streaming plots, CSV export, and direct bridge into ML training.

### 2. Dual Neural Network Engines
- **Manual NumPy Engine (`core/numpy_nn.py`):** Pure NumPy `Perceptron` and `NumpyMLP` with analytical backpropagation, BatchNorm forward/backward, inverted dropout, L1/L2 penalties, GD/SGD/Mini-Batch/Momentum/Adam, and step-by-step mathematical caching.
- **TensorFlow / Keras Engine (`core/tf_engine.py`):** MLP, DNN, Custom CNN, and Transfer Learning (`MobileNetV2` / `ResNet50`) with `EarlyStopping` callbacks and graceful fallback when TF is unavailable.

### 3. Smart Algorithm Recommendation, Comparison, Persistence & PDF Reports
- **Smart Recommender (`modules/recommender.py`):** Analyzes dataset modality, sample count, dimensionality, classes, linear separability probe, and compute resources.
- **Interactive Neural Network Visualizer (`visualizations/nn_visualizer.py`):** Inspect architecture weights, forward activations, backward gradient magnitudes, and dropout masks on a live Plotly network graph.
- **Experiment Management (`core/experiment_store.py`):** SQLite persistence to save, inspect, compare, export (CSV/JSON), and delete experiments.
- **PDF Report Generator (`utils/pdf_report.py`):** Downloadable academic PDF reports with architecture, hyperparameters, evaluation metrics, training curves, confusion matrix, interpretation, and conclusion.

---

## Project Architecture

```text
Neural-Networks/
├── app.py                        # Clean Streamlit application entrypoint & navigation
├── requirements.txt              # Compatible dependencies (Streamlit Cloud ready)
├── pytest.ini                    # Pytest configuration
├── .streamlit/config.toml        # Hybrid Dark Navy theme & sidebar config
├── core/                         # NumPy NN engine, TensorFlow/Keras engine, losses, activations, SQLite store
├── modules/                      # Data pipeline, Medical image pipeline, Sensor pipeline, Recommender, Learning Center data
├── pages/                        # 13 complete interactive Streamlit workspace pages
├── visualizations/               # Interactive Plotly neural network graph, training curves, confusion matrix, 2D boundaries
├── utils/                        # Hybrid Dark/Light theme, reusable UI components, fpdf2 PDF report generator
├── datasets/sample_data/         # Lightweight sample CSV datasets
├── data/                         # Runtime SQLite experiment storage (gitignored .db)
├── assets/                       # Static visual assets
└── tests/                        # Mathematical unit tests, pipeline integration tests, Streamlit AppTest suite
```

---

## Local Setup & Execution

```bash
git clone https://github.com/chrisalwin08-create/Neural-Networks.git
cd Neural-Networks
pip install -r requirements.txt
streamlit run app.py
```

### Running Automated Tests

```bash
pytest -v
```

---

## Streamlit Community Cloud Deployment Notes

- Entrypoint: `app.py`
- Dependencies: `requirements.txt` (includes `pydicom`, `paho-mqtt`, `pyserial`, `fpdf2`, `tensorflow`)
- Hardware interfaces (USB Serial / local Wi-Fi ESP32) degrade gracefully in cloud sandboxes; the built-in **Live Sensor Simulator** provides full real-time streaming functionality without physical hardware.
- Transfer learning automatically falls back to random weight initialization if external ImageNet weight downloads are blocked offline.

---

## Educational Disclaimer

This application is intended strictly for educational demonstrations and academic learning. Synthetic and sample medical phantom images are **not** intended for clinical diagnosis.
