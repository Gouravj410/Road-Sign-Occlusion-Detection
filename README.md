# Road Sign Occlusion Detection (Multi-Task Custom CNN)

A reproducible TensorFlow/Keras Computer Vision project that constructs a custom multi-task Convolutional Neural Network (CNN) to simultaneously:

1. **Classify** traffic signs into 43 categories from the German Traffic Sign Recognition Benchmark (GTSRB).
2. **Detect** whether a traffic-sign image is synthetically occluded (`0 = Not Occluded`, `1 = Occluded`).

---

## Project Structure

```text
Road-Sign-Occlusion-Detection/
│
├── notebooks/
│   └── Road_Sign_Occlusion_Detection.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_road_sign_cnn.keras
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── occlusion_generator.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── figures/
├── reports/
│   └── Road_Sign_Occlusion_Report.docx
│
├── requirements.txt
└── README.md
```

---

## Installation

1. Ensure Python 3.10+ is installed.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Setup (GTSRB)

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** from:
<https://benchmark.ini.rub.de/gtsrb_dataset.html>

- **Automatic Setup:** Running `notebooks/Road_Sign_Occlusion_Detection.ipynb` (or `src.data_loader.download_gtsrb("data/raw")`) automatically downloads and extracts the official `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`, and `GTSRB_Final_Test_GT.zip` archives into `data/raw/`.
- **Manual Setup:** Alternatively, download the three official ZIP archives and extract them into `data/raw/` so that `data/raw/GTSRB/Final_Training/Images/`, `data/raw/GTSRB/Final_Test/Images/`, and `data/raw/GT-final_test.csv` exist.

---

## Execution Instructions

1. Launch Jupyter Notebook or JupyterLab from the project root:

```bash
jupyter notebook notebooks/Road_Sign_Occlusion_Detection.ipynb
```

2. Run all cells from top to bottom (`Kernel -> Restart & Run All`), or execute non-interactively via `nbconvert`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Road_Sign_Occlusion_Detection.ipynb
```

Running the notebook end-to-end will:
- Load, resize (`64 x 64` RGB), and normalize (`[0, 1]`) the GTSRB dataset.
- Create a stratified 80/20 train/validation split while keeping the official test set separate.
- Generate reproducible synthetic occlusions (`leaf`, `mud`, `graffiti`, `shape`) with exact binary labels (`0` or `1`).
- Train the custom dual-output CNN (`sign_class` and `occlusion` heads) with `EarlyStopping` and `ModelCheckpoint`.
- Save the best model to `models/best_road_sign_cnn.keras` and evaluation summary to `models/evaluation_results.json`.
- Generate and save all 10 required visualization plots into `figures/`.
- Demonstrate reusable inference via `src.predict.predict_road_sign()`.

---

## Important Note on Occlusion Probability

The `occlusion_probability` returned by the sigmoid head represents the model's estimated likelihood of **synthetic occlusion** under the trained distribution. It should be treated as an auxiliary indicator rather than a guaranteed measure of real-world driving safety.
