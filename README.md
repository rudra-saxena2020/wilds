# Wildfire Burn Severity – Flask + EfficientNetB0 CNN

A professional web app for assessing wildfire burn severity (Low / Medium / High) using a trained EfficientNetB0 model and Flask.

## Features

✅ **Drag-and-drop image upload** with preview  
✅ **Real-time CNN predictions** with confidence scores  
✅ **Color-coded severity visualization** (Green/Low, Orange/Medium, Red/High)  
✅ **Class probability table** for all burn severity levels  
✅ **Modern responsive UI** with smooth animations  
✅ **Auto-discovery of trained models** under `model/` folder  
✅ **Automatic class mapping** from `class_indices.json`  

## Project Structure

```
wilds/
├── app.py                    ← Main Flask server
├── train_efficientnet.py     ← EfficientNetB0 trainer
├── train_model.py            ← Simple CNN trainer (optional)
├── create_synthetic_dataset.py  ← Generate test data
├── download_dataset.py       ← Download real Kaggle datasets
│
├── model/                    ← Trained models (auto-discovered)
│   ├── wildfire_cnn.h5       ← Trained model file
│   └── class_indices.json    ← Class mapping
│
├── dataset/                  ← Training data
│   ├── train/{low,medium,high}/
│   └── val/{low,medium,high}/
│
├── templates/
│   ├── index.html            ← Upload page
│   └── result.html           ← Prediction results
│
├── static/
│   ├── style.css             ← Modern styling
│   └── uploads/              ← User-uploaded images
│
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Setup Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Flask App (Ready Now!)

```powershell
python app.py
```

Open in browser: **http://127.0.0.1:5000**

The app is **pre-trained** and ready to use! Upload an image to see predictions.

## Training a New Model

### Option A: Use Synthetic Data (Quick Test)

```powershell
python create_synthetic_dataset.py
python train_efficientnet.py
```

Model saves to `model/wildfire_cnn.h5` automatically.

### Option B: Use Real Kaggle Dataset

```powershell
# Download Elmadafri Wildfire Dataset
python download_dataset.py --output dataset

# Train EfficientNetB0
python train_efficientnet.py
```

**Note:** Requires Kaggle API credentials (`kaggle.json` in `%USERPROFILE%\.kaggle\`)

## How It Works

1. **Upload** an image (satellite/aerial photo)
2. **Flask processes** with pre-trained EfficientNetB0
3. **Results display** with:
   - Predicted burn severity (Low/Medium/High)
   - Confidence score (0-100%)
   - Per-class probabilities

## Model Details

- **Architecture:** EfficientNetB0 (transfer learning from ImageNet)
- **Input:** 224×224 RGB images
- **Output:** 3 classes (high, low, medium burn severity)
- **Training:** ~20 epochs on 90 images (synthetic)
- **Model size:** ~15.5 MB

## Troubleshooting

**"No model loaded" message?**
- Ensure `model/wildfire_cnn.h5` exists in the `model/` folder
- Flask auto-discovers models recursively

**Port 5000 already in use?**
- Edit `app.py` last line: `app.run(debug=True, port=5001)`

**TensorFlow import errors?**
- Reinstall: `pip install -r requirements.txt`

## Files

| File | Purpose |
|------|---------|
| `app.py` | Flask server with routes & model loading |
| `train_efficientnet.py` | EfficientNetB0 CNN trainer (recommended) |
| `train_model.py` | Simple CNN trainer (alternative) |
| `create_synthetic_dataset.py` | Generate test images |
| `download_dataset.py` | Download Kaggle datasets |
| `requirements.txt` | Python dependencies |

## Next Steps

- **Improve accuracy:** Download real Kaggle data → retrain → deploy
- **Production deployment:** Use Gunicorn/uWSGI instead of Flask dev server
- **GPU acceleration:** Install CUDA + TensorFlow GPU version
- **Mobile app:** Export model to TFLite for mobile

---

**Status:** ✅ Ready to use  
**Model:** ✅ Trained & loaded  
**UI:** ✅ Modern responsive design
