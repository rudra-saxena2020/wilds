# QUICKSTART – Wildfire Burn Severity Flask App

## Status
✅ Project is set up and working.
- Flask app imports successfully.
- All dependencies installed.
- Virtual environment `.venv/` is ready.
- Awaiting model file (`.h5`) or dataset to train.

## Fast Setup (if you haven't already)

1. **Activate venv** (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

2. **Download dataset** (choose one):
   - Python helper (tries `kagglehub` → Kaggle API → CLI):
   ```powershell
   python download_dataset.py --output data
   ```
   - Or PowerShell helper (requires Kaggle token at `%USERPROFILE%\.kaggle\kaggle.json`):
   ```powershell
   .\download_kaggle_dataset.ps1 -OutputDir data -Unzip
   ```

3. **Train model** (optional, if you downloaded dataset):
```powershell
python train_efficientnet.py
# This saves model/wildfire_cnn.h5 and model/class_indices.json
```

4. **Run Flask app**:
```powershell
python app.py
# Opens on http://127.0.0.1:5000/
```

## File Layout

```
wilds/
├── app.py                       ← Main Flask app (auto-discovers models)
├── train_model.py              ← Simple CNN trainer
├── train_efficientnet.py       ← EfficientNetB0 trainer (recommended)
├── download_dataset.py         ← Dataset downloader (tries kagglehub/Kaggle API/CLI)
├── requirements.txt            ← Dependencies (Flask, TensorFlow, etc)
├── README.md                   ← Full documentation
├── QUICKSTART.md               ← This file
│
├── model/                      ← Place .h5 models here
│   ├── h03v06/                ← Your uploaded models (if any)
│   ├── h03v07/                ← Your uploaded models (if any)
│   └── class_indices.json     ← Auto-generated mapping (optional)
│
├── static/
│   └── uploads/               ← User-uploaded images go here
│
└── templates/
    ├── index.html             ← Upload page
    └── result.html            ← Prediction results page
```

## Key Features

### Auto-Discovery
- `app.py` searches `model/` **recursively** for `.h5` files.
- Prefers `wildfire_cnn.h5` if present, else uses first found.
- Automatically loads `class_indices.json` if available (no manual edits needed).

### Datasets Supported
- **Elmadafri Wildfire Dataset** (default): `elmadafri/the-wildfire-dataset`
- **BlitzRider Wildland Fire Severity**: `blitzrider/wildland-fire-burn-severity-classification`
  (Edit `download_dataset.py` to change)

### Models
- **Simple CNN** (`train_model.py`): Fast, good for testing.
- **EfficientNetB0** (`train_efficientnet.py`): Better accuracy, still lightweight.

## If You Already Have a Model

1. Place your `.h5` file anywhere under `model/` (e.g., `model/my_model.h5`).
2. (Optional) Place a `class_indices.json` next to it with the class mapping:
   ```json
   {"high": 0, "low": 1, "medium": 2}
   ```
3. Run `python app.py` — it will auto-discover and load.

## Troubleshooting

**"No model file found"** message on startup?
- Place a `.h5` model file under `model/` folder.
- Or train one: `python train_efficientnet.py` (requires dataset).

**Download fails?**
- Install Kaggle credentials: `pip install kaggle` + place token at `%USERPROFILE%\.kaggle\kaggle.json`.
- Or run: `python download_dataset.py --output data` (fallback methods).

**TensorFlow import errors?**
- Ensure venv is active: `.\.venv\Scripts\Activate.ps1`
- Reinstall: `pip install -r requirements.txt`

**Flask won't start?**
- Check port 5000 is free: `netstat -ano | findstr :5000`
- Or use: `python app.py --port 5001`

## Next Steps

1. **Download & train** (if you don't have a model):
   ```powershell
   python download_dataset.py --output data
   python train_efficientnet.py
   ```

2. **Run the app**:
   ```powershell
   python app.py
   ```

3. **Test in browser**: http://127.0.0.1:5000/

Enjoy! 🔥
