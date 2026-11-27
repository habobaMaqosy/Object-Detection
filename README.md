# Pink Sky — AI Bird Detection

## 1. Put your model in this folder
Copy your trained `best.pt` file into the same folder as `app.py`.

Expected structure:
```text
PinkSky/
  app.py
  best.pt
  requirements.txt
```

## 2. Create and activate a virtual environment (recommended)

Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CUDA-enabled NVIDIA GPU, install the PyTorch build that matches your CUDA setup from the official PyTorch installation selector before installing the remaining requirements. If CUDA is unavailable, the app automatically uses CPU inference.

## 4. Run
```bash
streamlit run app.py
```

## Notes
- The app uses your trained weights (`best.pt`), not the generic pretrained model.
- Image inference defaults to 960 pixels; video defaults to 640 for speed.
- Video analysis can take time, especially on CPU. Set "Analyze every Nth frame" to 2, 3, or 5 to speed it up.
- Supported video uploads: MP4, MOV, AVI, MKV. MP4/H.264 is the safest format.
- Optional: set `PINKSKY_MODEL` to a different model path if your weights are stored elsewhere.
