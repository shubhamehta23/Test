# Space Station Safety Equipment Detection (YOLO)

Detect 7 types of safety equipment inside a space station using a YOLO-based model and a synthetic dataset.

## Classes
1. Oxygen Tank
2. Nitrogen Tank
3. First Aid Box
4. Fire Alarm
5. Safety Switch Panel
6. Emergency Phone
7. Fire Extinguisher

## Folder Structure
```
space-station-safety-yolo/
├── app/
│   └── app.py                     # Streamlit demo app
├── config.yaml                    # Training config
├── data/
│   ├── data.yaml                  # Dataset YAML (YOLO format)
│   └── generate_dataset.py        # Synthetic dataset generator
├── docs/
│   └── report_template.py         # Generates DOCX report template
├── predict.py                     # Inference script
├── requirements.txt               # Python dependencies
├── runs/                          # Training & inference outputs
└── train.py                       # Training script
```

## Setup
You can use Conda or pip. Python 3.9+ recommended.

### Conda
```bash
conda create -n yolo-safety python=3.10 -y
conda activate yolo-safety
pip install -r requirements.txt
```

### Pip (venv)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Generate Synthetic Dataset
This creates a small synthetic dataset in YOLO format.
```bash
python data/generate_dataset.py --out data/dataset --train 120 --val 40 --test 40 --imgsz 640 --seed 42
```
The dataset directory will contain `train/`, `val/`, `test/` with `images/` and `labels/` subfolders.

## Train
Edit hyperparameters in `config.yaml` if needed.
```bash
python train.py --config config.yaml
```
Artifacts (weights, plots, logs) are saved under `runs/`.

## Inference
- Directory of images:
```bash
python predict.py --weights runs/yolo-safety/weights/best.pt --source data/dataset/test/images --imgsz 640 --conf 0.25
```
- Single image:
```bash
python predict.py --weights runs/yolo-safety/weights/best.pt --source path/to/image.jpg
```
Outputs are saved under `runs/predict/` by default.

## Streamlit App (optional)
```bash
streamlit run app/app.py
```
Enter the `best.pt` path (e.g., `runs/yolo-safety/weights/best.pt`) and upload an image.

## Report Template
Generate the DOCX template with sections required by the hackathon.
```bash
python docs/report_template.py
```
The file is saved to `docs/Space_Station_Safety_Detection_Report_Template.docx`.

## Expected Outputs
- Training: mAP@0.5, precision/recall curves, confusion matrix, loss curves.
- Inference: Saved images with bounding boxes and labels.
- Report: A DOCX template you can fill in with results.

## Notes
- The synthetic dataset is simplistic but consistent with YOLO format to enable rapid prototyping.
- For best results, increase dataset size and training epochs, and consider using larger YOLO models (e.g., `yolov8s.pt`, `yolov8m.pt`).
