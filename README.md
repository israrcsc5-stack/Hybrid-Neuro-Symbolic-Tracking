# Hybrid Neuro-Symbolic Tracking for Smart City Aerial-View Occlusion Resilient Vehicle Tracking

> **Aerial MOT** – A robust multi‑object tracking system designed for UAV‑based vehicle tracking in smart city environments, with hybrid neuro‑symbolic reasoning to handle occlusions.

## 📥 Dataset

This project uses the **Aerial Vehicle Tracking (AVT)** dataset.  
Download it from Mendeley Data:  
🔗 [https://data.mendeley.com/datasets/6snrjwcpkh/4](https://data.mendeley.com/datasets/6snrjwcpkh/4)

After downloading, extract the dataset. The expected structure is:

 dataset/
├── train/
│ ├── images/ 
│ └── labels/ 
├── test/
│ ├── images/ 
│ └── labels/
└── annotations/ 

## 🎯 Creating Ground Truth (GT) for Your Own Video

To evaluate tracking on a new video, you need a `gt.txt` file in **MOT format**. 

🚀 Running Guide for Aerial MOT
This guide provides detailed instructions for running each component of the system, from initial setup through full ablation studies.

Prerequisites
Before running any commands, ensure your environment is properly configured:
# Verify Python version (3.9+ required)
python --version

# Verify CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Verify all dependencies
python -c "import ultralytics, cv2, numpy, motmetrics; print('All dependencies OK')"

# Step 1: Prepare Your Dataset
Convert to YOLOv8-OBB Format
If your data is in a different format, use the conversion utilities:
from data.data_utils import convert_mot_to_yolo_obb

# Convert MOT format annotations to YOLO-OBB
convert_mot_to_yolo_obb(
    mot_file="path/to/gt.txt",
    output_dir="path/to/labels",
    img_width=1920,
    img_height=1080,
)

#Create Dataset YAML
Create a data.yaml file in your dataset directory:
path: /path/to/dataset
train: train/images
val: test/images
nc: 1  # number of classes (e.g., 1 for vehicle)
names: ['vehicle']


#Step 2: Train the Detector
Basic Training
python cli.py train \
    --data path/to/data.yaml \
    --model yolov8s-obb \
    --preset accuracy \
    --epochs 100 \
    --batch-size 16 \
    --imgsz 1280 \
    --device 0 \
    --project runs/detect \
    --name my_experiment

Training with Custom Options
python scripts/train_detector.py \
    --data path/to/data.yaml \
    --model yolov8m-obb \
    --preset accuracy \
    --epochs 150 \
    --batch-size 8 \
    --imgsz 1280 \
    --attention cbam \
    --p2-head \
    --multi-scale \
    --device 0 \
    --deterministic

❗ If you encounter any difficulty, please send an email to israrcsc5@gmail.com

📊 Understanding Metrics
Metric	Description
MOTA (Multi-Object Tracking Accuracy)	Primary MOT metric combining false positives, false negatives, and identity switches. Higher is better (100% = perfect).
IDF1 (ID F1 Score)	Measures how well track identities are preserved. More important than MOTA for applications requiring consistent ID assignment.
ID Switches	Number of times a ground truth object changes its assigned track ID. Lower is better.
Fragmentations	Number of times a ground truth trajectory is interrupted. Lower is better.
📁 Output Files

#Training Output
runs/detect/experiment/
├── weights/
│   ├── best.pt         # Best model
│   └── last.pt         # Latest checkpoint
├── results.csv         # Training metrics
├── config.yaml         # Saved configuration
└── args.yaml           # Training arguments





