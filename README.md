# PPE Detection with YOLOv8 and YOLO-World

This project demonstrates how to fine-tune YOLOv8 for PPE (Personal Protective Equipment) detection and evaluate open-vocabulary (YOLO-World) zero-shot inference using text prompts.

## Workflow

1. **Global configuration:**
	- Sets up all paths, hyperparameters, and helper functions.
2. **Dataset validation:**
	- Checks for required folders and reports image counts.
3. **YOLOv8 training:**
	- Fine-tunes YOLOv8 on your PPE dataset. Training outputs are saved under `runs/ppe/`.
4. **Model evaluation:**
	- Evaluates the best checkpoint on validation and test splits, reporting mAP metrics.
5. **Video inference:**
	- Runs inference on a video using the best trained weights. Annotated video is saved under `runs/ppe_video_infer/`.
6. **YOLO-World zero-shot inference:**
	- Runs open-vocabulary inference using text prompts for PPE classes. Results are saved under `runs/ppe_world_video/`.

## Dataset

The dataset is organized in the standard YOLO format and is kept on Roboflow, not committed to GitHub.

If you want to use this project, download or sync the dataset from Roboflow and place it in `ppe_dataset/` with the expected folder structure.

Dataset source:

- Roboflow project: `https://app.roboflow.com/michels-workspace-0e9tu/michels-workspace-0e9tu/dataset`
- Export format: YOLOv8

The local dataset folder should contain:

- `ppe_dataset/train/images` and `ppe_dataset/train/labels`
- `ppe_dataset/valid/images` and `ppe_dataset/valid/labels`
- `ppe_dataset/test/images` and `ppe_dataset/test/labels` when a test split is present

Class names from `ppe_dataset/data.yaml`:

1. `helmet`
2. `no-helmet`
3. `no-vest`
4. `vest`

## Usage

1. Place your dataset under `ppe_dataset/` following YOLO format.
2. Open and run `main.ipynb` step by step:
	- Run the configuration cell first.
	- Validate dataset folders.
	- Train the model (adjust epochs as needed).
	- Evaluate the model.
	- Run video inference (set `VIDEO_PATH`).
	- Try YOLO-World zero-shot inference.

## Requirements

- Python 3.8+
- [ultralytics](https://github.com/ultralytics/ultralytics)
- pyyaml
- torch

Install dependencies with:

```bash
pip install ultralytics pyyaml torch
```

## Notes

- For best results, ensure your dataset is correctly formatted and all paths are set.
- YOLO-World inference requires the `yolov8s-world.pt` weights and internet access for CLIP model download.
