# gatorviz_futbol
A basic computer vision system for tracking players during Florida Gators Soccer Training and Matches

## Python setup on Windows

Use the project's Python 3.13 virtual environment in PyCharm. From the repository root, install packages into that interpreter.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For GPU inference in a fresh environment, install the matching Windows CUDA builds of PyTorch and TorchVision using the [PyTorch installer selector](https://pytorch.org/get-started/locally/) before installing the requirements. The box-tracking notebook uses CUDA when the installed PyTorch build detects it and also needs FFmpeg on PATH.

## Data Setup
1. Put all raw images into data/all_images
2. Put all corresponding label data into data/all_labels
3. Run code blocks in training_tools/data_splitting.ipynb
   1. Splits data into training, validation, and testing subsets
   2. Outputted to "images" and "labels" folders

## Penalty-area tracking

Open [YOLO26 Homography](YOLO26_homography.ipynb) from the project root, set `VIDEO` to the Spiideo clip and `DETECTOR` to `yolo26`, `rtdetr`, or `fasterrcnn`, then run all cells. Each option uses the corresponding UF-trained checkpoint in `models/` and the same penalty-area calibration and counting code. Each detector writes to its own output folder with the annotated video, per-frame counts, and selected calibration frames.

If the TVCalib checkpoint is missing, the notebook downloads it (489 MB) into `models/tvcalib-segmentation.pt` and reuses it on later runs.
