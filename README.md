# SurfaceGuard AI - Defect Segmentation

A web app for multi-label industrial surface defect segmentation built with PyTorch, `segmentation-models-pytorch`, and Gradio.

- **Live Demo:** https://huggingface.co/spaces/akhandiitm/surfaceguard-ai

## Overview
- **Architecture:** Pretrained EfficientNet-B4 U-Net (3-channel ImageNet normalized input, 4-channel multi-label output)
- **Inference:** Optional 2-way horizontal-flip Test-Time Augmentation (TTA) with per-class probability thresholds (`0.40 - 0.45`) and minimum pixel area filtering (`150 - 200 px`)
- **Features:**
  - Single-image segmentation with clickable sample strips
  - Batch inference for multiple strip images at once
  - CPU default inference with optional GPU toggle on Hugging Face Spaces

## Defect Classes
- `defect_a` - Red
- `defect_b` - Yellow
- `defect_c` - Green
- `defect_d` - Blue

## Run Locally
Place the trained weights file (`best_model_effnetb4.pth`) in the root folder, then run:

```bash
pip install -r requirements.txt gradio spaces
python app.py
