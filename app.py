import os
import spaces
import cv2
import numpy as np
import torch
import gradio as gr
import segmentation_models_pytorch as smp

# classes and thresholds
classes = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
best_thresholds = [0.40, 0.45, 0.40, 0.45]
best_areas = [200, 200, 200, 150]
colors = [
    (255, 70, 70),
    (255, 200, 0),
    (0, 200, 120),
    (60, 145, 255),
]

# imagenet stats
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# load model
model_effnet = smp.Unet(
    encoder_name="efficientnet-b4",
    encoder_weights=None,
    in_channels=3,
    classes=4,
    activation=None
)
model_effnet.load_state_dict(torch.load("best_model_effnetb4.pth", map_location="cpu"))
model_effnet.eval()


def run_inference(img, use_tta, device):
    model_effnet.to(device)

    # grayscale to 3-channel rgb
    if img.ndim == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    if gray.shape != (128, 800):
        gray = cv2.resize(gray, (800, 128), interpolation=cv2.INTER_LINEAR)

    img_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    # normalize and convert to tensor
    inp = (img_rgb.astype(np.float32) / 255.0 - mean) / std
    inp = np.transpose(inp, (2, 0, 1))
    img_tensor = torch.tensor(inp, dtype=torch.float32).unsqueeze(0).to(device)

    # forward pass with optional 2-way tta
    with torch.no_grad():
        out1 = torch.sigmoid(model_effnet(img_tensor))
        if use_tta:
            out2 = torch.sigmoid(model_effnet(torch.flip(img_tensor, dims=[3])))
            out2 = torch.flip(out2, dims=[3])
            probs = ((out1 + out2) / 2.0).squeeze(0).cpu().numpy()
        else:
            probs = out1.squeeze(0).cpu().numpy()

    # apply thresholds and area filter
    overlay = img_rgb.copy()
    results = []
    total_px = 128 * 800

    for c_idx, defect_name in enumerate(classes):
        mask = (probs[c_idx] > best_thresholds[c_idx]).astype(np.uint8)
        area = int(mask.sum())

        if area > best_areas[c_idx]:
            color_mask = np.zeros_like(overlay)
            color_mask[mask == 1] = colors[c_idx]
            overlay = np.where(
                mask[:, :, None] == 1,
                (0.55 * overlay + 0.45 * color_mask).astype(np.uint8),
                overlay
            )
            pct = (area / total_px) * 100
            results.append(f"{defect_name}: {area} px ({pct:.2f}% area)")

    return overlay, results


def process_batch(files, use_tta, device):
    gallery_out = []
    all_logs = []

    for f in files:
        path = f.name if hasattr(f, "name") else f
        fname = os.path.basename(path)
        bgr = cv2.imread(path)
        if bgr is None:
            all_logs.append(f"{fname}: could not read image")
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        overlay, results = run_inference(rgb, use_tta, device)
        short_text = ", ".join(results) if results else "No defects detected (clean surface)"
        gallery_out.append((overlay, f"{fname} | {short_text}"))
        all_logs.append(f"{fname}: {short_text}")

    return gallery_out, "\n".join(all_logs)


@spaces.GPU(duration=30)
def predict_single_gpu(img, use_tta):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overlay, results = run_inference(img, use_tta, device)
    summary = "Defects detected:\n" + "\n".join(results) if results else "No defects detected (clean surface)."
    return overlay, summary


@spaces.GPU(duration=30)
def predict_batch_gpu(files, use_tta):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return process_batch(files, use_tta, device)


# single image handler
def predict_single(img, use_tta, use_gpu):
    if img is None:
        return None, "Please upload a strip image first."

    if use_gpu:
        return predict_single_gpu(img, use_tta)

    overlay, results = run_inference(img, use_tta, torch.device("cpu"))
    summary = "Defects detected:\n" + "\n".join(results) if results else "No defects detected (clean surface)."
    return overlay, summary


# batch handler
def predict_batch(files, use_tta, use_gpu):
    if not files:
        return [], "Please upload at least one image."

    if use_gpu:
        return predict_batch_gpu(files, use_tta)

    return process_batch(files, use_tta, torch.device("cpu"))


# check sample images
sample_imgs = sorted([
    f for f in os.listdir(".")
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

# gradio ui
with gr.Blocks() as demo:
    gr.Markdown(
        "# SurfaceGuard AI - Defect Segmentation\n"
        "EfficientNet-B4 U-Net for multi-label industrial surface defect segmentation.\n\n"
        "**Mask colors:** Red = `defect_a` | Yellow = `defect_b` | Green = `defect_c` | Blue = `defect_d`"
    )

    with gr.Tab("Single Image"):
        single_in = gr.Image(type="numpy", label="Input Strip Image (128x800)", height=190)
        with gr.Row():
            tta_single = gr.Checkbox(value=True, label="Use 2-way horizontal flip TTA")
            gpu_single = gr.Checkbox(value=False, label="Use GPU (if available)")
            btn_single = gr.Button("Detect Defects", variant="primary")
            btn_clear = gr.ClearButton([single_in])

        single_out = gr.Image(label="Predicted Mask Overlay", height=190)
        single_text = gr.Textbox(label="Detection Summary", lines=4)

        btn_single.click(
            fn=predict_single,
            inputs=[single_in, tta_single, gpu_single],
            outputs=[single_out, single_text]
        )

        if sample_imgs:
            gr.Examples(
                examples=[[p] for p in sample_imgs],
                inputs=[single_in],
                label="Sample Strip Images (click to load)"
            )

    with gr.Tab("Multiple Images"):
        batch_in = gr.File(
            file_count="multiple",
            file_types=["image"],
            label="Upload Multiple Strip Images"
        )
        with gr.Row():
            tta_batch = gr.Checkbox(value=True, label="Use 2-way horizontal flip TTA")
            gpu_batch = gr.Checkbox(value=False, label="Use GPU (if available)")
            btn_batch = gr.Button("Run Batch Detection", variant="primary")

        batch_gallery = gr.Gallery(
            label="Predicted Overlays",
            columns=1,
            object_fit="contain",
            height="auto"
        )
        batch_text = gr.Textbox(label="Batch Summary", lines=6)

        btn_batch.click(
            fn=predict_batch,
            inputs=[batch_in, tta_batch, gpu_batch],
            outputs=[batch_gallery, batch_text]
        )

if __name__ == "__main__":
    demo.launch()