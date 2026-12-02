from pathlib import Path
import hashlib
from urllib.request import urlretrieve
import tensorflow as tf
import numpy as np
import cv2
import gradio as gr

model_path = Path(__file__).with_name("best_model.keras")
if not model_path.exists():
    temporary = model_path.with_suffix(".download")
    try:
        urlretrieve("https://github.com/MehralRao/NeuroVision-AI/releases/download/v1.0.0/best_model.keras", temporary)
        with temporary.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != "5104de6e2da06da3f30142aa4322cac9103063ce7a5917c3853bca3fd276f1c9":
            raise RuntimeError("Downloaded model checksum mismatch.")
        temporary.replace(model_path)
    finally:
        temporary.unlink(missing_ok=True)
model = tf.keras.models.load_model(model_path, compile=False)
backbone = model.get_layer("efficientnetb3")
cam_backbone = tf.keras.Model(backbone.input, backbone.get_layer("top_activation").output)
feature_input = tf.keras.Input(shape=backbone.output_shape[1:])
x = feature_input
for layer in model.layers[model.layers.index(model.get_layer("deep_features")):]:
    x = layer(x)
classifier_head = tf.keras.Model(feature_input, x)

def classical_cv(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blurred)
    edges = cv2.Canny(enhanced, 50, 150)
    _, threshold = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return gray, blurred, enhanced, edges, threshold, mask

def generate_gradcam(image, class_index):
    batch = tf.convert_to_tensor(image[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(batch)
        features = cam_backbone(batch, training=False)
        tape.watch(features)
        score = classifier_head(features, training=False)[:, class_index]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(features[0] * weights, axis=-1), 0)
    return (heatmap / (tf.reduce_max(heatmap) + 1e-8)).numpy()

def analyze_mri(image):
    if image is None:
        raise gr.Error("Upload a de-identified research MRI image.")
    rgb = cv2.resize(np.asarray(image.convert("RGB")), (224, 224))
    prob = model(rgb[None], training=False).numpy()[0]
    heatmap = generate_gradcam(rgb, int(np.argmax(prob)))
    heatmap = cv2.resize(heatmap, (224, 224))
    colored = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0, 1)), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.6, colored, 0.4, 0)
    return {"No Tumor": float(prob[0]), "Tumor": float(prob[1])}, overlay, *classical_cv(rgb)

with gr.Blocks(title="NeuroVision AI") as demo:
    gr.Markdown("# NeuroVision AI\nExplainable brain MRI classification\n\n**Educational prototype only — not for medical diagnosis. Do not upload confidential patient information.**")
    with gr.Row():
        source = gr.Image(type="pil", label="Research MRI")
        with gr.Column():
            scores = gr.Label(label="Uncalibrated model scores", num_top_classes=2)
            cam = gr.Image(label="Grad-CAM (not tumor localization)")
    run = gr.Button("Analyze MRI", variant="primary")
    gr.Markdown("## Classical computer vision — illustrative intensity processing, not tumor segmentation")
    with gr.Row():
        gray = gr.Image(label="Grayscale")
        blur = gr.Image(label="Gaussian filtering")
        contrast = gr.Image(label="CLAHE")
    with gr.Row():
        edges = gr.Image(label="Canny")
        threshold = gr.Image(label="Otsu")
        morphology = gr.Image(label="Morphology")
    outputs = [scores, cam, gray, blur, contrast, edges, threshold, morphology]
    run.click(analyze_mri, source, outputs)
    gr.ClearButton([source] + outputs)
    gr.Markdown("Held-out image-level test accuracy: 85.71% (30/35); ROC-AUC: 0.9056. Patient-level independence and clinical validity are not established.")

if __name__ == "__main__":
    demo.launch()
