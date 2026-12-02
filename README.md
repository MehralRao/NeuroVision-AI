# NeuroVision AI

Explainable brain MRI image classification using EfficientNetB3, hybrid machine learning and classical computer vision. An educational research prototype, not a clinical diagnostic system.

## Results

The original public dataset contains 253 images (98 no-tumor, 155 tumor). After removing 25 exact duplicates of resized images, 228 remained: 159 training, 34 validation and 35 test images. Stratified image-level splitting used seed 42; patient-level independence is not established.

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNetB3 | 85.71% | 90.48% | 86.36% | 84.62% | 88.37% | 0.9056 |
| EfficientNetB3 + SVM | 74.29% | 76.00% | 86.36% | 53.85% | 80.85% | 0.8566 |
| EfficientNetB3 + Decision Tree | 77.14% | 81.82% | 81.82% | 69.23% | 81.82% | 0.7657 |

The CNN correctly classified 30 of 35 held-out images (11 true negatives, 19 true positives, 2 false positives, 3 false negatives). One false positive had a 98.83% model score. Scores are not calibrated clinical probabilities.

## Pipeline

- Resize RGB images to 224 × 224; retain pixel values in [0,255] for EfficientNet preprocessing.
- Mild training-only rotation, zoom and translation; balanced class weights.
- Frozen ImageNet-pretrained EfficientNetB3 backbone, global average pooling (1,536 features), custom dense/BatchNorm/dropout classification head.
- Adam training for 15 epochs; select checkpoint by validation loss (0.19806 at epoch 15).
- Compare CNN with RBF SVM and depth-limited Decision Tree trained on the same training features.
- Grad-CAM at the backbone's top_activation layer.
- Separate classical CV visualization branch: grayscale, Gaussian filtering, CLAHE, Canny, Otsu thresholding, morphological opening and closing. These operations are not inputs to the trained classifier or validated tumor masks.

## Dataset

[Brain MRI Images for Brain Tumor Detection (Kaggle)](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection). Images are not redistributed here.

## Run locally

Python 3.11–3.13 with compatible TensorFlow installation. Clone the repository, install dependencies, and run:

```bash
git clone https://github.com/MehralRao/NeuroVision-AI.git
cd NeuroVision-AI
pip install -r requirements.txt
python app.py
```

On first launch, the app downloads the trained model and verifies its SHA-256 digest. Internet access is required for this initial download. Alternatively, [download the model manually](https://github.com/MehralRao/NeuroVision-AI/releases/download/v1.0.0/best_model.keras) and place it beside `app.py`.

[Model release v1.0.0](https://github.com/MehralRao/NeuroVision-AI/releases/tag/v1.0.0)

The [notebook](NeuroVision_AI.ipynb) documents training and the three-model comparison. The saved [SVM](svm_model.joblib) and [Decision Tree](decision_tree.joblib) classifiers are available for feature-based inference. The Gradio demo uses the CNN, Grad-CAM and classical CV visualizations.

## Ethics and limitations

Small single-source dataset, possible related scans across splits, limited external validation and uncalibrated prediction scores. Grad-CAM shows features influencing a prediction, not verified lesion localization. False negatives and false positives can cause harm if treated as diagnoses. Do not upload private patient information or use outputs for medical decisions. This project extends earlier academic brain MRI classification work with revised evaluation, feature extraction, explainability and an interactive demo.
