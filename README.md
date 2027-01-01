# CNN-PCA-SVM
# Tomato Leaf Disease Detection: Hybrid CNN–PCA–SVM Pipeline

This repository contains a Jupyter Notebook implementation for a dissertation project on automated tomato plant disease classification using a hybrid deep learning and classical machine learning architecture. Designed for large-scale agricultural datasets (approximately 35,000 leaf images organized into class-specific subdirectories such as *Bacterial_spot*, *Early_blight*, *Late_blight*, *Leaf_Mold*, *Septoria_leaf_spot*, *Spider_mites Two-spotted_spider_mite*, *Target_Spot*, and *Tomato_Yellow_Leaf_Curl_Virus*), the pipeline balances representational power with computational efficiency.

## Methodology & Architecture
1. **Fine-Tuned CNN Feature Extraction (VGG16):** The notebook initializes an ImageNet-pretrained VGG16 backbone, applies on-the-fly data augmentation (rescaling, rotation, shifting, and horizontal flipping), and fine-tunes the upper convolutional layers over 10 epochs to capture domain-specific lesion textures and color variations. High-level embeddings are extracted from the penultimate dense representation rather than relying solely on raw softmax outputs.
2. **Dimensionality Reduction (PCA):** Extracted feature vectors are standardized with `StandardScaler` and projected using Principal Component Analysis (retaining 95% of variance). For large image collections, PCA mitigates the curse of dimensionality, lowers memory pressure, and reduces noise before margin-based classification.
3. **Support Vector Machine Classification:** A Support Vector Classifier (`SVC` with an RBF kernel, `C=10`, `gamma="scale"`, and `class_weight="balanced"`) is trained on a stratified train/test split to handle class imbalance across disease categories.
4. **Evaluation & Visualization:** Model performance is reported via overall accuracy, precision, recall, and F1-scores (`classification_report`), alongside a confusion matrix generated through scikit-learn's `ConfusionMatrixDisplay`—removing external `seaborn` dependencies to improve environment portability.

## Reproducibility & Dissertation Notes
Before executing the notebook, update `DATASET_PATH` to match your local directory structure. Because VGG16 embeddings and RBF-SVM training scale with sample count, GPU acceleration is strongly recommended. For rigorous academic reporting, verify that feature extraction for SVM evaluation strictly respects train/test boundaries to avoid data leakage, and document hardware specifications, random seeds, and per-class metrics alongside headline accuracy.
