# Face Mask Classification: Classical CV vs. Deep Learning

Course Project — Digital Image Processing, IPB University (2025)

## Overview
This project benchmarks two image classification pipelines on the 3-class Face Mask Dataset (`with_mask`, `without_mask`, `incorrect_mask` — 14,536 images):

1. **Preprocessing:** LAB colorspace CLAHE contrast enhancement, OpenCV Haar Cascade face detection & cropping, and resizing to `224x224`.
2. **Classical Computer Vision:** Handcrafted feature extraction (HOG + LBP) paired with an SVM classifier.
3. **Deep Learning:** Transfer learning with MobileNetV2.
4. **Evaluation:** Compared across accuracy, precision, recall, and inference time to assess performance trade-offs for lightweight deployment.

## Dataset
- [Face Mask Dataset (Kaggle)](https://www.kaggle.com/datasets/shiekhburhan/face-mask-dataset) via `kagglehub` (`FMD_DATASET`, 80/20 stratified train/test split).

## Tech Stack
- Python, OpenCV, Scikit-learn, TensorFlow/Keras, NumPy, Matplotlib
