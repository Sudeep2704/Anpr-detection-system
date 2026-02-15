# Automatic Number Plate Recognition (ANPR) System

## Overview

This project implements an Automatic Number Plate Recognition (ANPR) system using a hybrid approach that combines deep learning and classical computer vision techniques. The system detects vehicles, localizes number plates, and extracts the plate number using Optical Character Recognition (OCR).

The objective of this project is to design a practical and efficient license plate recognition pipeline suitable for traffic monitoring and smart surveillance applications.

---

## System Architecture

Input Image  
→ Vehicle Detection (YOLOv8)  
→ Vehicle Cropping  
→ Contour-Based Plate Localization  
→ Image Preprocessing  
→ Optical Character Recognition (EasyOCR)  
→ Plate Number Extraction  
→ Annotated Output Image  

---

## Methodology

### 1. Vehicle Detection

The system uses a pretrained YOLOv8 model (`yolov8s.pt`) to detect vehicles in the image. Only detections classified as cars (COCO class 2) with sufficient confidence are considered.

### 2. Plate Localization

After detecting the vehicle, the vehicle region is cropped. Contour detection is applied to identify rectangular regions within the vehicle area.

The following filtering conditions are used:

- Aspect ratio between 2 and 6  
- Area threshold between 3000 and 50000 pixels  
- Four-sided contour approximation  

These conditions help isolate the probable number plate region.

### 3. Image Preprocessing

To improve OCR accuracy, the detected plate region undergoes:

- Resizing (scaling up)  
- Grayscale conversion  
- Bilateral filtering (noise reduction)  
- Adaptive thresholding  
- Binary inversion  

These steps enhance character contrast and improve recognition performance.

### 4. Optical Character Recognition

EasyOCR is used to extract alphanumeric text from the processed plate image.

Post-processing is applied to:
- Remove special characters  
- Retain only alphanumeric values  
- Improve output formatting  

---

## Technologies Used

- Python
- OpenCV
- Ultralytics YOLOv8
- EasyOCR
- NumPy

---

## Installation

Install the required dependencies:

```bash
pip install opencv-python ultralytics easyocr numpy
