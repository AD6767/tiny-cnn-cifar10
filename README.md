# TinyCNN CIFAR-10 Mini-Course

This repository contains a **tiny CNN** for CIFAR-10 with step-by-step code to **visualize, train, evaluate, and test** the model. Designed for learning and incremental experimentation.

---

## Repository Structure
```
tiny-cnn-cifar10/
├── data
├── evaluate.py
├── models
│   └── tinycnn.py
├── notebooks
│   └── 01_tiny_cnn_visualization.ipynb
├── README.md
├── requirements.txt
├── test
│   └── sample.jpeg
├── test.py
├── tinycnn_cifar10.pth
├── train.py
```
---

## Requirements

Install dependencies
```bash
pip install -r requirements.txt
```

Train TinyCNN
```bash
python train.py
```
* Trains for 5 epochs by default, batch size 64
* Device automatically selected: CUDA > MPS > CPU
* Model saved as tinycnn_cifar10.pth

Evaluate Test Accuracy
```bash
python evaluate.py
```

Test on a Single Image
```bash
python test.py --image test/sample.jpg
```
---

## Notes:
* Images must be RGB and preferably 32×32 (resized automatically)
* TinyCNN is a small model: expect ~50% test accuracy after 5 epochs
* Use 01_tiny_cnn_visualization.ipynb to visualize CNN feature maps
* Training is kept simple to focus on understanding the pipeline

---

## CIFAR-10 Classes
airplane, car, bird, cat, deer, dog, frog, horse, ship, truck

