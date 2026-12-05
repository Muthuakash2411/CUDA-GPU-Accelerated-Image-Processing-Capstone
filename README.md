%%writefile README.md
# CUDA GPU-Accelerated Image Processing Capstone

## Project Overview

This project implements five image processing algorithms using CUDA GPU parallel processing and compares their performance with CPU implementations.

## Algorithms

1. Gaussian Blur
2. Median Filtering
3. Sobel Edge Detection
4. Image Sharpening
5. Histogram Equalization

## Project Structure

```text
CUDA-GPU-Accelerated-Image-Processing-Capstone/
├── include/
├── input_images/
├── output_images/
├── results/
├── screenshots/
├── src/
│   ├── cpu_processing.cpp
│   ├── gpu_wrapper.cu
│   └── gpu_processing.cu
├── main.py
├── Makefile
├── run.sh
└── README.md

## Performance Results

The project was tested using five 512x512 grayscale images on an NVIDIA Tesla T4 GPU.

| Algorithm | GPU Speedup Range |
|---|---:|
| Gaussian Blur | 12.80x - 31.57x |
| Median Filtering | 68.90x - 81.53x |
| Sobel Edge Detection | 19.64x - 25.76x |
| Image Sharpening | 19.84x - 25.25x |
| Histogram Equalization | 0.73x - 1.10x |

All 25 CPU and GPU output comparisons passed successfully.

## Conclusion

CUDA GPU processing significantly improved the performance of Gaussian Blur, Median Filtering, Sobel Edge Detection and Image Sharpening. Histogram Equalization showed limited speedup due to its small workload and memory transfer overhead.
