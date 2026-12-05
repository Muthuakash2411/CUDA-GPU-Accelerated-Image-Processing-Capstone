
# CUDA GPU-Accelerated Image Processing Capstone

A CUDA-based image processing project that accelerates common image processing operations using NVIDIA GPU parallel computing and compares their performance against CPU implementations.

## Project Overview

This project implements five image processing algorithms using CUDA C++ and evaluates the performance difference between CPU and GPU execution.

The project uses five grayscale test images of size 512 × 512 pixels. Each algorithm is executed on both CPU and GPU, and the execution time, speedup, and output correctness are measured.

The GPU implementation uses CUDA kernels to process multiple pixels in parallel.

## Implemented Algorithms

1. Gaussian Blur – Smooths images by reducing noise using a Gaussian filter.
2. Median Filtering – Removes noise while preserving image edges.
3. Sobel Edge Detection – Detects horizontal and vertical edges in an image.
4. Image Sharpening – Enhances image details and edges.
5. Histogram Equalization – Improves image contrast using intensity distribution.

## Technologies Used

| Technology | Purpose |
|---|---|
| C++ | CPU image processing |
| CUDA C++ | GPU parallel processing |
| Python | Execution and benchmarking |
| OpenCV | Image loading and saving |
| NumPy | Image array handling |
| NVIDIA CUDA Toolkit 13.0 | CUDA compilation |
| Google Colab | Development environment |

## Hardware Configuration

- GPU: NVIDIA Tesla T4
- CUDA Toolkit: 13.0
- Image Format: JPG
- Image Type: Grayscale
- Image Resolution: 512 × 512 pixels
- Number of Test Images: 5

## Project Structure

```text
CUDA-GPU-Accelerated-Image-Processing-Capstone/
│
├── include/
│
├── input_images/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   ├── image_3.jpg
│   ├── image_4.jpg
│   └── image_5.jpg
│
├── output_images/
│   ├── gaussian_image_*.jpg
│   ├── median_image_*.jpg
│   ├── sobel_image_*.jpg
│   ├── sharpen_image_*.jpg
│   └── histogram_image_*.jpg
│
├── results/
│   ├── cli_performance.csv
│   ├── performance.csv
│   ├── median_performance.csv
│   ├── sobel_performance.csv
│   ├── sharpen_performance.csv
│   └── histogram_performance.csv
│
├── screenshots/
│
├── src/
│   ├── cpu_processing.cpp
│   ├── gpu_wrapper.cu
│   └── gpu_processing.cu
│
├── main.py
├── Makefile
├── run.sh
├── test_gaussian.py
└── README.md
```

## Implementation Details

### CPU Processing

The CPU implementation processes image pixels using standard C++ loops. Each algorithm performs its respective operation on the grayscale image.

### GPU Processing

The GPU implementation uses CUDA kernels to distribute image processing operations across multiple GPU threads.

Each thread processes an individual pixel or contributes to the required image-processing operation.

### Performance Measurement

The Python application uses `ctypes` to call the compiled CPU and CUDA functions.

Execution time is measured using Python's `time.perf_counter()`.

The median execution time from multiple iterations is used for the CLI benchmark.

Speedup is calculated as:

Speedup = CPU Execution Time / GPU Execution Time

Output correctness is verified by comparing CPU and GPU output arrays.

## Performance Results

The following results were obtained using an NVIDIA Tesla T4 GPU.

| Algorithm | GPU Speedup Range |
|---|---:|
| Gaussian Blur | 12.38x – 19.11x |
| Median Filtering | 64.50x – 84.59x |
| Sobel Edge Detection | 21.35x – 24.64x |
| Image Sharpening | 18.91x – 23.70x |
| Histogram Equalization | 0.72x – 1.04x |

### Performance Observations

- Median Filtering achieved the highest GPU acceleration.
- Gaussian Blur showed significant improvement through parallel execution.
- Sobel Edge Detection benefited from parallel pixel processing.
- Image Sharpening also achieved considerable speedup.
- Histogram Equalization showed limited speedup because of its relatively small workload and CUDA memory-transfer overhead.

## Output Verification

The project was tested using five input images and five image processing algorithms.

Total tests performed: 25

Successful CPU/GPU output comparisons: 25

Output verification: All 25 comparisons returned `True`.

Processed images are saved in the `output_images/` directory.

Benchmark measurements are stored in the `results/` directory as CSV files.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/Muthuakash2411/CUDA-GPU-Accelerated-Image-Processing-Capstone.git
cd CUDA-GPU-Accelerated-Image-Processing-Capstone
```

### 2. Check CUDA Installation

```bash
nvcc --version
nvidia-smi
```

### 3. Build the CUDA Library

```bash
make
```

### 4. Run All Algorithms

```bash
python3 main.py --algorithm all --iterations 5
```

### 5. Run an Individual Algorithm

Gaussian Blur:

```bash
python3 main.py --algorithm gaussian
```

Median Filtering:

```bash
python3 main.py --algorithm median
```

Sobel Edge Detection:

```bash
python3 main.py --algorithm sobel
```

Image Sharpening:

```bash
python3 main.py --algorithm sharpen
```

Histogram Equalization:

```bash
python3 main.py --algorithm histogram
```

## Applications

- Image enhancement
- Noise reduction
- Edge detection
- Computer vision preprocessing
- GPU-accelerated image processing
- Real-time image processing applications

## Conclusion

This project demonstrates how CUDA GPU parallel processing can accelerate image processing operations compared with traditional CPU implementations.

The experiments show significant performance improvements for Gaussian Blur, Median Filtering, Sobel Edge Detection, and Image Sharpening.

Histogram Equalization demonstrated that GPU acceleration does not always guarantee better performance for smaller workloads because memory transfers and kernel overhead can affect execution time.

The project provided practical experience with CUDA programming, GPU kernels, CPU-GPU performance comparison, image processing, and parallel computing.

## Repository

GitHub: https://github.com/Muthuakash2411/CUDA-GPU-Accelerated-Image-Processing-Capstone

---

**Project:** CUDA GPU-Accelerated Image Processing Capstone  
**GPU:** NVIDIA Tesla T4  
**CUDA Version:** 13.0
