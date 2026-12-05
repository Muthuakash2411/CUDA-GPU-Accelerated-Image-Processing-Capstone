
import cv2
import numpy as np
import ctypes
import glob
import os
import time
import csv

lib = ctypes.CDLL("./libimageprocessing.so")

cpu = lib.cpuGaussian
gpu = lib.gpuGaussian

cpu.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int
]

gpu.argtypes = cpu.argtypes

os.makedirs("output_images", exist_ok=True)
os.makedirs("results", exist_ok=True)

files = sorted(glob.glob("input_images/*.jpg"))

with open("results/performance.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image", "CPU_Median_ms",
        "GPU_Median_ms", "Speedup"
    ])

    for file in files:

        image = cv2.imread(file, cv2.IMREAD_GRAYSCALE)

        height, width = image.shape

        input_array = np.ascontiguousarray(image)
        cpu_array = np.zeros_like(image)
        gpu_array = np.zeros_like(image)

        # GPU warm-up: exclude initialization overhead
        gpu(
            input_array.ctypes.data,
            gpu_array.ctypes.data,
            width, height
        )

        cpu_times = []
        gpu_times = []

        # Benchmark CPU and GPU
        for _ in range(10):

            start = time.perf_counter()

            cpu(
                input_array.ctypes.data,
                cpu_array.ctypes.data,
                width, height
            )

            cpu_times.append(
                (time.perf_counter() - start) * 1000
            )

            start = time.perf_counter()

            gpu(
                input_array.ctypes.data,
                gpu_array.ctypes.data,
                width, height
            )

            gpu_times.append(
                (time.perf_counter() - start) * 1000
            )

        cpu_time = np.median(cpu_times)
        gpu_time = np.median(gpu_times)

        speedup = cpu_time / gpu_time

        name = os.path.basename(file)

        cv2.imwrite(
            f"output_images/gaussian_{name}",
            gpu_array
        )

        writer.writerow([
            name,
            round(cpu_time, 3),
            round(gpu_time, 3),
            round(speedup, 2)
        ])

        print(f"\nImage: {name}")
        print(f"CPU Median: {cpu_time:.3f} ms")
        print(f"GPU Median: {gpu_time:.3f} ms")
        print(f"Speedup: {speedup:.2f}x")

        print(
            "CPU and GPU match:",
            np.array_equal(cpu_array, gpu_array)
        )

print("\nAll images processed successfully!")
