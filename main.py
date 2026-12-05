import cv2
import numpy as np
import ctypes
import argparse
import glob
import os
import csv
import time

ALGORITHMS = {
    "gaussian": ("cpuGaussian", "gpuGaussian"),
    "median": ("cpuMedian", "gpuMedian"),
    "sobel": ("cpuSobel", "gpuSobel"),
    "sharpen": ("cpuSharpen", "gpuSharpen"),
    "histogram": ("cpuHistogram", "gpuHistogram")
}

def main():
    parser = argparse.ArgumentParser(
        description="CUDA GPU Accelerated Image Processing"
    )

    parser.add_argument("--input", default="input_images")
    parser.add_argument("--output", default="output_images")
    parser.add_argument(
        "--algorithm",
        default="all",
        choices=["all"] + list(ALGORITHMS.keys())
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--library",
        default="./libimageprocessing.so"
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be at least 1")

    lib = ctypes.CDLL(args.library)

    function_args = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int
    ]

    for cpu_name, gpu_name in ALGORITHMS.values():
        getattr(lib, cpu_name).argtypes = function_args
        getattr(lib, gpu_name).argtypes = function_args

    os.makedirs(args.output, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    algorithms = (
        list(ALGORITHMS.keys())
        if args.algorithm == "all"
        else [args.algorithm]
    )

    files = sorted(glob.glob(os.path.join(args.input, "*.jpg")))

    if not files:
        parser.error("No JPG images found in input folder")

    csv_path = "results/cli_performance.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Image", "Algorithm", "CPU_ms",
            "GPU_ms", "Speedup", "Output_Match"
        ])

        for file in files:
            image = cv2.imread(file, cv2.IMREAD_GRAYSCALE)

            if image is None:
                print("Skipping unreadable image:", file)
                continue

            height, width = image.shape
            src = np.ascontiguousarray(image)
            name = os.path.splitext(os.path.basename(file))[0]

            for algorithm in algorithms:
                cpu_name, gpu_name = ALGORITHMS[algorithm]

                cpu = getattr(lib, cpu_name)
                gpu = getattr(lib, gpu_name)

                cpu_out = np.zeros_like(image)
                gpu_out = np.zeros_like(image)

                gpu(
                    src.ctypes.data,
                    gpu_out.ctypes.data,
                    width, height
                )

                cpu_times = []
                gpu_times = []

                for _ in range(args.iterations):
                    start = time.perf_counter()
                    cpu(
                        src.ctypes.data,
                        cpu_out.ctypes.data,
                        width, height
                    )
                    cpu_times.append(
                        (time.perf_counter() - start) * 1000
                    )

                    start = time.perf_counter()
                    gpu(
                        src.ctypes.data,
                        gpu_out.ctypes.data,
                        width, height
                    )
                    gpu_times.append(
                        (time.perf_counter() - start) * 1000
                    )

                cpu_ms = float(np.median(cpu_times))
                gpu_ms = float(np.median(gpu_times))
                speedup = cpu_ms / gpu_ms if gpu_ms > 0 else 0

                match = np.array_equal(cpu_out, gpu_out)

                output_path = os.path.join(
                    args.output,
                    f"{algorithm}_{name}.jpg"
                )
                cv2.imwrite(output_path, gpu_out)

                writer.writerow([
                    os.path.basename(file),
                    algorithm,
                    round(cpu_ms, 3),
                    round(gpu_ms, 3),
                    round(speedup, 2),
                    match
                ])

                print(
                    f"{name} | {algorithm} | "
                    f"CPU: {cpu_ms:.3f} ms | "
                    f"GPU: {gpu_ms:.3f} ms | "
                    f"Speedup: {speedup:.2f}x | "
                    f"Match: {match}"
                )

    print("\nProcessing completed!")
    print("Benchmark:", csv_path)
    print("Output folder:", args.output)


if __name__ == "__main__":
    main()
