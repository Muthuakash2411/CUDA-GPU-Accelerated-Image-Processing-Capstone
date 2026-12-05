#!/bin/bash

set -e

echo "CUDA GPU Accelerated Image Processing"
echo "Building CUDA library..."

make

echo "Running image processing..."

python3 main.py "$@"

echo "Project execution completed!"
