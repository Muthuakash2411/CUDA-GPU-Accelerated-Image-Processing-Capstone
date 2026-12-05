
#include <stdio.h>
#include <cuda_runtime.h>

__global__ void gaussianBlur(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    int sum = 0;

    for (int ky = -1; ky <= 1; ky++)
    {
        for (int kx = -1; kx <= 1; kx++)
        {
            int px = min(max(x + kx, 0), width - 1);
            int py = min(max(y + ky, 0), height - 1);

            sum += input[py * width + px] *
                   kernel[ky + 1][kx + 1];
        }
    }

    output[y * width + x] = sum / 16;
}
