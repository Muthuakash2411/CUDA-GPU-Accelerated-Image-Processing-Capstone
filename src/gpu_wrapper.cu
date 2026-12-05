__global__ void gaussianBlur(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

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
            int px = max(0, min(x + kx, width - 1));
            int py = max(0, min(y + ky, height - 1));

            sum += input[py * width + px] *
                   kernel[ky + 1][kx + 1];
        }
    }

    output[y * width + x] = sum / 16;
}

__global__ void medianFilter(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    unsigned char values[9];
    int index = 0;

    for (int ky = -1; ky <= 1; ky++)
    {
        for (int kx = -1; kx <= 1; kx++)
        {
            int px = max(0, min(x + kx, width - 1));
            int py = max(0, min(y + ky, height - 1));

            values[index++] = input[py * width + px];
        }
    }

    for (int i = 0; i < 9; i++)
    {
        for (int j = i + 1; j < 9; j++)
        {
            if (values[i] > values[j])
            {
                unsigned char temp = values[i];
                values[i] = values[j];
                values[j] = temp;
            }
        }
    }

    output[y * width + x] = values[4];
}

__global__ void sobelFilter(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int gx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    int gy[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    int sumX = 0;
    int sumY = 0;

    for (int ky = -1; ky <= 1; ky++)
    {
        for (int kx = -1; kx <= 1; kx++)
        {
            int px = max(0, min(x + kx, width - 1));
            int py = max(0, min(y + ky, height - 1));

            int pixel = input[py * width + px];

            sumX += pixel * gx[ky + 1][kx + 1];
            sumY += pixel * gy[ky + 1][kx + 1];
        }
    }

    float magnitude = sqrtf(
        (float)(sumX * sumX + sumY * sumY)
    );

    output[y * width + x] =
        (unsigned char)fminf(255.0f, magnitude);
}

// NEW: Image Sharpening Kernel
__global__ void sharpenFilter(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int kernel[3][3] = {
        { 0, -1,  0},
        {-1,  5, -1},
        { 0, -1,  0}
    };

    int sum = 0;

    for (int ky = -1; ky <= 1; ky++)
    {
        for (int kx = -1; kx <= 1; kx++)
        {
            int px = max(0, min(x + kx, width - 1));
            int py = max(0, min(y + ky, height - 1));

            sum += input[py * width + px] *
                   kernel[ky + 1][kx + 1];
        }
    }

    sum = max(0, min(sum, 255));

    output[y * width + x] = (unsigned char)sum;
}

void runGPU(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height,
    int operation)
{
    unsigned char *d_input;
    unsigned char *d_output;

    size_t bytes = width * height * sizeof(unsigned char);

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);

    if (operation == 0)
        gaussianBlur<<<blocks, threads>>>(
            d_input, d_output, width, height);

    else if (operation == 1)
        medianFilter<<<blocks, threads>>>(
            d_input, d_output, width, height);

    else if (operation == 2)
        sobelFilter<<<blocks, threads>>>(
            d_input, d_output, width, height);

    else if (operation == 3)
        sharpenFilter<<<blocks, threads>>>(
            d_input, d_output, width, height);

    cudaDeviceSynchronize();

    cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}

extern "C" void gpuGaussian(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    runGPU(input, output, width, height, 0);
}

extern "C" void gpuMedian(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    runGPU(input, output, width, height, 1);
}

extern "C" void gpuSobel(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    runGPU(input, output, width, height, 2);
}

// NEW: Sharpening wrapper
extern "C" void gpuSharpen(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    runGPU(input, output, width, height, 3);
}

__global__ void buildHistogram(
    unsigned char *input,
    unsigned int *histogram,
    int total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < total)
        atomicAdd(&histogram[input[i]], 1);
}

__global__ void applyEqualization(
    unsigned char *input,
    unsigned char *output,
    unsigned char *lut,
    int total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < total)
        output[i] = lut[input[i]];
}

extern "C" void gpuHistogram(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int total = width * height;
    size_t bytes = total * sizeof(unsigned char);

    unsigned char *d_input, *d_output, *d_lut;
    unsigned int *d_histogram;

    unsigned int histogram[256] = {0};
    unsigned char lut[256];

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);
    cudaMalloc(&d_lut, 256 * sizeof(unsigned char));
    cudaMalloc(&d_histogram, 256 * sizeof(unsigned int));

    cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_histogram, 0, 256 * sizeof(unsigned int));

    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    buildHistogram<<<blocks, threads>>>(
        d_input, d_histogram, total);

    cudaMemcpy(histogram, d_histogram,
               256 * sizeof(unsigned int),
               cudaMemcpyDeviceToHost);

    unsigned int cdf = 0;
    unsigned int cdfMin = 0;

    for (int i = 0; i < 256; i++)
    {
        cdf += histogram[i];

        if (cdfMin == 0 && histogram[i] != 0)
            cdfMin = cdf;

        if (cdfMin == total)
            lut[i] = (unsigned char)i;
        else if (cdf <= cdfMin)
            lut[i] = 0;
        else
            lut[i] = (unsigned char)(
                ((cdf - cdfMin) * 255 + (total - cdfMin) / 2)
                / (total - cdfMin));
    }

    cudaMemcpy(d_lut, lut, 256, cudaMemcpyHostToDevice);

    applyEqualization<<<blocks, threads>>>(
        d_input, d_output, d_lut, total);

    cudaDeviceSynchronize();

    cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_lut);
    cudaFree(d_histogram);
}
