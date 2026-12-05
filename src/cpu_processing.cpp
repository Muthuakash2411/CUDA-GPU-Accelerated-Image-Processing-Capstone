
#include <algorithm>
#include <cmath>

extern "C" void cpuGaussian(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            int sum = 0;

            for (int ky = -1; ky <= 1; ky++)
            {
                for (int kx = -1; kx <= 1; kx++)
                {
                    int px = std::max(0, std::min(x + kx, width - 1));
                    int py = std::max(0, std::min(y + ky, height - 1));

                    sum += input[py * width + px] *
                           kernel[ky + 1][kx + 1];
                }
            }

            output[y * width + x] = sum / 16;
        }
    }
}

extern "C" void cpuMedian(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            unsigned char values[9];
            int index = 0;

            for (int ky = -1; ky <= 1; ky++)
            {
                for (int kx = -1; kx <= 1; kx++)
                {
                    int px = std::max(0, std::min(x + kx, width - 1));
                    int py = std::max(0, std::min(y + ky, height - 1));

                    values[index++] = input[py * width + px];
                }
            }

            std::sort(values, values + 9);
            output[y * width + x] = values[4];
        }
    }
}

extern "C" void cpuSobel(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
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

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            int sumX = 0;
            int sumY = 0;

            for (int ky = -1; ky <= 1; ky++)
            {
                for (int kx = -1; kx <= 1; kx++)
                {
                    int px = std::max(0, std::min(x + kx, width - 1));
                    int py = std::max(0, std::min(y + ky, height - 1));

                    int pixel = input[py * width + px];

                    sumX += pixel * gx[ky + 1][kx + 1];
                    sumY += pixel * gy[ky + 1][kx + 1];
                }
            }

            int magnitude = (int)sqrt(
                (double)(sumX * sumX + sumY * sumY)
            );

            output[y * width + x] =
                (unsigned char)std::min(255, magnitude);
        }
    }
}

#include <algorithm>
extern "C" void cpuSharpen(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int kernel[3][3] = {
        {0, -1, 0},
        {-1, 5, -1},
        {0, -1, 0}
    };

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            int sum = 0;

            for (int ky = -1; ky <= 1; ky++)
            {
                for (int kx = -1; kx <= 1; kx++)
                {
                    int px = std::max(0, std::min(x + kx, width - 1));
                    int py = std::max(0, std::min(y + ky, height - 1));

                    sum += input[py * width + px] *
                           kernel[ky + 1][kx + 1];
                }
            }

            sum = std::max(0, std::min(sum, 255));
            output[y * width + x] = (unsigned char)sum;
        }
    }
}

extern "C" void cpuHistogram(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int total = width * height;

    unsigned int histogram[256] = {0};
    unsigned char lut[256];

    for (int i = 0; i < total; i++)
        histogram[input[i]]++;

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

    for (int i = 0; i < total; i++)
        output[i] = lut[input[i]];
}
