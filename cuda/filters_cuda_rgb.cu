#include "filters_cuda.h"
#include <iostream>
#include <cstdlib>

#ifdef __CUDACC__
#include <cuda_runtime.h>

// ===========================================================
// BOX BLUR RGB
// ===========================================================

__global__ void box_blur_naive_kernel_rgb(const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output, int width, int height, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int radius = kernel_size /2;
    int area = kernel_size * kernel_size;
    int sum_r = 0, sum_g = 0, sum_b = 0;

    for(int ky = -radius; ky <= radius; ky++) {
        for(int kx = -radius; kx <= radius; kx++) {
            int py = min(max(y+ky, 0), height - 1);
            int px = min(max(x+kx, 0), width - 1);
            int idx = (py*width+px)*3;
            sum_r += input[idx];
            sum_g += input[idx+1];
            sum_b += input[idx+2];
        }
    }

    int out_idx = (y * width + x) * 3;
    output[out_idx] = static_cast<uint8_t>(sum_r / area);
    output[out_idx+1] = static_cast<uint8_t>(sum_g / area);
    output[out_idx+2] = static_cast<uint8_t>(sum_b / area);
}

void box_blur_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size, int block_size){
    std::cout << "***** Starting box_blur_cuda_naive_rgb function *******"
        << std::endl;

    output.width = input.width;
    output.height = input.height;
    output.max_val = input.max_val;
    output.data.resize(input.data.size());

    size_t input_size = input.data.size() * sizeof(uint8_t);

    uint8_t* input_data = nullptr, *output_data = nullptr;
    CHECK_CUDA(cudaMalloc(&input_data, input_size));
    CHECK_CUDA(cudaMalloc(&output_data, input_size));
    CHECK_CUDA(cudaMemcpy(input_data, input.data.data(), input_size, cudaMemcpyHostToDevice));

    dim3 blockSize(block_size,block_size);
    dim3 gridSize(
        (input.width + blockSize.x - 1) / blockSize.x,
        (input.height + blockSize.y - 1) / blockSize.y
     );

    box_blur_naive_kernel_rgb<<<gridSize, blockSize>>>(input_data, output_data, input.width, input.height, kernel_size);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output.data.data(), output_data,
     input_size, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(input_data));
    CHECK_CUDA(cudaFree(output_data));

    std::cout << "***** Finished box_blur_cuda_naive_rgb function: "
    << input.width << "x" << input.height << " *****" << std::endl;
}

__global__ void box_blur_tiled_kernel_rgb(const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output, int width, int height) {
    __shared__ uint8_t tile[TILE_SIZE + 2*HALO][TILE_SIZE + 2*HALO][3]; // aggiungo 1 pixel di bordo per ogni lato

    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x*TILE_SIZE +tx, y = blockIdx.y*TILE_SIZE +ty;

    for (int dy =- HALO; dy <= HALO; ++dy) {
        for (int dx = -HALO; dx <= HALO; ++dx) {
            int py = min(max(y+dy,0), height - 1);
            int px = min(max(x+dx,0), width - 1);
            int idx = (py*width+px)*3;
            tile[ty+dy+HALO][tx+dx+HALO][0] = input[idx];
            tile[ty+dy+HALO][tx+dx+HALO][1] = input[idx+1];
            tile[ty+dy+HALO][tx+dx+HALO][2] = input[idx+2];
        }
    }
    __syncthreads();
    if (x >= width || y >= height) return;

    int sum_r = 0, sum_g = 0, sum_b = 0;
    for(int ky = -HALO; ky <= HALO; ky++) {
        for(int kx = -HALO; kx <= HALO; kx++) {
            sum_r += tile[ty+ky+HALO][tx+kx+HALO][0];
            sum_g += tile[ty+ky+HALO][tx+kx+HALO][1];
            sum_b += tile[ty+ky+HALO][tx+kx+HALO][2];
        }
    }

    int out_idx = (y*width+x)*3;
    output[out_idx] = static_cast<uint8_t>(sum_r / 9);
    output[out_idx+1] = static_cast<uint8_t>(sum_g / 9);
    output[out_idx+2] = static_cast<uint8_t>(sum_b / 9);
}

void box_blur_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size){
    std::cout << "***** Starting box_blur_cuda_tiled_rgb function *******" << std::endl;

    output.width = input.width;
    output.height = input.height;
    output.max_val = input.max_val;
    output.data.resize(input.data.size());

    size_t input_size = input.data.size() * sizeof(uint8_t);
    uint8_t* input_data = nullptr, *output_data = nullptr;
    CHECK_CUDA(cudaMalloc(&input_data, input_size));
    CHECK_CUDA(cudaMalloc(&output_data, input_size));
    CHECK_CUDA(cudaMemcpy(input_data, input.data.data(), input_size, cudaMemcpyHostToDevice));

    dim3 blockSize(TILE_SIZE,TILE_SIZE);
    dim3 gridSize(
        (input.width + TILE_SIZE - 1) / TILE_SIZE,
        (input.height + TILE_SIZE - 1) / TILE_SIZE
        );

    box_blur_tiled_kernel_rgb<<<gridSize,blockSize>>>(input_data, output_data, input.width, input.height);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output.data.data(), output_data, input_size, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(input_data));
    CHECK_CUDA(cudaFree(output_data));

    std::cout << "***** Finished box_blur_cuda_tiled function: "
    << input.width << "x" << input.height << " *****" << std::endl;
}

// ===========================================================
// GAUSSIAN BLUR RGB
// ===========================================================

__global__ void gaussian_blur_naive_kernel_rgb(const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int sum_r = 0, sum_g = 0, sum_b = 0;
    for(int dy = -1; dy <= 1; dy++) {
        for(int dx = -1; dx <= 1; dx++) {
            int py = min(max(y+dy, 0), height - 1);
            int px = min(max(x+dx, 0), width - 1);
            int idx = (py*width+px)*3;
            int weight = (dy == 0 && dx == 0) ? 4 : (dy == 0 || dx == 0) ? 2 : 1;
            sum_r += weight * input[idx];
            sum_g += weight * input[idx+1];
            sum_b += weight * input[idx+2];
        }
    }

    int out_idx = (y * width + x) * 3;
    output[out_idx] = static_cast<uint8_t>(sum_r / 16);
    output[out_idx+1] = static_cast<uint8_t>(sum_g / 16);
    output[out_idx+2] = static_cast<uint8_t>(sum_b / 16);
}

void gaussian_blur_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size, int block_size){
    std::cout << "***** Starting gaussian_blur_cuda_naive_rgb function *******"
        << std::endl;

    output.width = input.width;
    output.height = input.height;
    output.max_val = input.max_val;
    output.data.resize(input.data.size());

    size_t input_size = input.data.size() * sizeof(uint8_t);

    uint8_t* input_data = nullptr, *output_data = nullptr;
    CHECK_CUDA(cudaMalloc(&input_data, input_size));
    CHECK_CUDA(cudaMalloc(&output_data, input_size));
    CHECK_CUDA(cudaMemcpy(input_data, input.data.data(), input_size, cudaMemcpyHostToDevice));

    dim3 blockSize(block_size,block_size);
    dim3 gridSize(
        (input.width + blockSize.x - 1) / blockSize.x,
        (input.height + blockSize.y - 1) / blockSize.y
     );

    gaussian_blur_naive_kernel_rgb<<<gridSize, blockSize>>>(input_data, output_data, input.width, input.height);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output.data.data(), output_data,
     input_size, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(input_data));
    CHECK_CUDA(cudaFree(output_data));

    std::cout << "***** Finished gaussian_blur_cuda_naive_rgb function: "
    << input.width << "x" << input.height << " *****" << std::endl;
}

__global__ void gaussian_blur_tiled_kernel_rgb(const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output, int width, int height) {
    __shared__ uint8_t tile[TILE_SIZE + 2*HALO][TILE_SIZE + 2*HALO][3]; // aggiungo 1 pixel di bordo per ogni lato

    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x*TILE_SIZE +tx, y = blockIdx.y*TILE_SIZE +ty;

    for (int dy =- HALO; dy <= HALO; ++dy) {
        for (int dx = -HALO; dx <= HALO; ++dx) {
            int py = min(max(y+dy,0), height - 1);
            int px = min(max(x+dx,0), width - 1);
            int idx = (py*width+px)*3;
            tile[ty+dy+HALO][tx+dx+HALO][0] = input[idx];
            tile[ty+dy+HALO][tx+dx+HALO][1] = input[idx+1];
            tile[ty+dy+HALO][tx+dx+HALO][2] = input[idx+2];
        }
    }
    __syncthreads();
    if (x >= width || y >= height) return;

    int sum_r = 0, sum_g = 0, sum_b = 0;
    for(int dy = -HALO; dy <= HALO; dy++) {
        for(int dx = -HALO; dx <= HALO; dx++) {
            int weight = (dy == 0 && dx == 0) ? 4 : (dy == 0 || dx == 0) ? 2 : 1;
            sum_r += weight*tile[ty+dy+HALO][tx+dx+HALO][0];
            sum_g += weight*tile[ty+dy+HALO][tx+dx+HALO][1];
            sum_b += weight*tile[ty+dy+HALO][tx+dx+HALO][2];
        }
    }

    int out_idx = (y*width+x)*3;
    output[out_idx] = static_cast<uint8_t>(sum_r / 16);
    output[out_idx+1] = static_cast<uint8_t>(sum_g / 16);
    output[out_idx+2] = static_cast<uint8_t>(sum_b / 16);
}

void gaussian_blur_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size){
    std::cout << "***** Starting gaussian_blur_cuda_tiled_rgb function *******" << std::endl;

    output.width = input.width;
    output.height = input.height;
    output.max_val = input.max_val;
    output.data.resize(input.data.size());

    size_t input_size = input.data.size() * sizeof(uint8_t);
    uint8_t* input_data = nullptr, *output_data = nullptr;
    CHECK_CUDA(cudaMalloc(&input_data, input_size));
    CHECK_CUDA(cudaMalloc(&output_data, input_size));
    CHECK_CUDA(cudaMemcpy(input_data, input.data.data(), input_size, cudaMemcpyHostToDevice));

    dim3 blockSize(TILE_SIZE,TILE_SIZE);
    dim3 gridSize(
        (input.width + TILE_SIZE - 1) / TILE_SIZE,
        (input.height + TILE_SIZE - 1) / TILE_SIZE
        );

    gaussian_blur_tiled_kernel_rgb<<<gridSize,blockSize>>>(input_data, output_data, input.width, input.height);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output.data.data(), output_data, input_size, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(input_data));
    CHECK_CUDA(cudaFree(output_data));

    std::cout << "***** Finished gaussian_blur_cuda_tiled_rgb function: "
    << input.width << "x" << input.height << " *****" << std::endl;
}

// ===========================================================
//  SHARPEN RGB
// ===========================================================

__global__ void sharpen_naive_kernel_rgb(const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int sum_r = 0, sum_g = 0, sum_b = 0;
    for(int dy = -1; dy <= 1; dy++) {
        for(int dx = -1; dx <= 1; dx++) {
            int py = min(max(y+dy, 0), height - 1);
            int px = min(max(x+dx, 0), width - 1);
            int idx = (py*width+px)*3;
            int weight = (dy == 0 && dx == 0) ? 5 : (dy == 0 || dx == 0) ? -1 : 0;
            sum_r += weight * input[idx];
            sum_g += weight * input[idx+1];
            sum_b += weight * input[idx+2];
        }
    }
    if (sum_r < 0) sum_r = 0;
    if (sum_g < 0) sum_g = 0;
    if (sum_b < 0) sum_b = 0;
    if (sum_r > 255) sum_r = 255;
    if (sum_g > 255) sum_g = 255;
    if (sum_b > 255) sum_b = 255;

    int out_idx = (y * width + x) * 3;
    output[out_idx] = static_cast<uint8_t>(sum_r);
    output[out_idx+1] = static_cast<uint8_t>(sum_g);
    output[out_idx+2] = static_cast<uint8_t>(sum_b);
}

void sharpen_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int block_size){
    std::cout << "***** Starting sharpen_cuda_naive_rgb function *******"
        << std::endl;

    output.width = input.width;
    output.height = input.height;
    output.max_val = input.max_val;
    output.data.resize(input.data.size());

    size_t input_size = input.data.size() * sizeof(uint8_t);

    uint8_t* input_data = nullptr, *output_data = nullptr;
    CHECK_CUDA(cudaMalloc(&input_data, input_size));
    CHECK_CUDA(cudaMalloc(&output_data, input_size));
    CHECK_CUDA(cudaMemcpy(input_data, input.data.data(), input_size, cudaMemcpyHostToDevice));

    dim3 blockSize(block_size,block_size);
    dim3 gridSize(
        (input.width + blockSize.x - 1) / blockSize.x,
        (input.height + blockSize.y - 1) / blockSize.y
     );

    sharpen_naive_kernel_rgb<<<gridSize, blockSize>>>(input_data, output_data, input.width, input.height);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output.data.data(), output_data,
     input_size, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(input_data));
    CHECK_CUDA(cudaFree(output_data));

    std::cout << "***** Finished sharpen_cuda_naive_rgb function: "
    << input.width << "x" << input.height << " *****" << std::endl;
}

__global__ void sharpen_tiled_kernel_rgb(const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output, int width, int height) {
    __shared__ uint8_t tile[TILE_SIZE + 2*HALO][TILE_SIZE + 2*HALO][3]; // aggiungo 1 pixel di bordo per ogni lato

    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x*TILE_SIZE +tx, y = blockIdx.y*TILE_SIZE +ty;

    for (int dy =- HALO; dy <= HALO; ++dy) {
        for (int dx = -HALO; dx <= HALO; ++dx) {
            int py = min(max(y+dy,0), height - 1);
            int px = min(max(x+dx,0), width - 1);
            int idx = (py*width+px)*3;
            tile[ty+dy+HALO][tx+dx+HALO][0] = input[idx];
            tile[ty+dy+HALO][tx+dx+HALO][1] = input[idx+1];
            tile[ty+dy+HALO][tx+dx+HALO][2] = input[idx+2];
        }
    }
    __syncthreads();
    if (x >= width || y >= height) return;

    int sum_r = 0, sum_g = 0, sum_b = 0;
    for(int dy = -HALO; dy <= HALO; dy++) {
        for(int dx = -HALO; dx <= HALO; dx++) {
            int weight = (dy == 0 && dx == 0) ? 5 : (dy == 0 || dx == 0) ? -1 : 0;
            sum_r += weight*tile[ty+dy+HALO][tx+dx+HALO][0];
            sum_g += weight*tile[ty+dy+HALO][tx+dx+HALO][1];
            sum_b += weight*tile[ty+dy+HALO][tx+dx+HALO][2];
        }
    }

    if (sum_r < 0) sum_r = 0;
    if (sum_g < 0) sum_g = 0;
    if (sum_b < 0) sum_b = 0;
    if (sum_r > 255) sum_r = 255;
    if (sum_g > 255) sum_g = 255;
    if (sum_b > 255) sum_b = 255;

    int out_idx = (y*width+x)*3;
    output[out_idx] = static_cast<uint8_t>(sum_r);
    output[out_idx+1] = static_cast<uint8_t>(sum_g);
    output[out_idx+2] = static_cast<uint8_t>(sum_b);
}

void sharpen_cuda_tiled_rgb(const RGBImage& input, RGBImage& output){
    std::cout << "***** Starting sharpen_cuda_tiled_rgb function *******" << std::endl;

    output.width = input.width;
    output.height = input.height;
    output.max_val = input.max_val;
    output.data.resize(input.data.size());

    size_t input_size = input.data.size() * sizeof(uint8_t);
    uint8_t* input_data = nullptr, *output_data = nullptr;
    CHECK_CUDA(cudaMalloc(&input_data, input_size));
    CHECK_CUDA(cudaMalloc(&output_data, input_size));
    CHECK_CUDA(cudaMemcpy(input_data, input.data.data(), input_size, cudaMemcpyHostToDevice));

    dim3 blockSize(TILE_SIZE,TILE_SIZE);
    dim3 gridSize(
        (input.width + TILE_SIZE - 1) / TILE_SIZE,
        (input.height + TILE_SIZE - 1) / TILE_SIZE
        );

    sharpen_tiled_kernel_rgb<<<gridSize,blockSize>>>(input_data, output_data, input.width, input.height);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(output.data.data(), output_data, input_size, cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(input_data));
    CHECK_CUDA(cudaFree(output_data));

    std::cout << "***** Finished sharpen_cuda_tiled_rgb function: "
    << input.width << "x" << input.height << " *****" << std::endl;
}

#else

void box_blur_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size, int block_size){
    std::cerr << "***** Error on starting box_blur_cuda_naived_rgb: CUDA not working ******" << std::endl;
}
void box_blur_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size){
    std::cerr << "***** Error on starting box_blur_cuda_tiled_rgb: CUDA not working ******" << std::endl;
}
void gaussian_blur_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size, int block_size){
    std::cerr << "***** Error on starting gaussian_blur_cuda_naived_rgb: CUDA not working ******" << std::endl;
}
void gaussian_blur_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size){
    std::cerr << "***** Error on starting gaussian_blur_cuda_tiled_rgb: CUDA not working ******" << std::endl;
}
void sharpen_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size, int block_size){
    std::cerr << "***** Error on starting sharpen_cuda_naived_rgb: CUDA not working ******" << std::endl;
}
void sharpen_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size){
    std::cerr << "***** Error on starting sharpen_cuda_tiled_rgb: CUDA not working ******" << std::endl;
}

#endif