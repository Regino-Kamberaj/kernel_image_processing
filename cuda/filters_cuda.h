//
// Created by Regino Kamberaj on 14/11/2026.
//

#ifndef KERNEL_IMG_PROCESSING_FILTERS_CUDA_H
#define KERNEL_IMG_PROCESSING_FILTERS_CUDA_H

#include "../include/image_io.h"
#define TILE_SIZE 16
#define HALO 1

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error " << cudaGetErrorString(err) \
                << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

//Grayscale
void box_blur_cuda_naive(const GrayImage& input, GrayImage& output, int kernel_size = 3, int block_size = 16);
void box_blur_cuda_tiled(const GrayImage& input, GrayImage& output, int kernel_size = 3);
void box_blur_cuda_tiled_optimized(const GrayImage& input, GrayImage& output, int kernel_size = 3);

void gaussian_blur_cuda_naive(const GrayImage& input, GrayImage& output, int block_size = 16);
void gaussian_blur_cuda_tiled(const GrayImage& input, GrayImage& output);

void sharpen_cuda_naive(const GrayImage& input, GrayImage& output, int block_size = 16);
void sharpen_cuda_tiled(const GrayImage& input, GrayImage& output);

//RGB
void box_blur_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size = 3, int block_size = 16);
void box_blur_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size = 3);

void gaussian_blur_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int kernel_size = 3, int block_size = 16);
void gaussian_blur_cuda_tiled_rgb(const RGBImage& input, RGBImage& output, int kernel_size = 3);

void sharpen_cuda_naive_rgb(const RGBImage& input, RGBImage& output, int block_size = 16);
void sharpen_cuda_tiled_rgb(const RGBImage& input, RGBImage& output);

#endif //KERNEL_IMG_PROCESSING_FILTERS_CUDA_H