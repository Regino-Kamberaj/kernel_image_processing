#include <iomanip>
#include <iostream>
#include <chrono>

#include "filters.h"
#include "../cuda/filters_cuda.h"
#include "../include/image_io.h"

static const std::string DEFAULT_INPUT =  "../test_images/pbmlib.ppm";
static const std::string DEFAULT_FILTER=  "box";
static const std::string DEFAULT_DEVICE =  "gpu_naive";
static const int NUM_ITERATIONS = 1;
static const int BLOCK_SIZE = 16;

static void execute_box_filter_device(std::string &device, GrayImage &img, GrayImage& output, int block_size) {
    if (device == "cpu") {
        box_blur_cpu(img, output);
    }else if (device == "gpu_naive") {
        box_blur_cuda_naive(img, output, 3, block_size);
    }else if (device == "gpu_tiled") {
        box_blur_cuda_tiled(img, output);
    }else if (device == "gpu_tiled_optimized") {
        box_blur_cuda_tiled_optimized(img, output);
    }else {
        std::cerr << "Unsupported device." << std::endl;
        //return 1;
    }
}
static void execute_box_filter_device_rgb(std::string &device, RGBImage &img, RGBImage& output, int block_size) {
    if (device == "cpu") {
        box_blur_cpu_rgb(img, output);
    }else if (device == "gpu_naive") {
        box_blur_cuda_naive_rgb(img, output, 3, block_size);
    }else if (device == "gpu_tiled") {
        box_blur_cuda_tiled_rgb(img, output);
    }else {
        std::cerr << "Unsupported device." << std::endl;
        //return 1;
    }
}

static void execute_gaussian_filter_device(std::string &device, GrayImage &img, GrayImage& output, int block_size) {
    if (device == "cpu") {
        gaussian_blur_cpu(img, output);
    }else if (device == "gpu_naive") {
        gaussian_blur_cuda_naive(img, output, block_size);
    }else if (device == "gpu_tiled") {
        gaussian_blur_cuda_tiled(img, output);
    }else {
        std::cerr << "Unsupported device." << std::endl;
        //return 1;
    }
}
static void execute_gaussian_filter_device_rgb(std::string &device, RGBImage &img, RGBImage& output, int block_size) {
    if (device == "cpu") {
        gaussian_blur_cpu_rgb(img, output);
    }else if (device == "gpu_naive") {
        gaussian_blur_cuda_naive_rgb(img, output, 3, block_size);
    }else if (device == "gpu_tiled") {
        gaussian_blur_cuda_tiled_rgb(img, output);
    }else {
        std::cerr << "Unsupported device." << std::endl;
        //return 1;
    }
}

static void execute_sharpen_filter_device(std::string &device, GrayImage &img, GrayImage& output, int block_size) {
    if (device == "cpu") {
        sharpen_cpu(img, output);
    }else if (device == "gpu_naive") {
        sharpen_cuda_naive(img, output, block_size);
    }else if (device == "gpu_tiled") {
        sharpen_cuda_tiled(img, output);
    }else {
        std::cerr << "Unsupported device." << std::endl;
        //return 1;
    }
}
static void execute_sharpen_filter_device_rgb(std::string &device, RGBImage &img, RGBImage& output, int block_size) {
    if (device == "cpu") {
        sharpen_cpu_rgb(img, output);
    }else if (device == "gpu_naive") {
        sharpen_cuda_naive_rgb(img, output, block_size);
    }else if (device == "gpu_tiled") {
        sharpen_cuda_tiled_rgb(img, output);
    }else {
        std::cerr << "Unsupported device." << std::endl;
        //return 1;
    }
}

static void execute_filter_pgm(std::string &filter, std::string &device, GrayImage &img, GrayImage& output, int block_size) {
    if (filter == "box") {
        execute_box_filter_device(device, img, output, block_size);
    }else if (filter == "gaussian") {
        execute_gaussian_filter_device(device, img, output, block_size);
    }else if (filter == "sharpen") {
        execute_sharpen_filter_device(device, img, output, block_size);
    }else {
        std::cerr << "Unsupported filter." << std::endl;
        //return 1;
    }
}
static void execute_filter_ppm(std::string &filter, std::string &device, RGBImage &img, RGBImage& output, int block_size) {
    if (filter == "box") {
        execute_box_filter_device_rgb(device, img, output, block_size);
    }else if (filter == "gaussian") {
        execute_gaussian_filter_device_rgb(device, img, output, block_size);
    }else if (filter == "sharpen") {
        execute_sharpen_filter_device_rgb(device, img, output, block_size);
    }else {
        std::cerr << "Unsupported filter." << std::endl;
        //return 1;
    }
}


int main(int argc, char** argv) {
    std::string filename = (argc >= 2) ? argv[1] : DEFAULT_INPUT;
    std::string filter = (argc >= 3) ? argv[2] : DEFAULT_FILTER;
    int iterations = (argc >= 4) ? atoi(argv[3]) : NUM_ITERATIONS;
    std::string device = (argc >= 5) ? argv[4] : DEFAULT_DEVICE;
    int block_size = (argc >= 6) ? atoi(argv[5]) : BLOCK_SIZE;

    std::cout << "Input: " << filename
    << "\tFilter: " << filter
    << "\tBlock size:" << block_size
    << "\tDevice:" << device
    << "\tIterations: " << iterations << std::endl;

    // Determino l'estensione
    size_t dot_pos = filename.find_last_of('.');
    if (dot_pos == std::string::npos) {
        std::cerr << "Input without extension." << std::endl;
        return 1;
    }
    std::string ext = filename.substr(dot_pos);

    if (ext == ".pgm") {
        GrayImage img;
        if (!load_gray_image(filename, img)) {
            return 1;
        }

        std::cout << " PGM image loaded: " << img.width << "x" << img.height
        << " (max_val=" << img.max_val << ")" << std::endl;

        GrayImage output;

        execute_filter_pgm(filter, device, img, output, block_size);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            execute_filter_pgm(filter,device, img, output, block_size);
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double avg = elapsed / iterations;

        std::cout << " Elapsed cpu time: " << std::fixed << std::setprecision(3) << avg
        << " ms over " << iterations  << " iterations" << std::endl;

        std::string outname = "test_output_" + filter + ext;
        if (!save_gray_image(output, outname))
            return 1;

        std::cout << "Saved " << outname << std::endl;
    }
    else if (ext == ".ppm") {
        RGBImage img;
        if (!load_RGB_image(filename, img)) {
            return 1;
        }

        std::cout << " PPM image loaded: " << img.width << "x" << img.height
        << " (max_val=" << img.max_val << ")" << std::endl;

        RGBImage output;

        //Ne eseguo una di warm-up (per le malloc)
        execute_filter_ppm(filter, device, img, output, block_size);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            execute_filter_ppm(filter, device, img, output, block_size);
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double avg = elapsed / iterations;

        std::cout << " Elapsed cpu time: " << std::fixed << std::setprecision(3) << avg
        << " ms over " << iterations  << " iterations" << std::endl;

        std::string outname = "test_output_" + filter + device + ext;
        if (!save_RGB_image(output, outname))
            return 1;

        std::cout << "Saved " << outname << std::endl;
    }
    else {
        std::cerr << "Input extension not supported."<<std::endl;
        return 1;
    }
}