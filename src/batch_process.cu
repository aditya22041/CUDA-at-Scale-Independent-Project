#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include <dirent.h>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define FILTER_SIZE 3
#define TILE_SIZE 16
#define BLOCK_SIZE (TILE_SIZE + FILTER_SIZE - 1)

__constant__ float d_filter[FILTER_SIZE * FILTER_SIZE];

// Shared memory convolution kernel
__global__ void convolutionShared(unsigned char *input, unsigned char *output, int width, int height) {
    __shared__ float tile[BLOCK_SIZE][BLOCK_SIZE];

    int col = blockIdx.x * TILE_SIZE + threadIdx.x - FILTER_SIZE / 2;
    int row = blockIdx.y * TILE_SIZE + threadIdx.y - FILTER_SIZE / 2;

    if (col >= 0 && col < width && row >= 0 && row < height)
        tile[threadIdx.y][threadIdx.x] = (float)input[row * width + col];
    else
        tile[threadIdx.y][threadIdx.x] = 0.0f;

    __syncthreads();

    int tx = threadIdx.x - FILTER_SIZE / 2;
    int ty = threadIdx.y - FILTER_SIZE / 2;
    int outCol = blockIdx.x * TILE_SIZE + tx;
    int outRow = blockIdx.y * TILE_SIZE + ty;

    if (tx >= 0 && tx < TILE_SIZE && ty >= 0 && ty < TILE_SIZE &&
        outCol < width && outRow < height) {
        float sum = 0.0f;
        for (int fr = 0; fr < FILTER_SIZE; fr++)
            for (int fc = 0; fc < FILTER_SIZE; fc++)
                sum += tile[ty + fr][tx + fc] * d_filter[fr * FILTER_SIZE + fc];
        output[outRow * width + outCol] = (unsigned char)fminf(fmaxf(sum, 0.0f), 255.0f);
    }
}

void getFilter(const std::string &name, float *filter) {
    if (name == "sobel") {
        float f[] = {-1,-2,-1, 0,0,0, 1,2,1};
        memcpy(filter, f, 9 * sizeof(float));
    } else if (name == "blur") {
        float f[] = {1.0f/16,2.0f/16,1.0f/16, 2.0f/16,4.0f/16,2.0f/16, 1.0f/16,2.0f/16,1.0f/16};
        memcpy(filter, f, 9 * sizeof(float));
    } else if (name == "sharpen") {
        float f[] = {0,-1,0, -1,5,-1, 0,-1,0};
        memcpy(filter, f, 9 * sizeof(float));
    } else {
        float f[] = {-2,-1,0, -1,1,1, 0,1,2};
        memcpy(filter, f, 9 * sizeof(float));
    }
}

std::vector<std::string> listPngs(const std::string &dir) {
    std::vector<std::string> files;
    DIR *d = opendir(dir.c_str());
    if (!d) return files;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        std::string name(e->d_name);
        if (name.size() > 4 && name.substr(name.size() - 4) == ".png")
            files.push_back(name);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    return files;
}

int main(int argc, char *argv[]) {
    std::string filterName = "sobel";
    int tpb = 16;
    std::string inDir = "data/input";
    std::string outDir = "data/output";

    for (int i = 1; i < argc; i++) {
        std::string opt(argv[i]);
        if (i + 1 < argc) {
            std::string val(argv[++i]);
            if (opt == "-f") filterName = val;
            else if (opt == "-t") tpb = atoi(val.c_str());
            else if (opt == "-i") inDir = val;
            else if (opt == "-o") outDir = val;
        }
    }

    float h_filter[9];
    getFilter(filterName, h_filter);
    cudaMemcpyToSymbol(d_filter, h_filter, 9 * sizeof(float));

    auto files = listPngs(inDir);
    printf("Found %zu images in %s\n", files.size(), inDir.c_str());
    printf("Filter: %s | Block: %dx%d\n\n", filterName.c_str(), tpb, tpb);

    std::ofstream csv(outDir + "/benchmark.csv");
    csv << "image,width,height,kernel_ms" << std::endl;

    std::ofstream log(outDir + "/execution_log.txt");
    log << "GPU Batch Image Processing — Execution Log\n";
    log << "Filter: " << filterName << "\n\n";

    float totalTime = 0;
    int processed = 0;

    for (auto &fname : files) {
        std::string inPath = inDir + "/" + fname;
        std::string outPath = outDir + "/" + fname.substr(0, fname.size() - 4) + "_" + filterName + ".png";

        int w, h, ch;
        unsigned char *img = stbi_load(inPath.c_str(), &w, &h, &ch, 1);
        if (!img) { fprintf(stderr, "Skip: %s\n", fname.c_str()); continue; }

        int sz = w * h;
        unsigned char *d_in, *d_out;
        cudaMalloc(&d_in, sz);
        cudaMalloc(&d_out, sz);
        cudaMemcpy(d_in, img, sz, cudaMemcpyHostToDevice);
        cudaMemset(d_out, 0, sz);

        dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        dim3 grid((w + TILE_SIZE - 1) / TILE_SIZE, (h + TILE_SIZE - 1) / TILE_SIZE);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);

        convolutionShared<<<grid, block>>>(d_in, d_out, w, h);

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);

        unsigned char *out = (unsigned char *)malloc(sz);
        cudaMemcpy(out, d_out, sz, cudaMemcpyDeviceToHost);
        stbi_write_png(outPath.c_str(), w, h, 1, out, w);

        printf("[%3d] %s (%dx%d) -> %.4f ms\n", processed + 1, fname.c_str(), w, h, ms);
        csv << fname << "," << w << "," << h << "," << ms << std::endl;
        log << fname << " " << w << "x" << h << " " << ms << " ms\n";

        totalTime += ms;
        processed++;

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(d_in);
        cudaFree(d_out);
        stbi_image_free(img);
        free(out);
    }

    printf("\nProcessed: %d images\n", processed);
    printf("Total kernel time: %.4f ms\n", totalTime);
    if (processed > 0)
        printf("Average: %.4f ms/image\n", totalTime / processed);

    log << "\nTotal: " << processed << " images, " << totalTime << " ms\n";
    csv.close();
    log.close();

    cudaDeviceReset();
    return 0;
}
