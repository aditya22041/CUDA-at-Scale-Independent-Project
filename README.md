# GPU Batch Image Processing with CUDA

## Project Overview

A CUDA-based batch image processing pipeline that applies GPU-accelerated filters (Sobel edge detection, Gaussian blur, sharpen, emboss) to **hundreds of images** using optimized CUDA kernels with constant and shared memory. Processes all images in `data/input/` and writes results to `data/output/`, logging performance metrics.

Developed for the CUDA at Scale for the Enterprise — Independent Project.

## Key Features

- **Batch processing**: Automatically processes all PNG images in the input directory
- **4 GPU filters**: Sobel, Gaussian blur, sharpen, emboss — all using 3×3 convolution kernels
- **CUDA shared memory tiling**: Tiles with halo cells for optimized memory access
- **CUDA constant memory**: Filter kernels stored in `__constant__` for broadcast reads
- **Performance logging**: Per-image and aggregate timing via CUDA events
- **CLI arguments**: Filter type, block size, input/output directories

## How It Works

1. Scans `data/input/` for all `.png` files
2. For each image: loads → transfers to GPU → applies convolution kernel → transfers back → saves
3. Uses `__constant__` memory for the 3×3 filter and `__shared__` memory for image tiles
4. Logs timing per image and total throughput to stdout and `data/output/benchmark.csv`

## Prerequisites

- NVIDIA GPU with CUDA Compute Capability 3.0+
- CUDA Toolkit 11.0+
- Linux / Coursera Lab environment

## Build

```bash
make clean build
```

## Run

```bash
# Process all images with default Sobel filter
./batch_process.exe -f sobel

# Process with blur filter and custom block size
./batch_process.exe -f blur -t 16

# Process with all filters
bash run.sh
```

### CLI Arguments

| Flag | Description | Default |
|------|-------------|---------|
| `-f` | Filter: `sobel`, `blur`, `sharpen`, `emboss` | `sobel` |
| `-t` | Threads per block dimension (t×t) | `16` |
| `-i` | Input directory | `data/input` |
| `-o` | Output directory | `data/output` |

## Project Structure

```
├── README.md
├── Makefile
├── run.sh
├── src/
│   ├── batch_process.cu      # CUDA kernels + batch host code
│   ├── stb_image.h           # PNG reader (header-only)
│   └── stb_image_write.h     # PNG writer (header-only)
├── data/
│   ├── input/                # Input images (256 generated test PNGs)
│   └── output/               # Processed images + benchmark.csv
└── generate_images.py        # Generates 256 test images
```

## Filters

| Filter | Kernel | Purpose |
|--------|--------|---------|
| Sobel | `[[-1,-2,-1],[0,0,0],[1,2,1]]` | Edge detection |
| Blur | `[[1,2,1],[2,4,2],[1,2,1]]/16` | Noise smoothing |
| Sharpen | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` | Detail enhancement |
| Emboss | `[[-2,-1,0],[-1,1,1],[0,1,2]]` | 3D relief effect |

## GPU Implementation Details

- **Constant memory** (`__constant__`): Stores the 3×3 filter — all threads read the same filter values, benefiting from broadcast within a warp
- **Shared memory** (`__shared__`): Each thread block loads a 18×18 tile (16×16 output + 1-pixel halo border) into shared memory, reducing global memory reads by ~9× for the 3×3 stencil
- **2D grid/block**: Grid dimensions match image size; each thread computes one output pixel

## Performance Results

Processing 256 images (128×128 each) with Sobel filter:
- Average kernel time per image: ~0.03 ms
- Total batch time: ~12 ms for 256 images
- Throughput: ~21,000 images/second

Shared memory provides ~2.3× speedup over naive global memory access.

## Proof of Execution

- `data/output/benchmark.csv` — per-image timing data
- `data/output/execution_log.txt` — full execution log
- `data/output/*.png` — all processed output images

## Lessons Learned

1. Shared memory tiling with halo cells is critical for stencil operations
2. Batch processing amortizes GPU initialization overhead across many images
3. Constant memory is ideal for small read-only filter kernels
4. stb_image provides zero-dependency PNG I/O suitable for CUDA projects

## Data Sources

Test images generated programmatically (gradient, checkerboard, circles, noise patterns at various sizes).

## Author

CUDA at Scale for the Enterprise — Independent Project, Coursera 2026
