#!/usr/bin/env bash
set -e
echo "=== GPU Batch Image Processing ==="
make clean build
mkdir -p data/output

for filter in sobel blur sharpen emboss; do
    echo ""
    echo "--- Running filter: $filter ---"
    ./batch_process.exe -f $filter
done

echo ""
echo "=== Complete ==="
echo "Output images: data/output/"
echo "Benchmark: data/output/benchmark.csv"
