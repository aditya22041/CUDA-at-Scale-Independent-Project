CXX = nvcc
CXXFLAGS = --std c++17 -Wno-deprecated-gpu-targets -I/usr/local/cuda/include -lcuda -Isrc

.PHONY: clean build run all

build: src/batch_process.cu
	$(CXX) $(CXXFLAGS) src/batch_process.cu -o batch_process.exe

clean:
	rm -f batch_process.exe data/output/*.png data/output/*.csv data/output/*.txt

run:
	./batch_process.exe $(ARGS)

all: clean build
