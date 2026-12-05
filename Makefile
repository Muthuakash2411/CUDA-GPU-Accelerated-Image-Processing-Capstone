NVCC = nvcc
TARGET = libimageprocessing.so
SOURCES = src/gpu_wrapper.cu src/cpu_processing.cpp

all: $(TARGET)

$(TARGET): $(SOURCES)
	nvcc -O2 -Xcompiler -fPIC -shared $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)

run: all
	python3 main.py --algorithm all
