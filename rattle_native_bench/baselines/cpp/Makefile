ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
COMMON := $(ROOT)/../common
C := $(ROOT)/../c
BUILD := $(ROOT)/build

CXX_GCC ?= g++
CXX_CLANG ?= clang++
CC_GCC ?= gcc
C_CLANG ?= clang
CXXFLAGS := -std=c++20 -O3 -flto -Wall -Wextra -march=native -fno-math-errno
CFLAGS := -O3 -flto -Wall -Wextra -march=native -fno-math-errno -std=c11 -fPIC
LIBS := -lz -ldl

# Discover libstdc++ include/lib dirs from g++ so clang++ does not hardcode a GCC version.
GCC_LIBSTDCPP_SO := $(shell $(CXX_GCC) -print-file-name=libstdc++.so 2>/dev/null)
GCC_LIBDIR := $(dir $(GCC_LIBSTDCPP_SO))
GCC_CXX_INCS := $(shell $(CXX_GCC) -x c++ -E -Wp,-v /dev/null 2>&1 | awk '/^ /{print "-I"$$1}')
CLANG_CXXFLAGS := $(CXXFLAGS) -stdlib=libstdc++ $(GCC_CXX_INCS) -L$(GCC_LIBDIR)

.PHONY: all clean dirs

all: dirs $(BUILD)/cpp_gcc $(BUILD)/cpp_clang

dirs:
	mkdir -p $(BUILD)

$(BUILD)/cpp_gcc: dirs kernels.cpp main.cpp $(COMMON)/dataset.c $(C)/inflate.c
	$(CC_GCC) $(CFLAGS) -c $(COMMON)/dataset.c -o $(BUILD)/gcc_dataset.o
	$(CC_GCC) $(CFLAGS) -c $(C)/inflate.c -o $(BUILD)/gcc_inflate.o
	$(CXX_GCC) $(CXXFLAGS) -c kernels.cpp -o $(BUILD)/gcc_kern.o
	$(CXX_GCC) $(CXXFLAGS) -c main.cpp -o $(BUILD)/gcc_main.o
	$(CXX_GCC) $(CXXFLAGS) -o $@ $(BUILD)/gcc_kern.o $(BUILD)/gcc_main.o $(BUILD)/gcc_dataset.o $(BUILD)/gcc_inflate.o $(LIBS)

$(BUILD)/cpp_clang: dirs kernels.cpp main.cpp $(COMMON)/dataset.c $(C)/inflate.c
	$(C_CLANG) $(CFLAGS) -c $(COMMON)/dataset.c -o $(BUILD)/clang_dataset.o
	$(C_CLANG) $(CFLAGS) -c $(C)/inflate.c -o $(BUILD)/clang_inflate.o
	$(CXX_CLANG) $(CLANG_CXXFLAGS) -c kernels.cpp -o $(BUILD)/clang_kern.o
	$(CXX_CLANG) $(CLANG_CXXFLAGS) -c main.cpp -o $(BUILD)/clang_main.o
	$(CXX_CLANG) $(CLANG_CXXFLAGS) -o $@ $(BUILD)/clang_kern.o $(BUILD)/clang_main.o $(BUILD)/clang_dataset.o $(BUILD)/clang_inflate.o $(LIBS)

clean:
	rm -rf $(BUILD)
