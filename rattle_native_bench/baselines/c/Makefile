# Expert C baselines: GCC and Clang, scalar autovec / AVX2 / AVX-512.
# AVX2 binaries are compiled for x86-64-v3 so they run on non-AVX-512 hosts.
# AVX-512 kernels live in their own TU; main/dataset stay on x86-64-v3.

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
COMMON := $(ROOT)/../common
BUILD := $(ROOT)/build

CC_GCC ?= gcc
CC_CLANG ?= clang
CFLAGS_BASE := -O3 -flto -Wall -Wextra -std=c11 -fno-math-errno -fPIC
CFLAGS_NATIVE := $(CFLAGS_BASE) -march=native
CFLAGS_AVX2 := $(CFLAGS_BASE) -march=x86-64-v3 -mavx2 -mfma -mbmi2 -mpopcnt
CFLAGS_AVX512_TU := $(CFLAGS_BASE) -march=native -mavx512f -mavx512vl -mavx512dq -mavx512bw
CFLAGS_HOST := $(CFLAGS_BASE) -march=x86-64-v3
LIBS := -lz -ldl

SRCS_COMMON := $(COMMON)/dataset.c inflate.c main.c

.PHONY: all clean dirs

all: dirs \
	$(BUILD)/c_gcc_autovec $(BUILD)/c_gcc_avx2 $(BUILD)/c_gcc_avx512 \
	$(BUILD)/c_clang_autovec $(BUILD)/c_clang_avx2 $(BUILD)/c_clang_avx512

dirs:
	mkdir -p $(BUILD)

$(BUILD)/c_gcc_autovec: dirs $(SRCS_COMMON) kernels_scalar.c
	$(CC_GCC) $(CFLAGS_NATIVE) -o $@ $(SRCS_COMMON) kernels_scalar.c $(LIBS)

$(BUILD)/c_clang_autovec: dirs $(SRCS_COMMON) kernels_scalar.c
	$(CC_CLANG) $(CFLAGS_NATIVE) -o $@ $(SRCS_COMMON) kernels_scalar.c $(LIBS)

$(BUILD)/c_gcc_avx2: dirs $(SRCS_COMMON) kernels_avx2.c
	$(CC_GCC) $(CFLAGS_AVX2) -o $@ $(SRCS_COMMON) kernels_avx2.c $(LIBS)

$(BUILD)/c_clang_avx2: dirs $(SRCS_COMMON) kernels_avx2.c
	$(CC_CLANG) $(CFLAGS_AVX2) -o $@ $(SRCS_COMMON) kernels_avx2.c $(LIBS)

$(BUILD)/c_gcc_avx512: dirs $(SRCS_COMMON) kernels_avx512.c
	$(CC_GCC) $(CFLAGS_HOST) -c -o $(BUILD)/gcc_main.o main.c
	$(CC_GCC) $(CFLAGS_HOST) -c -o $(BUILD)/gcc_dataset.o $(COMMON)/dataset.c
	$(CC_GCC) $(CFLAGS_HOST) -c -o $(BUILD)/gcc_inflate.o inflate.c
	$(CC_GCC) $(CFLAGS_AVX512_TU) -c -o $(BUILD)/gcc_k512.o kernels_avx512.c
	$(CC_GCC) $(CFLAGS_NATIVE) -o $@ $(BUILD)/gcc_main.o $(BUILD)/gcc_dataset.o $(BUILD)/gcc_inflate.o $(BUILD)/gcc_k512.o $(LIBS)

$(BUILD)/c_clang_avx512: dirs $(SRCS_COMMON) kernels_avx512.c
	$(CC_CLANG) $(CFLAGS_HOST) -c -o $(BUILD)/clang_main.o main.c
	$(CC_CLANG) $(CFLAGS_HOST) -c -o $(BUILD)/clang_dataset.o $(COMMON)/dataset.c
	$(CC_CLANG) $(CFLAGS_HOST) -c -o $(BUILD)/clang_inflate.o inflate.c
	$(CC_CLANG) $(CFLAGS_AVX512_TU) -c -o $(BUILD)/clang_k512.o kernels_avx512.c
	$(CC_CLANG) $(CFLAGS_NATIVE) -o $@ $(BUILD)/clang_main.o $(BUILD)/clang_dataset.o $(BUILD)/clang_inflate.o $(BUILD)/clang_k512.o $(LIBS)

clean:
	rm -rf $(BUILD)
