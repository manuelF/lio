# Fused Native CUDA XLA FFI Kernels for LIO-JAX
# Always uses bare `nvcc` from PATH (per CLAUDE.md) with both cubin and PTX entries.

NVCC      := nvcc
PYTHON    ?= $(abspath ../../../.venv/bin/python)
FFI_INC   := $(shell $(PYTHON) -c "import jax; print(jax.ffi.include_dir())")

# Include Pascal (sm_61) + Ampere (sm_86) cubin + compute_86 PTX for forward compatibility
GENCODE   := -gencode arch=compute_61,code=sm_61 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_86,code=compute_86

NVCCFLAGS := -O3 -std=c++17 -lineinfo --ptxas-options=-v -diag-suppress 2473 $(GENCODE) \
             -I$(FFI_INC) -I. \
             -Xcompiler -fPIC,-Wall,-Wextra,-Wno-unused-parameter

TARGET    := liblio_cuda_ffi.so
SRCS      := lio_grid_basis.cu lio_integrals.cu lio_forces.cu lio_eigh_small.cu
OBJS      := $(SRCS:.cu=.o)

.PHONY: all clean

all: $(TARGET)

%.o: %.cu lio_boys_hermite.cuh lio_boys_tables.cuh lio_fmm_mm.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -shared $(GENCODE) $(OBJS) -o $@

clean:
	rm -f $(OBJS) $(TARGET)
