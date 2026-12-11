# Auto-detect CUDA_HOME (honors CUDA_HOME, CUDA_PATH, PATH nvcc, /usr/local/cuda, or newest /usr/local/cuda-*)
CUDA_HOME ?= $(shell \
  if [ -n "$$CUDA_PATH" ] && [ -x "$$CUDA_PATH/bin/nvcc" ]; then echo "$$CUDA_PATH"; \
  elif command -v nvcc >/dev/null 2>&1; then dirname "$$(dirname "$$(readlink -f "$$(command -v nvcc)")")"; \
  elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda; \
  else ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -n1; fi)

NVCC ?= $(CUDA_HOME)/bin/nvcc
CUOBJDUMP ?= $(CUDA_HOME)/bin/cuobjdump
AR ?= ar
CUDA_ARCH ?= sm_80
ARCH_TAG = $(subst _,,$(CUDA_ARCH))
LIB_NAME = libglm5_$(ARCH_TAG).a
OBJ = glm5_kernels_$(ARCH_TAG).o

# Explicit native SASS cubin compilation (no PTX-only fallback)
NVCC_FLAGS = -arch=$(CUDA_ARCH) -O3 -Xcompiler -fPIC -std=c++17

all: $(LIB_NAME) verify_elf

$(OBJ): glm5_kernels.cu glm5_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c glm5_kernels.cu -o $(OBJ)

$(LIB_NAME): $(OBJ)
	$(AR) rcs $(LIB_NAME) $(OBJ)

verify_elf: $(OBJ)
	@echo "=== Verifying native $(CUDA_ARCH) ELF cubin with cuobjdump ==="
	$(CUOBJDUMP) --list-elf $(OBJ) | grep -q "$(CUDA_ARCH).cubin" || (echo "ERROR: missing $(CUDA_ARCH) ELF cubin!" && exit 1)
	$(CUOBJDUMP) --list-elf $(OBJ)

clean:
	rm -f glm5_kernels_*.o $(LIB_NAME)
