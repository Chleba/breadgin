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

NEMOCHONK_OBJ = nemochonk_kernels_$(ARCH_TAG).o
OBJS = $(OBJ)
ifeq ($(CUDA_ARCH),sm_80)
OBJS += $(NEMOCHONK_OBJ)
endif

all: $(LIB_NAME) verify_elf

$(OBJ): glm5_kernels.cu glm5_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c glm5_kernels.cu -o $(OBJ)

$(NEMOCHONK_OBJ): nemochonk_kernels.cu glm5_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c nemochonk_kernels.cu -o $@

$(LIB_NAME): $(OBJS)
	$(AR) rcs $@ $^

verify_elf: $(OBJS)
	@echo "=== Verifying native $(CUDA_ARCH) ELF cubin with cuobjdump ==="
	@for obj in $(OBJS); do \
	  $(CUOBJDUMP) --list-elf $$obj | grep -q "$(CUDA_ARCH).cubin" || (echo "ERROR: missing $(CUDA_ARCH) ELF cubin in $$obj!" && exit 1); \
	  $(CUOBJDUMP) --list-elf $$obj; \
	done

clean:
	rm -f glm5_kernels_*.o nemochonk_kernels_*.o $(LIB_NAME)
