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
LIB_NAME = libbreadgin_$(ARCH_TAG).a
OBJ = breadgin_kernels_$(ARCH_TAG).o

# Explicit native SASS cubin compilation (no PTX-only fallback)
NVCC_FLAGS = -arch=$(CUDA_ARCH) -O3 -Xcompiler -fPIC -std=c++17

NEMOCHONK_OBJ = nemochonk_kernels_$(ARCH_TAG).o
DORY2_OBJ = dory2_kernels_$(ARCH_TAG).o
GDP_TRAIN_OBJ = gdp_train_kernels_$(ARCH_TAG).o
TRAIN_BWD_OBJ = train_bwd_kernels_$(ARCH_TAG).o
OBJS = $(OBJ) $(NEMOCHONK_OBJ) $(DORY2_OBJ) $(GDP_TRAIN_OBJ) $(TRAIN_BWD_OBJ)

all: $(LIB_NAME) verify_elf

$(OBJ): breadgin_kernels.cu breadgin_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c breadgin_kernels.cu -o $(OBJ)

$(NEMOCHONK_OBJ): nemochonk_kernels.cu breadgin_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c nemochonk_kernels.cu -o $@

$(DORY2_OBJ): dory2_kernels.cu breadgin_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c dory2_kernels.cu -o $@

$(GDP_TRAIN_OBJ): gdp_train_kernels.cu breadgin_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c gdp_train_kernels.cu -o $@

$(TRAIN_BWD_OBJ): train_bwd_kernels.cu breadgin_kernels.h
	$(NVCC) $(NVCC_FLAGS) -c train_bwd_kernels.cu -o $@

$(LIB_NAME): $(OBJS)
	$(AR) rcs $@ $^

verify_elf: $(OBJS)
	@echo "=== Verifying native $(CUDA_ARCH) ELF cubin with cuobjdump ==="
	@for obj in $(OBJS); do \
	  $(CUOBJDUMP) --list-elf $$obj | grep -q "$(CUDA_ARCH).cubin" || (echo "ERROR: missing $(CUDA_ARCH) ELF cubin in $$obj!" && exit 1); \
	  $(CUOBJDUMP) --list-elf $$obj; \
	done

clean:
	rm -f breadgin_kernels_*.o nemochonk_kernels_*.o dory2_kernels_*.o gdp_train_kernels_*.o train_bwd_kernels_*.o $(LIB_NAME)
