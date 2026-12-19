# Makefile for HIP/ROCm Qwen-Image text-to-image runner (RDNA4)
#
# No hipcc required - kernels compiled at runtime via HIPRTC.
# Only needs gcc/g++ + ROCm runtime libraries (libamdhip64.so, libhiprtc.so) on the system.

CC = gcc
CFLAGS = -O3 -Wall -Wextra -I.. -march=native -D_GNU_SOURCE
LDFLAGS = -ldl -lm -lpthread

# Sources
ROCEW_SRC = ../rocew.c
RUNNER_SRC = hip_qimg_runner.c
LLM_SRC = ../llm/hip_llm_runner.c
TEST_SRC = test_hip_qimg.c

# Target
TARGET = test_hip_qimg
VERIFY_DIT = verify_qimg_dit

COMMON_DEPS = hip_qimg_runner.h hip_qimg_kernels.h qimg_gemm_wmma.inc qimg_fa16.inc qimg_gguf_dequant.inc \
              ../rocew.h ../hip_kernels_common.h ../hip_runner_common.h \
              ../../common/safetensors.h ../../common/ggml_dequant.h \
              ../../common/gguf_loader.h ../../common/bpe_tokenizer.h \
              ../../common/transformer.h ../../common/qwen_image_text_encoder.h \
              ../../common/qwen_image_dit.h ../../common/qwen_image_vae.h \
              ../../common/qwen_image_scheduler.h \
              ../llm/hip_llm_runner.h ../llm/hip_llm_runner.c

.PHONY: all clean run help

all: $(TARGET) $(VERIFY_DIT)

# Shared library for the Python (ctypes) Qwen-Image-Edit driver: qimg_edit_native.py
libhip_qimg.so: libhip_qimg_impl.c $(RUNNER_SRC) $(ROCEW_SRC) $(COMMON_DEPS)
	$(CC) $(CFLAGS) -fPIC -shared -fopenmp -include omp.h -Wno-error=incompatible-pointer-types -Wno-error=int-conversion -Wno-error=implicit-function-declaration -o $@ libhip_qimg_impl.c $(RUNNER_SRC) $(LLM_SRC) $(ROCEW_SRC) $(LDFLAGS)

# hipBLASLt plugin (QIMG_BLASLT=1), dlopened by libhip_qimg.so; needs hipcc + hipBLASLt.
HIPCC ?= hipcc
libqimg_blaslt.so: qimg_blaslt.hip
	$(HIPCC) -std=c++17 -O3 --offload-arch=gfx1201 -fPIC -shared $< -lhipblaslt -ldl -o $@

bench_qgemm: bench_qgemm.hip qimg_gemm_wmma.hip
	$(HIPCC) -std=c++17 -O3 --offload-arch=gfx1201 $< -o ../../tmp/qimg/bench_qgemm

# Tiled WMMA GEMM (ported from rdna4/llm/gemm_wmma.hip), embedded for HIPRTC.
%.inc: %.hip
	python3 -c 'import json,pathlib; print("static const char $*_source[] = " + json.dumps(pathlib.Path("$<").read_text()) + ";")' > $@

$(TARGET): $(TEST_SRC) $(RUNNER_SRC) $(ROCEW_SRC) $(COMMON_DEPS)
	$(CC) $(CFLAGS) -fopenmp -o $@ $(TEST_SRC) $(RUNNER_SRC) $(LLM_SRC) $(ROCEW_SRC) $(LDFLAGS)

$(VERIFY_DIT): verify_qimg_dit.c $(RUNNER_SRC) $(ROCEW_SRC) $(COMMON_DEPS)
	$(CC) $(CFLAGS) -fopenmp -o $@ verify_qimg_dit.c $(RUNNER_SRC) $(LLM_SRC) $(ROCEW_SRC) $(LDFLAGS)

run: $(TARGET)
	@echo "Usage: ./$(TARGET) --dit <dit.safetensors> [--vae <vae.safetensors>] [--steps N] [-o out.ppm] [-d dev]"

clean:
	rm -f $(TARGET) $(VERIFY_DIT) qimg_gemm_wmma.inc qimg_fa16.inc libhip_qimg.so

help:
	@echo "HIP/ROCm Qwen-Image Text-to-Image Runner (HIPRTC-based, no hipcc needed)"
	@echo "========================================================================"
	@echo ""
	@echo "Build:"
	@echo "  make              - Build test_hip_qimg"
	@echo "  make clean        - Remove built files"
	@echo ""
	@echo "Run:"
	@echo "  ./test_hip_qimg --dit <dit.safetensors> [--vae <vae.safetensors>]"
	@echo "                  [--height H] [--width W] [--steps N] [--seed S]"
	@echo "                  [-o out.ppm] [-d dev] [-v]"
	@echo ""
	@echo "Modes:"
	@echo "  --test-init       Initialize HIP, compile kernels"
	@echo "  --test-dit        Run single DiT step and print diagnostics"
	@echo "  --test-vae        Run VAE decode test"
	@echo "  --generate        Full N-step denoising + optional VAE decode"
	@echo ""
	@echo "Architecture: GPU DiT (60 dual-stream blocks) on RDNA4"
	@echo ""
	@echo "Requirements:"
	@echo "  - libamdhip64.so (HIP runtime)"
	@echo "  - libhiprtc.so (HIPRTC runtime compiler)"
	@echo "  - GPU with RDNA4 (gfx1200/gfx1201)"
