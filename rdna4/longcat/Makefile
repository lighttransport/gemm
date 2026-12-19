# Native LongCat-Image DiT for MARCUS on RDNA4. Kernels compile at run time via HIPRTC (no hipcc).
CC = gcc
CFLAGS = -O3 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -I.. -march=native -D_GNU_SOURCE -fPIC
LDFLAGS = -ldl -lm -lpthread
DEPS = hip_longcat_runner.h ../qimg/hip_qimg_kernels.h ../qimg/qimg_fa16.inc ../hip_kernels_common.h ../hip_runner_common.h ../rocew.h

all: libhip_longcat.so libhip_longcat_vae.so libhip_longcat_blaslt.so libhip_longcat_sage.so

../qimg/qimg_fa16.inc:
	$(MAKE) -C ../qimg qimg_fa16.inc

libhip_longcat.so: hip_longcat_runner.c longcat_te.inc longcat_st_impl.c ../rocew.c $(DEPS)
	$(CC) $(CFLAGS) -shared -o $@ hip_longcat_runner.c longcat_st_impl.c ../rocew.c $(LDFLAGS)

clean:
	rm -f libhip_longcat.so

# FLUX.1 16-ch VAE decoder: reuses the rdna4/flux2 HIP VAE (separate .so: both runners define hip_runner_common).
libhip_longcat_vae.so: longcat_vae.c ../flux2/hip_flux2_runner.c ../../common/flux2_klein_vae.h longcat_st_impl.c ../rocew.c
	$(CC) $(CFLAGS) -fopenmp -shared -o $@ longcat_vae.c longcat_st_impl.c ../rocew.c $(LDFLAGS)

# hipBLASLt INT8 GEMM plugin (dlopened; must share the runner's libamdhip64 -> ROCEW_ROCM_LIB=$(ROCM_PATH)/lib)
ROCM_PATH ?= /opt/rocm
libhip_longcat_blaslt.so: longcat_blaslt.cpp
	$(ROCM_PATH)/bin/hipcc -O3 --offload-arch=gfx1201 -shared -fPIC -o $@ longcat_blaslt.cpp -lhipblaslt

bench_blaslt: bench_blaslt.cpp
	$(ROCM_PATH)/bin/hipcc -O3 --offload-arch=gfx1201 -o $@ bench_blaslt.cpp -lhipblaslt

# SageAttention gfx12 (INT8 QK / FP8 PV): rdna4/qimg21 wrapper, LongCat-tuned instantiation, built against this ROCm
# so it shares the runner's runtime. tools/sage_sweep.hip measures the variants.
libhip_longcat_sage.so: longcat_sage.hip ../../tmp/qimg21/sage_device.inc
	$(ROCM_PATH)/bin/hipcc -I../../tmp/rocwmma/library/include -std=c++17 -O3 -ffp-contract=off --offload-arch=gfx1201 -fPIC -shared $< -o $@

sage_sweep: tools/sage_sweep.hip ../../tmp/qimg21/sage_device.inc
	$(ROCM_PATH)/bin/hipcc -std=c++17 -O3 -ffp-contract=off --offload-arch=gfx1201 -I../../tmp/rocwmma/library/include $< -o $@
