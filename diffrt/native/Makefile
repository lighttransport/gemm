# libdiffrt_rt.so: LightRT CPU triangle kernel + HIP trace backend + torch glue.
#   make LIGHTRT=/home/syoyo/work/lightrt
HIPCC ?= hipcc
CC ?= cc
GPU_ARCH ?= gfx1201
LIGHTRT ?= /home/syoyo/work/lightrt
ROCM_LIB ?= /opt/rocm/lib
OUT := $(abspath ../../tmp/diffrt/build)
CFLAGS ?= -std=c11 -O3 -fPIC -Wall -Wextra -msse4.1 -mavx2 -mfma -I$(LIGHTRT)
HIPFLAGS ?= -std=c++17 -O2 -fPIC -ffp-contract=off --offload-arch=$(GPU_ARCH) -I$(LIGHTRT) -I/opt/rocm/include

all: libdiffrt_rt.so

$(OUT):
	mkdir -p $@

$(OUT)/lightrt_c.o: $(LIGHTRT)/lightrt_c.c | $(OUT)
	$(CC) $(CFLAGS) -c $< -o $@
$(OUT)/lightrt_c_tri.o: $(LIGHTRT)/lightrt_c_tri.c | $(OUT)
	$(CC) $(CFLAGS) -c $< -o $@
$(OUT)/diffrt_rt.o: diffrt_rt.hip $(LIGHTRT)/lightrt_c_hip.hip | $(OUT)
	$(HIPCC) $(HIPFLAGS) -DLIGHTRT_HIP_SOURCE='"$(LIGHTRT)/lightrt_c_hip.hip"' -c $< -o $@
$(OUT)/lightrt_hip_lbvh.o: $(LIGHTRT)/lightrt_hip_lbvh.hip | $(OUT)
	$(HIPCC) $(HIPFLAGS) -I. -include lightrt_c_hip_device.h -c $< -o $@
$(OUT)/lightrt_hip_wmma.o: $(LIGHTRT)/lightrt_hip_wmma.hip | $(OUT)
	$(HIPCC) $(HIPFLAGS) -I. -include lightrt_c_hip_device.h -c $< -o $@

libdiffrt_rt.so: $(OUT)/diffrt_rt.o $(OUT)/lightrt_hip_lbvh.o $(OUT)/lightrt_c.o $(OUT)/lightrt_c_tri.o
	$(HIPCC) --offload-arch=$(GPU_ARCH) -shared -fPIC $^ -L$(ROCM_LIB) -Wl,-rpath,$(ROCM_LIB) -lm -lpthread -o $@.new
	mv $@.new $@

clean:
	rm -rf $(OUT) libdiffrt_rt.so
.PHONY: all clean
