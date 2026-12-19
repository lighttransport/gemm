// Sweep SageAttention gfx12 (INT8 QK / FP8 PV) template variants on LongCat shapes.
// Same preprocessing as rdna4/qimg21/fast_sage.hip; checks each variant's output against the default config.
//   hipcc -std=c++17 -O3 -ffp-contract=off --offload-arch=gfx1201 -I../../tmp/rocwmma/library/include tools/sage_sweep.hip -o sage_sweep
#include <hip/hip_runtime.h>
#define SAGEATTN_GFX12_BUILD_AUX 1
#define SAGEATTN_GFX12_BUILD_PREPARE 0
#define SAGEATTN_GFX12_BUILD_ATTN_F16 0
#define SAGEATTN_GFX12_BUILD_ATTN_FP8 1
#define SAGEATTN_GFX12_BUILD_RAWQ_FP8 0
#include "../../../tmp/qimg21/sage_device.inc"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#define HC(e) do { hipError_t _e = (e); if (_e) { printf("HIP %d at %d\n", (int)_e, __LINE__); exit(1); } } while (0)

struct Ctx { int nq, pq, nk, H, qgroups, kgroups; int8_t *q8, *k8; uint8_t *v8; float *qs, *ks, *vs; __hip_bfloat16 *oh; size_t qn, kn; };

template <int BC, int BR, int QG, bool SAME, bool INVL, int SCO>
float run(Ctx &c, int iters) {
    auto launch = [&]() {
        qk_int8_sv_f8_native_2q_kernel<BC, 128, 0, 8, true, BR, true, false, __hip_bfloat16, int8_t, false, int8_t, uint8_t, false,
                                       false, SCO, false, false, QG, false, false, true, false, false, SAME, false, INVL>
            <<<dim3((c.nq + BR - 1)/BR, c.H), BR*(2/QG), 0, 0>>>(c.q8, c.k8, c.v8, c.oh, c.qs, c.ks, c.vs, 1, c.pq, c.nk, c.H, c.H,
            c.qn, 128, (int64_t)c.pq*128, c.kn, 128, (int64_t)c.nk*128, c.kn, c.nk, (int64_t)c.nk*128, c.qn, 128, (int64_t)c.pq*128,
            (int64_t)c.H*c.qgroups, c.qgroups, (int64_t)c.H*c.kgroups, c.kgroups, kHND, 0.08838834764831845f, false);
    };
    launch(); HC(hipDeviceSynchronize()); HC(hipGetLastError());
    hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b));
    for (int i = 0; i < 2; i++) launch();
    float best = 1e30f;
    for (int rep = 0; rep < 3; rep++) {
        HC(hipEventRecord(a)); for (int i = 0; i < iters; i++) launch(); HC(hipEventRecord(b)); HC(hipEventSynchronize(b));
        float ms; HC(hipEventElapsedTime(&ms, a, b)); if (ms/iters < best) best = ms/iters;
    }
    return best;
}

static std::vector<float> fetch(Ctx &c) {
    std::vector<__hip_bfloat16> h(c.qn); HC(hipMemcpy(h.data(), c.oh, c.qn*2, hipMemcpyDeviceToHost));
    std::vector<float> f(c.qn); for (size_t i = 0; i < c.qn; i++) f[i] = (float)h[i]; return f;
}
static double cosv(const std::vector<float> &a, const std::vector<float> &b, int nq, int pq, int H) {
    double ab = 0, aa = 0, bb = 0;
    for (int h = 0; h < H; h++) for (int r = 0; r < nq; r++) for (int d = 0; d < 128; d++) {
        size_t i = ((size_t)h*pq + r)*128 + d; ab += (double)a[i]*b[i]; aa += (double)a[i]*a[i]; bb += (double)b[i]*b[i]; }
    return ab/std::sqrt(aa*bb);
}

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 27090, H = 24;
    Ctx c; c.nq = N; c.pq = (N + 255)/256*256; c.nk = N; c.H = H;
    c.qgroups = (c.pq + 31)/32; c.kgroups = (N + 63)/64; c.qn = (size_t)c.pq*H*128; c.kn = (size_t)N*H*128;
    std::mt19937 g(1); std::normal_distribution<float> nd;
    std::vector<__hip_bfloat16> hq(c.qn), hk(c.kn), hv(c.kn);
    for (auto &x : hq) x = __float2bfloat16(nd(g)*1.5f); for (auto &x : hk) x = __float2bfloat16(nd(g)*1.5f + 0.3f); for (auto &x : hv) x = __float2bfloat16(nd(g));
    __hip_bfloat16 *q, *k, *v; HC(hipMalloc(&q, c.qn*2)); HC(hipMalloc(&k, c.kn*2)); HC(hipMalloc(&v, c.kn*2));
    HC(hipMemcpy(q, hq.data(), c.qn*2, hipMemcpyHostToDevice)); HC(hipMemcpy(k, hk.data(), c.kn*2, hipMemcpyHostToDevice)); HC(hipMemcpy(v, hv.data(), c.kn*2, hipMemcpyHostToDevice));
    size_t slack = (size_t)128*128*4;
    HC(hipMalloc(&c.q8, c.qn)); HC(hipMalloc(&c.k8, c.kn + slack)); HC(hipMalloc(&c.v8, c.kn + slack)); HC(hipMalloc(&c.oh, c.qn*2));
    HC(hipMemset(c.k8, 0, c.kn + slack)); HC(hipMemset(c.v8, 0, c.kn + slack));
    HC(hipMalloc(&c.qs, (size_t)H*c.qgroups*4)); HC(hipMalloc(&c.ks, (size_t)H*c.kgroups*4)); HC(hipMalloc(&c.vs, (size_t)H*128*4));
    std::vector<float> ones(H*128, 1.0f/448.f*4.f); HC(hipMemcpy(c.vs, ones.data(), H*128*4, hipMemcpyHostToDevice));
    quant_qk_int8_hnd_kernel<__hip_bfloat16,128><<<dim3(c.qgroups + c.kgroups, H), 256>>>(q, k, c.q8, c.k8, c.qs, c.ks, 1, H, H, c.pq, N, c.qgroups, c.kgroups);
    transpose_value_fp8_scaled_hnd_kernel<__hip_bfloat16><<<dim3((N+127)/128, 8, H), 256>>>(v, c.vs, c.v8, H, N, 128);
    HC(hipDeviceSynchronize());
    double fl = 4.0*N*(double)N*128*H;
    int it = N > 20000 ? 5 : 20;
    float t0 = run<64,128,2,false,false,0>(c, it); auto ref = fetch(c);
    printf("N=%d  default <BC64,BR128,QG2>        %7.2f ms  %6.1f TOPS\n", N, t0, fl/t0/1e9);
#define V(BC,BR,QG,SAME,INVL,SCO) { HC(hipMemset(c.oh, 0, c.qn*2)); float t = run<BC,BR,QG,SAME,INVL,SCO>(c, it); auto o = fetch(c); \
    printf("BC%3d BR%3d QG%d same%d invl%d sco%3d  %7.2f ms  %6.1f TOPS  cos %.6f\n", BC, BR, QG, SAME, INVL, SCO, t, fl/t/1e9, cosv(ref, o, N, c.pq, H)); }
    V(64,128,2,false,false,0)
    V(64,128,2,false,true,0)
    V(32,128,2,false,false,0)
    V(32,128,2,false,true,0)
    V(32,256,2,false,false,0)
    V(32,256,2,false,true,0)
    V(64,256,2,false,true,0)
    return 0;
}
