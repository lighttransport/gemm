// hipBLASLt INT8 / FP8 GEMM throughput on the LongCat DiT shapes (gfx1201).
// Y[M,N] = X[M,K] . W[N,K]^T with unit scales (the per-row / per-column W8A8 dequant is an epilogue).
//   hipcc -O3 -o bench_blaslt bench_blaslt.cpp -lhipblaslt && ./bench_blaslt
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define HC(e) do { hipError_t _e = (e); if (_e != hipSuccess) { printf("HIP %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); exit(1); } } while (0)
#define BC(e) do { hipblasStatus_t _e = (e); if (_e != HIPBLAS_STATUS_SUCCESS) { printf("BLT %s:%d %d\n", __FILE__, __LINE__, (int)_e); return -1.0; } } while (0)

static double run(hipblasLtHandle_t h, int M, int N, int K, hipDataType ab, hipDataType cd, hipblasComputeType_t ct,
                  hipDataType st, void *A, void *B, void *D, void *ws, size_t wsz, int *nalgo) {
    hipblasLtMatmulDesc_t desc; BC(hipblasLtMatmulDescCreate(&desc, ct, st));
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    BC(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    BC(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    hipblasLtMatrixLayout_t la, lb, lc;
    BC(hipblasLtMatrixLayoutCreate(&la, ab, K, N, K));   // W row-major [N,K] = col-major [K,N], op T
    BC(hipblasLtMatrixLayoutCreate(&lb, ab, K, M, K));   // X row-major [M,K] = col-major [K,M]
    BC(hipblasLtMatrixLayoutCreate(&lc, cd, N, M, N));   // Y row-major [M,N] = col-major [N,M]
    hipblasLtMatmulPreference_t pref; BC(hipblasLtMatmulPreferenceCreate(&pref));
    BC(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof wsz));
    hipblasLtMatmulHeuristicResult_t res[16]; int n = 0;
    BC(hipblasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 16, res, &n));
    *nalgo = n;
    if (!n) return -1.0;
    int one_i = 1, zero_i = 0; float one_f = 1.f, zero_f = 0.f;
    const void *alpha = st == HIP_R_32I ? (const void *)&one_i : (const void *)&one_f;
    const void *beta = st == HIP_R_32I ? (const void *)&zero_i : (const void *)&zero_f;
    double best = 1e30;
    hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
    for (int a = 0; a < n; a++) {
        if (hipblasLtMatmul(h, desc, alpha, A, la, B, lb, beta, D, lc, D, lc, &res[a].algo, ws, wsz, 0) != HIPBLAS_STATUS_SUCCESS) continue;
        HC(hipDeviceSynchronize());
        HC(hipEventRecord(e0));
        for (int it = 0; it < 10; it++) hipblasLtMatmul(h, desc, alpha, A, la, B, lb, beta, D, lc, D, lc, &res[a].algo, ws, wsz, 0);
        HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
        float ms; HC(hipEventElapsedTime(&ms, e0, e1));
        if (ms/10 < best) best = ms/10;
    }
    hipblasLtMatmulPreferenceDestroy(pref); hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb);
    hipblasLtMatrixLayoutDestroy(lc); hipblasLtMatmulDescDestroy(desc);
    return best;
}

int main() {
    hipblasLtHandle_t h; if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS) { printf("hipblasLtCreate failed\n"); return 1; }
    struct { int M, N, K; const char *name; } sh[] = {
        {9030, 3072, 3072, "single q/k/v"}, {9030, 12288, 3072, "single proj_mlp"}, {9030, 3072, 15360, "single proj_out"},
        {8192, 12288, 3072, "img ff0"}, {8192, 3072, 12288, "img ff2"}, {838, 3072, 3072, "txt qkv"}, {27090, 3072, 3072, "align qkv"}};
    size_t maxe = (size_t)27090*15360;
    void *A, *B, *D, *ws; size_t wsz = 64 << 20;
    HC(hipMalloc(&A, (size_t)12288*15360)); HC(hipMalloc(&B, maxe)); HC(hipMalloc(&D, (size_t)27090*12288*4)); HC(hipMalloc(&ws, wsz));
    HC(hipMemset(A, 1, (size_t)12288*15360)); HC(hipMemset(B, 1, maxe));
    for (auto &s : sh) {
        int na = 0, nb = 0;
        double ti = run(h, s.M, s.N, s.K, HIP_R_8I, HIP_R_32I, HIPBLAS_COMPUTE_32I, HIP_R_32I, A, B, D, ws, wsz, &na);
        double tf = run(h, s.M, s.N, s.K, HIP_R_8F_E4M3, HIP_R_32F, HIPBLAS_COMPUTE_32F, HIP_R_32F, A, B, D, ws, wsz, &nb);
        double fl = 2.0*s.M*s.N*s.K;
        printf("%-16s M=%5d N=%5d K=%5d  int8: %s%7.3f ms %6.1f TOPS (%d algos)  fp8: %7.3f ms %6.1f TFLOPS (%d algos)\n", s.name, s.M, s.N, s.K,
               ti < 0 ? "n/a " : "", ti, ti > 0 ? fl/ti/1e9 : 0, na, tf, tf > 0 ? fl/tf/1e9 : 0, nb);
    }
    return 0;
}
