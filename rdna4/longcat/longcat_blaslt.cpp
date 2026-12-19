// longcat_blaslt.cpp - hipBLASLt INT8 GEMM plugin for the native LongCat runner (dlopened by hip_longcat_runner.c).
//
// D[M,N] (int32) = X[M,K] (int8) . W[N,K]^T (int8), unit scales. The runner applies the W8A8 dequant
// (x_scale[m] * w_scale[n] + bias[n]) in its own epilogue. Integer accumulation is exact, so every hipBLASLt
// algorithm returns the same bits. Per (M,N,K) the plugin times the heuristic's top candidates once and keeps
// the fastest.
//
// The runner and this plugin must share one HIP runtime instance: load libamdhip64 from the same directory
// (ROCEW_ROCM_LIB). The runner checks with lcb_runtime_path().
//   hipcc -O3 --offload-arch=gfx1201 -shared -fPIC -o libhip_longcat_blaslt.so longcat_blaslt.cpp -lhipblaslt
// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

namespace {
struct Plan {
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatmulAlgo_t algo;
    size_t ws;
};
hipblasLtHandle_t g_h = nullptr;
void *g_ws = nullptr;
size_t g_wsz = 64u << 20;
std::map<std::tuple<int, int, int>, Plan> g_plans;
std::mutex g_mu;
int g_verbose = -1;

int make_plan(int M, int N, int K, Plan &p, int32_t *D, const int8_t *W, const int8_t *X, hipStream_t s) {
    if (hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32I, HIP_R_32I) != HIPBLAS_STATUS_SUCCESS) return -1;
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
    hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
    hipblasLtMatrixLayoutCreate(&p.la, HIP_R_8I, K, N, K);
    hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_8I, K, M, K);
    hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_32I, N, M, N);
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_wsz, sizeof g_wsz);
    hipblasLtMatmulHeuristicResult_t res[8]; int n = 0;
    hipblasLtMatmulAlgoGetHeuristic(g_h, p.desc, p.la, p.lb, p.lc, p.lc, pref, 8, res, &n);
    hipblasLtMatmulPreferenceDestroy(pref);
    if (n <= 0) return -1;
    int one = 1, zero = 0; float best = 1e30f; int bi = -1;
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    for (int a = 0; a < n; a++) {
        if (hipblasLtMatmul(g_h, p.desc, &one, W, p.la, X, p.lb, &zero, D, p.lc, D, p.lc, &res[a].algo, g_ws, g_wsz, s)
            != HIPBLAS_STATUS_SUCCESS) continue;
        hipEventRecord(e0, s);
        for (int it = 0; it < 3; it++)
            hipblasLtMatmul(g_h, p.desc, &one, W, p.la, X, p.lb, &zero, D, p.lc, D, p.lc, &res[a].algo, g_ws, g_wsz, s);
        hipEventRecord(e1, s); hipEventSynchronize(e1);
        float ms = 0; hipEventElapsedTime(&ms, e0, e1);
        if (ms < best) { best = ms; bi = a; }
    }
    hipEventDestroy(e0); hipEventDestroy(e1);
    if (bi < 0) return -1;
    p.algo = res[bi].algo; p.ws = res[bi].workspaceSize;
    if (g_verbose) fprintf(stderr, "longcat_blaslt: M=%d N=%d K=%d -> algo %d/%d %.3f ms (%.1f TOPS)\n", M, N, K, bi, n,
                           best/3, 2.0*M*N*K/(best/3)/1e9);
    return 0;
}
}  // namespace

extern "C" const char *lcb_runtime_path(void) {
    Dl_info info;
    if (dladdr((void *)(hipError_t (*)(int *))&hipGetDevice, &info) && info.dli_fname) return info.dli_fname;
    return "";
}

extern "C" int lcb_gemm_i8(int32_t *D, const int8_t *W, const int8_t *X, int M, int N, int K, void *stream) {
    std::lock_guard<std::mutex> lk(g_mu);
    hipStream_t s = (hipStream_t)stream;
    if (!g_h) {
        if (g_verbose < 0) g_verbose = getenv("LONGCAT_BLASLT_VERBOSE") != nullptr;
        if (hipblasLtCreate(&g_h) != HIPBLAS_STATUS_SUCCESS) return -1;
        if (hipMalloc(&g_ws, g_wsz) != hipSuccess) return -1;
    }
    auto key = std::make_tuple(M, N, K);
    auto it = g_plans.find(key);
    if (it == g_plans.end()) {
        Plan p{};
        if (make_plan(M, N, K, p, D, W, X, s)) return -1;
        it = g_plans.emplace(key, p).first;
    }
    Plan &p = it->second;
    int one = 1, zero = 0;
    return hipblasLtMatmul(g_h, p.desc, &one, W, p.la, X, p.lb, &zero, D, p.lc, D, p.lc, &p.algo, g_ws, g_wsz, s)
           == HIPBLAS_STATUS_SUCCESS ? 0 : -1;
}
