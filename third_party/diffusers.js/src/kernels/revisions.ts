// Immutable Hub revisions for the kernel contracts used by these pipelines.
export interface PinnedKernelContracts {
  "ai.onnx.Add": { inputs: { a: "required"; b: "required" }; outputs: { c: "required" }; attrs: {}; args: {} };
  "ai.onnx.Attention": { inputs: { q: "required"; k: "required"; v: "required"; attn_mask: "optional"; past_key: "optional"; past_value: "optional" }; outputs: { y: "required"; present_key: "optional"; present_value: "optional" }; attrs: { is_causal?: 0 | 1; qk_matmul_output_mode?: 0; softcap?: number; scale?: number; q_num_heads?: number; kv_num_heads?: number; softmax_precision?: 1 }; args: {} };
  "ai.onnx.Cast": { inputs: { input: "required" }; outputs: { output: "required" }; attrs: { to: number }; args: {} };
  "ai.onnx.Clip": { inputs: { input: "required"; min: "optional"; max: "optional" }; outputs: { output: "required" }; attrs: {}; args: {} };
  "ai.onnx.Concat": { inputs: { inputs: "list" }; outputs: { concat_result: "required" }; attrs: { axis: number }; args: {} };
  "ai.onnx.Conv": { inputs: { x: "required"; w: "required"; b: "optional" }; outputs: { y: "required" }; attrs: { auto_pad?: "NOTSET" | "SAME_UPPER" | "SAME_LOWER" | "VALID"; group?: number; dilations?: readonly number[]; kernel_shape?: readonly number[]; pads?: readonly number[]; strides?: readonly number[] }; args: {} };
  "ai.onnx.ConvTranspose": { inputs: { x: "required"; w: "required"; b: "optional" }; outputs: { y: "required" }; attrs: { auto_pad?: "NOTSET" | "SAME_UPPER" | "SAME_LOWER" | "VALID"; group?: number; dilations?: readonly number[]; kernel_shape?: readonly number[]; output_padding?: readonly number[]; output_shape?: readonly number[]; pads?: readonly number[]; strides?: readonly number[] }; args: {} };
  "ai.onnx.DepthToSpace": { inputs: { input: "required" }; outputs: { output: "required" }; attrs: { mode?: "DCR" | "CRD"; blocksize: number }; args: {} };
  "ai.onnx.Div": { inputs: { a: "required"; b: "required" }; outputs: { c: "required" }; attrs: {}; args: {} };
  "ai.onnx.Gather": { inputs: { data: "required"; indices: "required" }; outputs: { output: "required" }; attrs: { axis?: number }; args: {} };
  "ai.onnx.Gelu": { inputs: { x: "required" }; outputs: { y: "required" }; attrs: { approximate?: "none" | "tanh" }; args: {} };
  "ai.onnx.Gemm": { inputs: { a: "required"; b: "required"; c: "optional" }; outputs: { y: "required" }; attrs: { alpha?: number; beta?: number; transA?: 0 | 1; transB?: 0 | 1 }; args: {} };
  "ai.onnx.Identity": { inputs: { input: "required" }; outputs: { output: "required" }; attrs: {}; args: {} };
  "ai.onnx.LayerNormalization": { inputs: { x: "required"; scale: "required"; b: "optional" }; outputs: { y: "required"; mean: "optional"; invStdDev: "optional" }; attrs: { axis?: number; epsilon?: number; stash_type?: 1 }; args: {} };
  "ai.onnx.Mul": { inputs: { a: "required"; b: "required" }; outputs: { c: "required" }; attrs: {}; args: {} };
  "ai.onnx.ReduceL1": { inputs: { data: "required" }; outputs: { reduced: "required" }; attrs: { keepdims?: 0 | 1; noop_with_empty_axes?: 0 | 1; axes?: readonly number[] }; args: {} };
  "ai.onnx.ReduceL2": { inputs: { data: "required" }; outputs: { reduced: "required" }; attrs: { keepdims?: 0 | 1; noop_with_empty_axes?: 0 | 1; axes?: readonly number[] }; args: {} };
  "ai.onnx.ReduceMean": { inputs: { data: "required" }; outputs: { reduced: "required" }; attrs: { keepdims?: 0 | 1; noop_with_empty_axes?: 0 | 1; axes?: readonly number[] }; args: {} };
  "ai.onnx.Relu": { inputs: { x: "required" }; outputs: { y: "required" }; attrs: {}; args: {} };
  "ai.onnx.Resize": { inputs: { x: "required" }; outputs: { y: "required" }; attrs: { mode?: "nearest" | "linear" | "cubic"; coordinate_transformation_mode?: "half_pixel" | "half_pixel_symmetric" | "pytorch_half_pixel" | "align_corners" | "asymmetric" | "tf_crop_and_resize"; nearest_mode?: "round_prefer_floor" | "round_prefer_ceil" | "floor" | "ceil"; cubic_coeff_a?: number; roi?: readonly number[]; scales?: readonly number[]; extrapolation_value?: number; antialias?: 0 | 1; exclude_outside?: 0 | 1; keep_aspect_ratio_policy?: "stretch"; axes?: readonly number[] }; args: {} };
  "ai.onnx.Slice": { inputs: { data: "required"; starts: "required"; ends: "required"; axes: "optional"; steps: "optional" }; outputs: { output: "required" }; attrs: {}; args: {} };
  "ai.onnx.SpaceToDepth": { inputs: { input: "required" }; outputs: { output: "required" }; attrs: { blocksize: number }; args: {} };
  "ai.onnx.Sub": { inputs: { a: "required"; b: "required" }; outputs: { c: "required" }; attrs: {}; args: {} };
  "ai.onnx.Swish": { inputs: { x: "required" }; outputs: { y: "required" }; attrs: { alpha?: number }; args: {} };
  "ai.onnx.Tanh": { inputs: { input: "required" }; outputs: { output: "required" }; attrs: {}; args: {} };
  "ai.onnx.Transpose": { inputs: { data: "required" }; outputs: { transposed: "required" }; attrs: { perm?: readonly number[] }; args: {} };
  "co.huggingface.GatedMlpActivation": { inputs: { xT: "optional"; gateT: "optional"; upT: "optional"; geluLutT: "optional" }; outputs: { yT: "required" }; attrs: {}; args: { rows: number; mlpInner: number; srcStride?: number; srcStart?: number; dstStride?: number; dstStart?: number; activation?: "silu" | "fast_silu" | "gelu_tanh"; split?: "chunk" | "interleaved"; clampLimit?: number; alpha?: number; upBias?: number; gateScale?: number } };
  "co.huggingface.RMSNorm": { inputs: { xT: "required"; wT: "optional" }; outputs: { yT: "required" }; attrs: {}; args: { rows: number; dim: number; eps?: number; weightBaseOffset?: number; weightOffset?: number; castBeforeScale?: boolean; exact?: number } };
  "co.huggingface.RopeApply": { inputs: { xT: "required"; cosT: "required"; sinT: "required" }; outputs: { xT: "required" }; attrs: {}; args: { seq: number; heads: number; headDim: number; rotaryDim?: number; layout?: "half" | "interleaved"; exact?: number } };
  "com.microsoft.BiasAdd": { inputs: { X: "required"; bias: "required"; skip: "required" }; outputs: { Y: "required" }; attrs: {}; args: {} };
  "com.microsoft.GroupNorm": { inputs: { X: "required"; gamma: "required"; beta: "required" }; outputs: { Y: "required" }; attrs: { activation: 0 | 1; groups: number; channels_last?: number; epsilon?: number }; args: {} };
  "com.microsoft.MatMulBnb4": { inputs: { aT: "required"; bT: "required"; absmaxT: "required" }; outputs: { yT: "required" }; attrs: { training_mode?: 0; transB?: 1; K: number; N: number; block_size: number; quant_type: 0 | 1 }; args: {} };
  "com.xenova.AffineDequantize": { inputs: { bitsT: "required"; scalesT: "required" }; outputs: { outT: "required" }; attrs: {}; args: { inFeatures: number; outFeatures: number; bits: number; groupSize: number; outputLayout?: "out-k" | "k-out"; scaleBiasDtype?: "float32" | "float16" | "bfloat16"; scaleBiasLayout?: "out-group" | "group-out"; assumeTernaryBias?: boolean } };
  "com.xenova.AffineEmbedding": { inputs: { idsT: "required"; bitsT: "required"; scalesT: "required" }; outputs: { yT: "required" }; attrs: {}; args: { seq: number; hidden: number; vocab: number; bits: number; groupSize: number } };
  "com.xenova.AffineMatMul": { inputs: { aT: "required"; bitsT: "optional"; bitsLoT: "optional"; bitsHiT: "optional"; scalesT: "required" }; outputs: { outT: "required" }; attrs: {}; args: { M: number; inFeatures: number; outFeatures: number; bits: number; groupSize: number; useF16?: boolean; allowSubgroupMatrix?: boolean; assumeTernaryBias?: boolean; assumeBiasNegHalfScale?: boolean; scaleOnly?: boolean; useBinaryLut4?: boolean; xieluEpilogue?: boolean; scaleBiasDtype?: "float32" | "float16" | "bfloat16"; scaleBiasLayout?: "out-group" | "group-out"; accumulatorDtype?: "float32" | "float16"; strategy?: "generic" | "latency"; aRowOffset?: number; outOffset?: number; ap?: number; an?: number; beta?: number; eps?: number } };
  "com.xenova.Attention": { inputs: { qT: "optional"; kT: "required"; vT: "required"; keyLimitT: "optional"; maskKT: "optional"; posT: "optional"; thetaT: "optional"; qPartT: "optional"; qbT: "optional"; relKT: "optional"; relVT: "optional"; maskT: "optional" }; outputs: { outT: "required" }; attrs: {}; args: { seq?: number; qHeads?: number; kvHeads?: number; headDim: number; qTile?: number; kTile?: number; scale?: number; causal?: boolean; keyLimit?: number; keySeq?: number; useSubgroups?: boolean; useHalfQk?: boolean; batch?: number; seqQ?: number; seqKv?: number; heads?: number; splitKIn?: number; window?: number } };
  "com.xenova.Axpy": { inputs: { xT: "required"; yT: "required"; gateT: "optional" }; outputs: { xT: "required" }; attrs: {}; args: { count: number; alpha?: number; rowLength?: number; gateLayout?: "row" | "column"; gateOffset?: number } };
  "com.xenova.ChannelL2NormScale": { inputs: { xT: "required"; l2T: "required"; gammaT: "required" }; outputs: { yT: "required" }; attrs: {}; args: { eps: number; channelScale: number; applySilu: boolean } };
  "com.xenova.Conv2d": { inputs: { inputT: "required"; weightT: "required"; biasT: "optional"; residualT: "optional" }; outputs: { outputT: "required" }; attrs: {}; args: { inC: number; outC: number; H: number; W: number; kH?: number; kW?: number; pad?: number; outTile?: number; icTile?: number; k?: number; tileM?: number; tileN?: number; weightLayout?: "ic-tap" | "tap-ic"; mTile?: number; nTile?: number; rowPerThread?: number; kTile?: number } };
  "com.xenova.DenseMatMul": { inputs: { aT: "required"; wT: "required" }; outputs: { outT: "required" }; attrs: {}; args: { kind: "matmul" | "dual" | "swiglu"; M: number; inFeatures: number; outFeatures?: number; innerFeatures?: number; mTile: number; nTile: number; rowPerThread: number; kTile: number; accumDtype: "float16" | "float32" } };
  "com.xenova.DupUp3DShortcut": { inputs: { xT: "required"; residualT: "required" }; outputs: { residualT: "required" }; attrs: {}; args: { temporalFactor: number } };
  "com.xenova.FloatWiden": { inputs: { bitsT: "required" }; outputs: { yT: "required" }; attrs: {}; args: { count: number } };
  "com.xenova.FlowMatchEulerStep": { inputs: { sampleT: "required"; velocityT: "required"; conditionalT: "optional"; scaleT: "optional"; sigmasT: "required" }; outputs: { sampleT: "required" }; attrs: {}; args: {} };
  "com.xenova.GgufBlockPack": { inputs: { src: "required"; grid: "optional" }; outputs: { out_bits: "required"; out_scales: "required" }; attrs: {}; args: { format: "q4_k_to_q4knc" | "q5_k_to_q5k" | "q6_k_to_q6k" | "q3_k_to_q3k" | "q2_k_to_q2k" | "iq2_xxs_to_lut" | "iq2_xs_to_lut" | "iq2_s_to_lut" | "iq3_xxs_to_lut" | "iq3_s_to_lut" | "iq4_nl_to_lut" | "iq4_xs_to_lut" | "mxfp4_to_lut" | "nvfp4_to_lut" | "iq1_s_to_lut" | "iq1_m_to_lut" | "q8_0_to_q8" | "q8_1_to_q8" | "q8_k_to_q8" | "q4_0_to_q4" | "iq4_xs_to_q8" | "iq4_nl_to_q8" | "q5_0_to_q8" | "q5_1_to_q8"; numBlocks: number; blockOffset: number } };
  "com.xenova.GgufLinear": { inputs: { aT: "required"; weightsT: "optional"; bitsT: "optional"; scalesT: "optional"; realLenT: "optional"; yT: "optional"; gridT: "optional"; bT: "optional"; rT: "optional"; mT: "optional" }; outputs: { yT: "required"; partialsT: "optional" }; attrs: {}; args: { M: number; inFeatures: number; outFeatures: number; weightOffset?: number; blockOffset?: number; outStride?: number; outputPlaneWidth?: number; dstColStart?: number; format?: "q4_0" | "q4_k" | "q4_k_native_compact" | "q8_0" | "iq" | "lut32" | "lut16" | "lut32_compact" | "lut16_compact" | "q5_0" | "q5_1" | "q2_k" | "q3_k" | "q6_k" | "q5_k" | "q1_0" | "lut2_32" | "lut2_16" | "bf16" | "f16"; iqRaw?: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8; lut?: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9; exact?: number; activationQuant?: "int8" | "q8_1"; kSplits?: number; denseTailStart?: number; activation?: "none" | "tanh" | "erf" } };
  "com.xenova.ImageResampleNormalize": { inputs: { srcT: "required"; winXT: "required"; wgtXT: "required"; winYT: "required"; wgtYT: "required"; levelsT: "optional" }; outputs: { outT: "required"; rgbaT: "optional" }; attrs: {}; args: { outW: number; outH: number; srcH: number; rowU32: number; maxTapsX: number; maxTapsY: number; meanR: number; meanG: number; meanB: number; stdR: number; stdG: number; stdB: number; srcW: number; shiftX: number; shiftY: number; patchSize?: number; mergeSize?: number } };
  "com.xenova.LayerNormModulate": { inputs: { xT: "required"; shiftBufT: "required"; scaleBufT: "required" }; outputs: { yT: "required" }; attrs: {}; args: { rows: number; dim: number; eps: number; shiftOffset?: number; scaleOffset?: number } };
  "com.xenova.Linear": { inputs: { xT: "required"; wT: "required"; bT: "required"; rT: "optional"; outputScaleT: "optional"; maskT: "optional"; vecT: "optional"; lnScaleT: "optional"; lnBiasT: "optional" }; outputs: { yT: "required" }; attrs: {}; args: { M: number; inFeatures: number; outFeatures: number; outputGroups?: number; inputGroups?: number; gelu: 0 | 1; splitK?: number; eps?: number } };
  "com.xenova.PackAffineScaleBias": { inputs: { lut: "required"; scalesT: "required"; biasesT: "optional" }; outputs: { packed: "required" }; attrs: {}; args: { rows: number; groups: number; totalRows?: number; rowOffset?: number; groupMajor?: boolean } };
  "com.xenova.PackImagePixels": { inputs: { imageT: "required" }; outputs: { outT: "required" }; attrs: {}; args: { unitRange?: boolean } };
  "com.xenova.PackNormalizedLatents": { inputs: { planarT: "required"; statsT: "optional" }; outputs: { outT: "required" }; attrs: {}; args: {} };
  "com.xenova.PackTransposedWeight": { inputs: { lut: "required"; src: "required" }; outputs: { dst: "required" }; attrs: {}; args: { rows: number; cols: number } };
  "com.xenova.PackUpsampleConvWeights": { inputs: { lut: "required"; src: "required" }; outputs: { dst: "required" }; attrs: {}; args: { inC: number; outC: number; phaseY: number; phaseX: number } };
  "com.xenova.PackWinogradConvWeights": { inputs: { weightT: "required"; lut: "optional" }; outputs: { packedT: "required" }; attrs: {}; args: { inC: number; outC: number } };
  "com.xenova.RMSNormRopeColumns": { inputs: { srcT: "required"; wT: "required"; cosT: "required"; sinT: "required" }; outputs: { yT: "required" }; attrs: {}; args: { seq: number; heads: number; headDim: number; srcStride: number; srcStart: number; dstRowOffset?: number; eps: number } };
  "com.xenova.RowGroupGatedAdd": { inputs: { residualT: "required"; updateT: "required"; leadingGateT: "required"; trailingGateT: "required" }; outputs: { residualT: "required" }; attrs: {}; args: { leadingRows: number } };
  "com.xenova.RowGroupScale": { inputs: { xT: "required"; scaleT: "required" }; outputs: { xT: "required" }; attrs: {}; args: { leadingRows: number; leadingScaleOffset: number; trailingScaleOffset: number } };
  "com.xenova.RowSoftmaxInPlace": { inputs: { xT: "required" }; outputs: { xT: "required" }; attrs: {}; args: { scale?: number } };
  "com.xenova.SiLUMul": { inputs: { gateT: "required"; upT: "required" }; outputs: { gateT: "required" }; attrs: {}; args: {} };
  "com.xenova.Snake": { inputs: { x: "required"; alpha: "required"; inv_beta: "required" }; outputs: { y: "required" }; attrs: {}; args: {} };
  "com.xenova.StridedCopy": { inputs: { srcT: "required" }; outputs: { dstT: "required" }; attrs: {}; args: { rows: number; srcStride: number; srcStart?: number; dstStride: number; dstStart?: number; copyCols: number } };
  "com.xenova.UnpackAffineLatents": { inputs: { packedT: "required"; affineT: "optional" }; outputs: { outT: "required" }; attrs: {}; args: {} };
  "com.xenova.UnpatchifyLatents": { inputs: { packedT: "required"; meanT: "required"; stdT: "required" }; outputs: { outT: "required" }; attrs: {}; args: { latentC: number; latentH: number; latentW: number } };
  "com.xenova.UpsampleConv2dPhase": { inputs: { inputT: "required"; weightT: "required"; biasT: "optional" }; outputs: { outputT: "required" }; attrs: {}; args: { inC: number; outC: number; H: number; W: number; phaseY: number; phaseX: number; outTile?: number; icTile?: number; tileN?: number; fusedWeights?: boolean; mTile?: number; nTile?: number; rowPerThread?: number; kTile?: number } };
}
export const kernelRevisions = {
  "ai.onnx.Add": "5bc559b14fd615111978b4ef3066764a44e1ecc5",
  "ai.onnx.Attention": "08533cdaf5e4e72872383495a8c2b917709af339",
  "ai.onnx.Cast": "f0cae7a839b66922fbdb386d2d1fe6015e9188e4",
  "ai.onnx.Clip": "84cb9efa332763212102d4671806d545e87f7133",
  "ai.onnx.Concat": "ef232c981b7eff95a168c8a30d223df3aee453a0",
  "ai.onnx.Conv": "d15e9acdcaf0e096447143c85bcb9d349d149b1c",
  "ai.onnx.ConvTranspose": "ca49b95fb0bbd4c720f075a236ab61b1b5ec6971",
  "ai.onnx.DepthToSpace": "c14bdf9dfb5cace611b5238c23882f19b234e4ba",
  "ai.onnx.Div": "5b3828f056dda0fc5a5e30fb05440faac1c3640e",
  "ai.onnx.Gather": "5e980f113157b457ab227cf1c0c4cb3ad167b3a7",
  "ai.onnx.Gelu": "e1a4bb31f9e054dec0af7f421a0e1c517d791ba3",
  "ai.onnx.Gemm": "43f9b015cb86642b5ff9941a5b03ff1fff496f31",
  "ai.onnx.Identity": "d012cbd67bb2eb93ec678f20ef3bde1c696e4987",
  "ai.onnx.LayerNormalization": "b5ef1d2fdea125afd8ed86783a1907de162d16ab",
  "ai.onnx.Mul": "9989435fcfb79e394e3ccfac6bf3d139eb790779",
  "ai.onnx.ReduceL1": "f86bd9b7be525302c9bc615b524a05604663e3c6",
  "ai.onnx.ReduceL2": "0f6d95265d894cae5797a1b275fe7e9a52d9316d",
  "ai.onnx.ReduceMean": "0899f95720234223f155d5f15767c4d69199682f",
  "ai.onnx.Relu": "fae2fe669e5e043468e0d94b994bd390334dc012",
  "ai.onnx.Resize": "6cd33fe54e8e49308ac7ad043d880a0acf92e31f",
  "ai.onnx.Slice": "8fcf4d1b76053301857270aae54ceb582c594d76",
  "ai.onnx.SpaceToDepth": "4b4f0560fe24ef0c6d691f742fd9d2d743ba049c",
  "ai.onnx.Sub": "c7cab0ee60499e07c0b328efbc36f621c7edf45b",
  "ai.onnx.Swish": "74f7e81b6fc1ead7f15f3bb1319ecd6c66e285ad",
  "ai.onnx.Tanh": "0bbbda87086b91dd4746c55354780abec84834c5",
  "ai.onnx.Transpose": "499e317bf42b0b1a93bea4c5a07823c0fb359dfc",
  "co.huggingface.GatedMlpActivation": "69f2d2f67e34b52e8ec3fc11f33b67370720ccf9",
  "co.huggingface.RMSNorm": "259906b9c8f6db95d3e153688d975034ab8a7ed2",
  "co.huggingface.RopeApply": "43ba1c07bb91cf8fff090ffcfc7a98cefa3b44d3",
  "com.microsoft.BiasAdd": "523fd09cabb392d99c4b2e7ad169e6157ce95203",
  "com.microsoft.GroupNorm": "4b0d8c187cb5818d25533f1ddfeb3ba474fa9949",
  "com.microsoft.MatMulBnb4": "5c986a6874d7c9d2d676036784c0af3630ea13d6",
  "com.xenova.AffineDequantize": "ff035c91f531578c954bde4a4d8eb1c09a952712",
  "com.xenova.AffineEmbedding": "96091b6b86b36ce6737ba5ad8e8a9ea10bc9b9ee",
  "com.xenova.AffineMatMul": "6c692644f039b7971fb1c546b99650df42b18973",
  "com.xenova.Attention": "69e1d12e06c812ab3fe5e227fb277eb55755da63",
  "com.xenova.Axpy": "0f6debb15cb6c54de5c8b549e0d1504005d4770a",
  "com.xenova.ChannelL2NormScale": "3dd4fadd3fe4f73a378a36eaefb3663b3a550bee",
  "com.xenova.Conv2d": "1a9104e06850e4af1e15a0810aa19be1eb544866",
  "com.xenova.DenseMatMul": "d1d7b78726444953b66e5de8121ba12d978fdb6d",
  "com.xenova.DupUp3DShortcut": "fa97b88996bb4d9018558db411e70fd6e14261c6",
  "com.xenova.FloatWiden": "f19887a6077905f9c469acc10d94e0ffeba78cbc",
  "com.xenova.FlowMatchEulerStep": "1561803f51f68f131e308d327171dfb32bd684e2",
  "com.xenova.GgufBlockPack": "a5fa5cac343c1004ee85f60db696e2cbaa7c8f38",
  "com.xenova.GgufLinear": "9db6580557bbd8649a10764e0c09c2a147ed4a27",
  "com.xenova.ImageResampleNormalize": "960c97d8ccce59ea800760f74284e3ee343587ed",
  "com.xenova.LayerNormModulate": "cca44b8a89b5c5ace01bef69c5cb22c5a27180db",
  "com.xenova.Linear": "181a037286b262d0a4f83c1c3023b82a2eb95c2d",
  "com.xenova.PackAffineScaleBias": "d80fb78e8bb527a1404d6a335c2249d41e5a2c13",
  "com.xenova.PackImagePixels": "809e24b7cd7d26599eedb1cc2ce74a5b1f9ff149",
  "com.xenova.PackNormalizedLatents": "2e2237aa7b7bf969d58c6567235842815b0dd74c",
  "com.xenova.PackTransposedWeight": "0c6c7fd0e857126d9c0345ee87b625c5ba4cb903",
  "com.xenova.PackUpsampleConvWeights": "a8970c2c613ea8428a0acf91fc8f47bb09e0e879",
  "com.xenova.PackWinogradConvWeights": "ce63ec91bb9af22bc6cc2a525c4d5f64d0a220fc",
  "com.xenova.RMSNormRopeColumns": "442a74c3cb7a79c311d9e1f3ca4805ced45d8528",
  "com.xenova.RowGroupGatedAdd": "d5c3d79447831be58b0c8b44c8077c5f02de80f1",
  "com.xenova.RowGroupScale": "656d7bce538393ac135e435b17e25735015c7772",
  "com.xenova.RowSoftmaxInPlace": "6d5986b9dfa675815e95b36b29fba78b8a1c5b7d",
  "com.xenova.SiLUMul": "15bbbf0b1481d666d2c01a37bf3756b23d0b276d",
  "com.xenova.Snake": "c655f9539010586cb26e4dbaebf7145bd282c4d4",
  "com.xenova.StridedCopy": "0898864b588e9478e2696be8943b0156ecd7d013",
  "com.xenova.UnpackAffineLatents": "142ba315521393a7528e7aa4dd1066f8cb447071",
  "com.xenova.UnpatchifyLatents": "8652c790ff04a9915703bd37dc50b40d1537c251",
  "com.xenova.UpsampleConv2dPhase": "a28e0a79135042f5a03e73b707238502c322a497",
} as const satisfies Record<keyof PinnedKernelContracts, string>;
