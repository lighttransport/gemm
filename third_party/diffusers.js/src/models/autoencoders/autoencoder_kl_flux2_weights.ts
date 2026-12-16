import { float16ToFloat32Lut, float32ToFloat16Bits } from "../../utils/dtypes/float.ts";

interface VaeF16ConvWeightOptions {
  weightF16: Uint16Array;
  inC: number;
  outC: number;
}

export function padF16ForWriteBuffer(values: Uint16Array): Uint16Array {
  if (values.byteLength % 4 === 0) return values;
  const out = new Uint16Array(values.length + 1);
  out.set(values);
  return out;
}

export function makeFusedUpsampleConvWeights({ weightF16, inC, outC }: VaeF16ConvWeightOptions): Uint16Array[] {
  const phaseWeights: Uint16Array[] = [];
  for (let phaseY = 0; phaseY < 2; ++phaseY) {
    const yKhSets = phaseY === 0 ? [[0], [1, 2]] : [[0, 1], [2]];
    for (let phaseX = 0; phaseX < 2; ++phaseX) {
      const xKwSets = phaseX === 0 ? [[0], [1, 2]] : [[0, 1], [2]];
      const source = float16ToFloat32Lut();
      const fused = new Uint16Array(outC * inC * 4);
      for (let oc = 0; oc < outC; ++oc) {
        for (let ic = 0; ic < inC; ++ic) {
          for (let ty = 0; ty < 2; ++ty) {
            for (let tx = 0; tx < 2; ++tx) {
              let sum = 0;
              for (const kh of yKhSets[ty]) {
                for (const kw of xKwSets[tx]) {
                  sum += source[weightF16[oc * inC * 9 + ic * 9 + kh * 3 + kw]];
                }
              }
              fused[oc * inC * 4 + ic * 4 + ty * 2 + tx] = float32ToFloat16Bits(sum);
            }
          }
        }
      }
      phaseWeights.push(fused);
    }
  }
  return phaseWeights;
}

export function makeTapIcConv3x3Weights({ weightF16, inC, outC }: VaeF16ConvWeightOptions): Uint16Array {
  const packed = new Uint16Array(outC * 9 * inC);
  for (let oc = 0; oc < outC; ++oc) {
    const ocBase = oc * inC * 9;
    for (let tap = 0; tap < 9; ++tap) {
      const dstBase = ocBase + tap * inC;
      for (let ic = 0; ic < inC; ++ic) {
        packed[dstBase + ic] = weightF16[ocBase + ic * 9 + tap];
      }
    }
  }
  return packed;
}
