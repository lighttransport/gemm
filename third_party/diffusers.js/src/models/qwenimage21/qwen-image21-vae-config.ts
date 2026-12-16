/** The single-frame Qwen-Image 2.1 VAE's exact safetensors inventory. */
export interface QwenImage21VaeConfig {
  /** Encoder width and input channels; only the encoder reads them. */
  base_dim?: number;
  in_channels?: number;
  decoder_base_dim: number;
  dim_mult: readonly number[];
  num_res_blocks: number;
  temperal_downsample: readonly boolean[];
  z_dim: number;
  out_channels: number;
  scale_factor_spatial: number;
  latents_mean: readonly number[];
  latents_std: readonly number[];
  is_residual: boolean;
}

export function qwenImage21VaeDecoderChannels(c: QwenImage21VaeConfig): number[] {
  if (!c.is_residual || c.dim_mult.length < 2 || c.temperal_downsample.length !== c.dim_mult.length - 1) {
    throw new Error("Unsupported Qwen-Image VAE decoder configuration");
  }
  return [c.decoder_base_dim * c.dim_mult.at(-1)!, ...c.dim_mult.toReversed().map((m) => m * c.decoder_base_dim)];
}

/** Record weight shapes for one VAE encoder or decoder in traversal order. */
export function vaeWeightInventory(convolutionRank: 2 | 3) {
  const shapes: Record<string, readonly number[]> = {};
  const defaultKernel = convolutionRank === 2 ? [3, 3] : [3, 3, 3];
  const pointwiseKernel = convolutionRank === 2 ? [1, 1] : [1, 1, 1];
  const conv = (name: string, from: number, to: number, kernel: readonly number[] = defaultKernel): void => {
    shapes[`${name}.weight`] = [to, from, ...kernel];
    shapes[`${name}.bias`] = [to];
  };
  const pointwise = (name: string, from: number, to: number) => conv(name, from, to, pointwiseKernel);
  const norm = (name: string, channels: number): void => { shapes[`${name}.gamma`] = [channels, 1, 1, 1]; };
  const resnet = (name: string, from: number, to: number): void => {
    norm(`${name}.norm1`, from);
    conv(`${name}.conv1`, from, to);
    norm(`${name}.norm2`, to);
    conv(`${name}.conv2`, to, to);
    if (from !== to) pointwise(`${name}.conv_shortcut`, from, to);
  };
  const midBlock = (name: string, channels: number): void => {
    resnet(`${name}.resnets.0`, channels, channels);
    // Mid-block attention is spatial even when the surrounding convolutions span time.
    const attention = `${name}.attentions.0`;
    shapes[`${attention}.norm.gamma`] = [channels, 1, 1];
    conv(`${attention}.to_qkv`, channels, 3 * channels, [1, 1]);
    conv(`${attention}.proj`, channels, channels, [1, 1]);
    resnet(`${name}.resnets.1`, channels, channels);
  };
  return { shapes, conv, pointwise, norm, resnet, midBlock };
}

export function qwenImage21VaeDecoderWeightShapes(c: QwenImage21VaeConfig): Record<string, readonly number[]> {
  const dims = qwenImage21VaeDecoderChannels(c);
  const { shapes, conv, pointwise, norm, resnet, midBlock } = vaeWeightInventory(2);
  pointwise("post_quant_conv", c.z_dim, c.z_dim);
  conv("decoder.conv_in", c.z_dim, dims[0]);
  midBlock("decoder.mid_block", dims[0]);
  for (let block = 0; block < c.dim_mult.length; ++block) {
    const from = dims[block], to = dims[block + 1], prefix = `decoder.up_blocks.${block}`;
    for (let i = 0; i < c.num_res_blocks + 1; ++i) resnet(`${prefix}.resnets.${i}`, i === 0 ? from : to, to);
    if (block < c.dim_mult.length - 1) conv(`${prefix}.upsampler.resample.1`, to, to);
  }
  norm("decoder.norm_out", dims.at(-1)!);
  conv("decoder.conv_out", dims.at(-1)!, c.out_channels);
  return shapes;
}

export function qwenImage21VaeEncoderChannels(c: QwenImage21VaeConfig): number[] {
  if (!c.is_residual || !c.base_dim || !c.in_channels || c.dim_mult.length < 2
    || c.temperal_downsample.length !== c.dim_mult.length - 1) {
    throw new Error("Unsupported Qwen-Image VAE encoder configuration");
  }
  return [c.base_dim, ...c.dim_mult.map((m) => m * c.base_dim!)];
}

export function qwenImage21VaeEncoderWeightShapes(c: QwenImage21VaeConfig): Record<string, readonly number[]> {
  const dims = qwenImage21VaeEncoderChannels(c);
  const { shapes, conv, pointwise, norm, resnet, midBlock } = vaeWeightInventory(2);
  const top = dims.at(-1)!;
  conv("encoder.conv_in", c.in_channels!, dims[0]);
  for (let block = 0; block < c.dim_mult.length; ++block) {
    const from = dims[block], to = dims[block + 1], prefix = `encoder.down_blocks.${block}`;
    for (let i = 0; i < c.num_res_blocks; ++i) resnet(`${prefix}.resnets.${i}`, i === 0 ? from : to, to);
    if (block < c.dim_mult.length - 1) conv(`${prefix}.downsampler.resample.1`, to, to);
  }
  midBlock("encoder.mid_block", top);
  norm("encoder.norm_out", top);
  conv("encoder.conv_out", top, 2 * c.z_dim);
  pointwise("quant_conv", 2 * c.z_dim, 2 * c.z_dim);
  return shapes;
}
