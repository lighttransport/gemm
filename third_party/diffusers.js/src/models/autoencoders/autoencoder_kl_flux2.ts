import type { ResourceReadOptions, ResourceRoot } from "../../utils/model-io/resource-root-io.ts";
import { ComponentBase, readJson, resolveComponentSnapshot, tokenFetch, type FromPretrainedOptions } from "../../loaders/hub.ts";

export interface AutoencoderKLFlux2Config {
  latent_channels: number;
  /** FLUX.2's latent batch norm; FLUX.1's autoencoder has none. */
  batch_norm_eps?: number;
  block_out_channels: number[];
  layers_per_block: number;
}

/** The image autoencoder shared by FLUX.2, FLUX.3 and Ideogram 4.6. */
export class AutoencoderKLFlux2 extends ComponentBase<AutoencoderKLFlux2Config,
  { readonly root: ResourceRoot; readonly fetch?: ResourceReadOptions["fetch"] }> {
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "vae", revision, token }: FromPretrainedOptions & { token?: string } = {}): Promise<AutoencoderKLFlux2> {
    const root = await resolveComponentSnapshot("AutoencoderKLFlux2", pretrained_model_name_or_path, subfolder, "vae", { revision });
    return AutoencoderKLFlux2.read(root, readJson, tokenFetch(token));
  }

  static async read(root: ResourceRoot, read: typeof readJson, fetch?: ResourceReadOptions["fetch"]): Promise<AutoencoderKLFlux2> {
    return new AutoencoderKLFlux2(await read<AutoencoderKLFlux2Config>(root, "vae/config.json", undefined, fetch), { root, fetch });
  }
}
