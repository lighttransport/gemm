/** A pipeline's loaded LoRA adapters and which of them are active, under the rules of Diffusers'
 *  `load_lora_weights`, `set_adapters`, `delete_adapters`, `unload_lora_weights` and `enable_lora`/`disable_lora`. */
export class LoraAdapters<Adapter> {
  readonly #loaded = new Map<string, Adapter>();
  #active: { name: string; weight: number }[] = [];
  enabled = true;

  /** The active adapters with their weights, in order; empty while `enabled` is false. */
  get active(): readonly { adapter: Adapter; weight: number }[] {
    if (!this.enabled) return [];
    return this.#active.map(({ name, weight }) => ({ adapter: this.#loaded.get(name)!, weight }));
  }

  /** The active adapters' names and weights, whether or not `enabled`. */
  get activeEntries(): readonly { readonly name: string; readonly weight: number }[] {
    return this.#active;
  }

  /** Every loaded adapter name, in load order. */
  get allNames(): string[] {
    return [...this.#loaded.keys()];
  }

  /** `load_lora_weights`: the adapter, named `name` or `default_<n>`, becomes the only active one, at weight 1. */
  async load(name: string | undefined, read: () => Promise<Adapter>): Promise<void> {
    name ??= `default_${this.#loaded.size}`;
    if (this.#loaded.has(name)) throw new Error(`Adapter with name ${name} already exists. Please use a different name.`);
    this.#loaded.set(name, await read());
    this.#active = [{ name, weight: 1 }];
  }

  /** `set_adapters`: activate these adapters, each at its weight (default 1). */
  set(adapterNames: string | readonly string[], adapterWeights?: number | readonly number[]): void {
    const names = typeof adapterNames === "string" ? [adapterNames] : [...adapterNames];
    const weights = adapterWeights === undefined ? names.map(() => 1)
      : typeof adapterWeights === "number" ? names.map(() => adapterWeights) : [...adapterWeights];
    if (weights.length !== names.length) {
      throw new Error(`Length of adapter names ${names.length} is not equal to the length of their weights ${weights.length}.`);
    }
    for (const name of names) {
      if (!this.#loaded.has(name)) {
        throw new Error(`Adapter name(s) ${name} not in the list of present adapters: ${[...this.#loaded.keys()].join(", ")}.`);
      }
    }
    if (new Set(names).size !== names.length) throw new Error("Each adapter may be activated once");
    if (!weights.every(Number.isFinite)) throw new Error("Adapter weights must be finite");
    this.#active = names.map((name, i) => ({ name, weight: weights[i]! }));
  }

  /** `delete_adapters`: drop the named adapters and deactivate them. */
  delete(adapterNames: string | readonly string[]): void {
    for (const name of typeof adapterNames === "string" ? [adapterNames] : adapterNames) {
      this.#loaded.delete(name);
      this.#active = this.#active.filter((active) => active.name !== name);
    }
  }

  /** `unload_lora_weights`: drop every adapter. */
  unload(): void {
    this.#loaded.clear();
    this.#active = [];
  }
}
