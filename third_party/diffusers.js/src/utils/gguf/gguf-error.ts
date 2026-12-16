// The one GGUF failure type, in a leaf module so the block decoders and the
// header reader can both throw it without importing each other.
export class GGUFError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "GGUFError";
  }
}
