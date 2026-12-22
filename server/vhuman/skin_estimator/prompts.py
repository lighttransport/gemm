"""Fixed prompt embeddings, one per output map (runs klein's Qwen3-4B text encoder once, on the CPU)."""
import torch

from . import BASE, PROMPTS, TASK_NAMES, TASKS


def build(out=PROMPTS):
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(BASE/'tokenizer')
    enc = Qwen3ForCausalLM.from_pretrained(BASE/'text_encoder', dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    chat = [tok.apply_chat_template([dict(role='user', content=TASKS[k])], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False) for k in TASK_NAMES]
    length = max(len(tok(c)['input_ids']) for c in chat)     # shared length: shorter prompts keep the encoder's own padding
    with torch.no_grad():
        emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, tok, [TASKS[k] for k in TASK_NAMES], max_sequence_length=length)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: emb[i].contiguous().to(torch.bfloat16) for i, k in enumerate(TASK_NAMES)}, str(out),
              metadata={f'prompt_{k}': v for k, v in TASKS.items()})
    return emb.shape


if __name__ == '__main__':
    print(build())
