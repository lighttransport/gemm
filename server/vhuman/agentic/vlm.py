"""Local VLM judge (Qwen3-VL ~8B, 4-bit) loaded lazily; one large model resident at a time.

ask(image, question) and ask_pair(target, a, b, question) follow the gate/judge callables. Model path comes from
VHUMAN_VLM_MODEL (default Qwen/Qwen3-VL-8B-Instruct, Apache-2.0). Call unload() before loading the image-edit model.
"""
import gc
import os

_M = None


def _load():
    global _M
    if _M is None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        path = os.environ.get('VHUMAN_VLM_MODEL', 'Qwen/Qwen3-VL-8B-Instruct')
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForImageTextToText.from_pretrained(path, quantization_config=q, device_map='cuda:0')
        _M = (model.eval(), AutoProcessor.from_pretrained(path))
    return _M


def unload():
    global _M
    _M = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _chat(images, text, max_new_tokens=64):
    import torch
    model, proc = _load()
    msgs = [{'role': 'user', 'content': [*({'type': 'image', 'image': im} for im in images), {'type': 'text', 'text': text}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()


def ask(image, question):
    return _chat([image], question)


def ask_pair(target, a, b, question):
    return _chat([target, a, b], 'Image 1 is the reference. Image 2 is candidate A, image 3 is candidate B. '
                 + question + ' Answer with A or B, then a short reason.')


def edit(target, current, prompt):
    return _chat([target, current], prompt, max_new_tokens=256)
