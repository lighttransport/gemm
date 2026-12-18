"""MARCUS-Avatar single-image inference on ROCm, mirroring upstream pipeline.py.

Run with tmp/marcus-rocm-venv (see setup_marcus.sh). The upstream checkout is imported
from third_party/MARCUS-Avatar without modification. Outputs per image:
  mesh.npz (vertices, neutral, faces, uvs, face_uvs, keypoints, lm68_2d), unwrap.png,
  inpaint.png, delight.png, albedo.png, normal.png, rsd.png, result.glb, timing.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]/'third_party/MARCUS-Avatar'
MODELS = Path(os.environ.get('MARCUS_MODELS', '/mnt/nvme01/models/MARCUS-Avatar'))
os.environ.setdefault('CKP_DIR', str(MODELS/'ckpts'))
os.environ.setdefault('TOPO_DIR', str(MODELS/'assets/topo'))
os.environ.setdefault('BASE_MODEL_PATH', str(MODELS/'LongCat-Image-Edit'))
os.environ.setdefault('ALIGN_LORA_PATH', str(MODELS/'ckpts/lora_align/33000.safetensors'))
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

PROMPT = ("Seamlessly restore and complete the missing regions of the provided texture map. Perform context-aware "
          "inpainting that strictly preserves the original global illumination, shading gradients, and volumetric "
          "shadows. Synthesize high-frequency micro-details that perfectly match the surrounding grain, ensuring "
          "pixel-perfect continuity in albedo and surface roughness. The generated fill must exhibit no visible seams, "
          "blurring, or lighting inconsistencies, resulting in a coherent, high-fidelity 8K texture.")
NEG = ("blur, smoothing, flat shading, mismatched lighting, visible seams, artifacts, low resolution, baked lighting "
       "removal, cartoonish, loss of detail, interpolated pixels")
ALIGN = [
    "Ultra-High Definition 8K Diffuse Albedo map of a human face texture, flat lighting, unlit base color, pixel-perfect clarity. The texture reveals natural melanin pigmentation, hemoglobin redness, and distinct subsurface scattering warmth zones. It features high-frequency skin details including specific facial moles, freckles, and capillary variations. The chart is completely void of baked shadows, ambient occlusion, or specular highlights, representing pure biological skin color values in UV space.",
    "Ultra-High Definition 8K Surface Normal map of a human face texture in UV space, displaying sharp high-frequency relief with pixel-perfect clarity. The texture emphasizes intricate pore structures, fine wrinkles, and precise skin micro-geometry orientation relative to UV coordinates, where RGB vectors accurately represent surface angles and bumps without any albedo color or lighting information, achieving absolute biological structural realism.",
    "Ultra-High Definition 8K packed RSD technical texture map of a human face in UV space, consisting of three specific PBR channels. The Red channel encodes detailed micro-surface roughness and oiliness zones; the Green channel defines high-fidelity specular reflection intensity; and the Blue channel represents displacement depth for palpable pores and wrinkles. The map captures purely physical skin surface properties distinct from diffuse color or tangent normals.",
]


def group_offload(module, dev, kind):
    from diffusers.hooks import apply_group_offloading
    kw = dict(num_blocks_per_group=int(os.environ.get('MARCUS_BLOCKS_PER_GROUP', '1'))) if kind == 'block_level' else {}
    apply_group_offloading(module, onload_device=torch.device(dev), offload_device=torch.device('cpu'),
                           offload_type=kind, use_stream=True, **kw)


def offload(pipe, mode, dev):
    if mode == 'none':
        pipe.to(dev, torch.bfloat16)
    elif mode == 'model':
        pipe.enable_model_cpu_offload(device=dev)
    elif mode == 'group':
        # Leaf-level streamed offload: needed because the Qwen2.5-VL text encoder (16.6 GB) and the
        # DiT (12.5 GB) each exceed the free VRAM of a 16 GB card.
        # The DiT streams one transformer block at a time (overlapped with compute); leaf-level offload
        # of the DiT was ~40-80 s/step from per-module overhead.
        dit = pipe.transformer
        dit = getattr(getattr(dit, 'base_model', None), 'model', dit)  # unwrap PeftModel -> LoraModel -> DiT
        group_offload(dit, dev, 'block_level')
        for name in ('text_encoder', 'vae'):
            group_offload(getattr(pipe, name), dev, 'leaf_level')
    else:
        pipe.enable_sequential_cpu_offload(device=dev)


class Marcus:
    def __init__(self, dev='cuda:0', mode='group', steps=31, align=True, diffusion=True, align_steps=40):
        os.chdir(REPO)  # upstream resolves a few relative paths and packages from its root
        from runtime_paths import BASE_MODEL_PATH, ckpt_path, topo_path
        from longcat_image.preprocess import Preprocess_API
        from longcat_image.face3d_recon import Face3d_Recon_API
        from longcat_image.tex import Tex_API
        from diffusers import LongCatImageEditPipeline
        from peft import PeftModel
        self.dev, self.mode, self.steps, self.align, self.align_steps = dev, mode, steps, align, align_steps
        self.pre = Preprocess_API(lm_detector_path=ckpt_path('lm_model/68lm_detector.pb'),
                                  mtcnn_path=ckpt_path('face_box/large_base_net.pth'),
                                  lm68_3d_path=topo_path('similarity_Lm3D_all.mat'),
                                  parsing_pth=ckpt_path('parsing_model/dml_csr_celebA.pth'),
                                  target_size=224, rescale_factor=102.0, device=dev)
        self.face = Face3d_Recon_API(pfm_model_path=topo_path('hifi3dpp_model_info.mat'),
                                     recon_model_path=ckpt_path('deep3d_model/epoch_latest.pth'),
                                     image_super_net_path=ckpt_path('sr_model/RealESRGAN_x4plus.pth'),
                                     focal=1015.0, camera_distance=10.0, device=dev)
        self.tex = Tex_API(unwrap_info_path=topo_path('unwrap_1024_info.mat'),
                           unwrap_info_mask_path=topo_path('unwrap_1024_info_mask.png'), unwrap_size=1024)
        self.pipe = self.ipipe = None
        if not diffusion:
            return
        pipe = LongCatImageEditPipeline.from_pretrained(BASE_MODEL_PATH, torch_dtype=torch.bfloat16)
        names = ['inpainting', 'delight', 'albedo', 'rsd', 'normal']
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, ckpt_path('lora_inpainting', 'transformer'),
                                                     adapter_name='inpainting')
        for n in names[1:]:
            pipe.transformer.load_adapter(ckpt_path(f'lora_{n}', 'transformer'), adapter_name=n)
        offload(pipe, mode, dev)
        self.pipe = pipe

    def edit(self, lora, image, cfg):
        self.pipe.transformer.set_adapter(lora)
        return self.pipe(image, PROMPT, negative_prompt=NEG, guidance_scale=cfg, num_inference_steps=self.steps,
                         num_images_per_prompt=1, generator=torch.Generator('cpu').manual_seed(43)).images[0]

    def intrinsix(self):
        """Upstream's final align stage: batched LoRA over the base transformer (irreversible)."""
        if self.ipipe is not None:
            return self.ipipe
        from safetensors.torch import load_file
        from longcat_image.models.batch_lora import inject_trainable_batched_lora
        from longcat_image.models.cross_intrinsic_attention import CrossIntrinsicAttnProcessor2_0
        from longcat_image.models.pipeline_intrinsix_image_edit import IntrinsiXEditPipeline
        from diffusers.models.transformers import LongCatImageTransformer2DModel
        from runtime_paths import BASE_MODEL_PATH
        p = self.pipe
        # As in batch_infer.py: a fresh base DiT, so the per-LoRA PEFT model (and its offload hooks) is dropped.
        p.transformer = None
        import gc
        gc.collect()
        base = LongCatImageTransformer2DModel.from_pretrained(BASE_MODEL_PATH, subfolder='transformer',
                                                              torch_dtype=torch.bfloat16)
        inject_trainable_batched_lora(model=base, target_modules={
            'to_k', 'to_q', 'to_v', 'to_out.0', 'add_k_proj', 'add_q_proj', 'add_v_proj', 'to_add_out',
            'ff.net.0.proj', 'ff.net.2', 'ff_context.net.0.proj', 'ff_context.net.2'},
            lora_configs=[{'r': 32, 'dropout_p': 0.0, 'scale': 1.0}]*3, verbose=False)
        sd = load_file(os.environ['ALIGN_LORA_PATH'])
        res = base.load_state_dict({k.replace('transformer.', '', 1) if k.startswith('transformer.') else k: v
                                    for k, v in sd.items()}, strict=False)
        print(f'[align] loaded {len(sd)-len(res.unexpected_keys)}/{len(sd)} LoRA tensors; '
              f'unexpected {res.unexpected_keys[:3]}', flush=True)
        assert len(res.unexpected_keys) < len(sd), 'align LoRA keys did not match the transformer'
        base.to(torch.bfloat16)
        ip = IntrinsiXEditPipeline(scheduler=p.scheduler, vae=p.vae, text_encoder=p.text_encoder,
                                   tokenizer=p.tokenizer, text_processor=p.text_processor, transformer=base)
        ip.set_attn_processor(CrossIntrinsicAttnProcessor2_0())
        if self.mode == 'group':  # text encoder / VAE keep their hooks from the first pipeline
            group_offload(base, self.dev, 'block_level')
        else:
            offload(ip, self.mode, self.dev)
        self.ipipe = ip
        return ip

    def unwrap(self, path):
        from utils import read_img, np2tensor, np2pillow
        image = read_img(str(path))
        align_img, hr_img, trans, lm68, seg_mask, skin_mask = self.pre(image)
        fm = self.face.facemodel
        with torch.no_grad():
            c = self.face.pred_coeffs(np2tensor(align_img, device=self.dev))
            shape, neutral = fm.compute_shape(c['id'], c['exp'])
            posed = fm.transform(shape, fm.compute_rotation(c['angle']), c['trans'])
            xy, nrm = self.face.compute_224projXY_norm_by_pin_hole(c)
        xy = self.pre.trans_projXY_back_to_ori_coord(xy[0].cpu().numpy(), trans)
        tex, _ = self.tex(image, seg_mask, xy, nrm[0].cpu().numpy())
        mesh = dict(vertices=posed[0].cpu().numpy(), neutral=neutral[0].cpu().numpy(), faces=fm.head_buf.cpu().numpy(),
                    uvs=fm.vt_list.cpu().numpy(), face_uvs=fm.head_tri_vt.cpu().numpy(),
                    keypoints=np.asarray(fm.keypoints.cpu() if torch.is_tensor(fm.keypoints) else fm.keypoints),
                    lm68_2d=np.asarray(lm68), coeffs={k: v.cpu().numpy() for k, v in c.items()})
        tex = np.array(np2pillow(tex))
        mask = cv2.erode((cv2.cvtColor(tex, cv2.COLOR_RGB2GRAY) > 1).astype(np.uint8)*255, np.ones((12, 12), np.uint8))
        tex[mask != 255] = 0
        return Image.fromarray(tex), mesh

    def stage0(self, path, out):
        out.mkdir(parents=True, exist_ok=True)
        ref, mesh = self.unwrap(path)
        coeffs = mesh.pop('coeffs')
        np.savez_compressed(out/'mesh.npz', **mesh, **{f'coeff_{k}': v for k, v in coeffs.items()})
        ref.save(out/'unwrap.png')
        return ref

    def stage1(self, path, out):
        out.mkdir(parents=True, exist_ok=True)
        t = {}
        t0 = time.time()
        ref = self.stage0(path, out)
        t['unwrap'] = time.time()-t0
        img = {}
        for name, lora, src, cfg in [('inpaint', 'inpainting', None, 1.0), ('delight', 'delight', 'inpaint', 2.0),
                                     ('albedo', 'albedo', 'delight', 2.0)] + (
                [] if self.align else [('rsd', 'rsd', 'delight', 2.0), ('normal', 'normal', 'delight', 2.0)]):
            # With align on, its joint albedo/normal/rsd replace the per-LoRA rsd/normal maps (as upstream).
            t0 = time.time()
            img[name] = self.edit(lora, ref if src is None else img[src], cfg)
            img[name].save(out/f'{name}.png')
            t[name] = time.time()-t0
        t['peak_vram_gib'] = torch.cuda.max_memory_allocated()/2**30
        (out/'timing.json').write_text(json.dumps(t, indent=1))
        print(out, json.dumps(t), flush=True)

    def stage2(self, out):
        """Upstream final step: joint aligned albedo/normal/rsd from the delit texture, then GLB export."""
        t = json.loads((out/'timing.json').read_text())
        names = ('albedo', 'normal', 'rsd')
        if self.align:
            t0 = time.time()
            res = self.intrinsix()(Image.open(out/'delight.png').convert('RGB'), prompt_albedo=ALIGN[0],
                                   prompt_normal=ALIGN[1], prompt_rsd=ALIGN[2], negative_prompt_albedo=NEG,
                                   negative_prompt_normal=NEG, negative_prompt_rsd=NEG, guidance_scale=2.0,
                                   num_inference_steps=self.align_steps, num_images_per_prompt=1,
                                   generator=torch.Generator('cpu').manual_seed(43)).images
            for k, v in zip(names, res):
                v.save(out/f'{k}_align.png')
            t['align'] = time.time()-t0
            names = tuple(f'{k}_align' for k in names)
        a, n, r = (Image.open(out/f'{k}.png').convert('RGB') for k in names)
        with np.load(out/'mesh.npz') as m:
            from pipeline import save_glb
            try:
                save_glb(path=str(out/'result.glb'), vertices=m['vertices'], faces=m['faces'], uvs=m['uvs'],
                         face_uvs=m['face_uvs'], albedo=a, normal=n, rsd=r)
            except TypeError as e:  # upstream passes TextureInfo(scale=...), rejected by current pygltflib
                print(f'[warn] GLB export skipped: {e}', flush=True)
        t['peak_vram_gib'] = max(t['peak_vram_gib'], torch.cuda.max_memory_allocated()/2**30)
        (out/'timing.json').write_text(json.dumps(t, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, nargs='+', required=True, help='one output folder per image')
    p.add_argument('--offload', choices=['none', 'model', 'group', 'sequential'], default='group')
    p.add_argument('--steps', type=int, default=31, help='per-LoRA passes (app.py default 31; pipeline.py 50)')
    p.add_argument('--align-steps', type=int, default=40, help='IntrinsiX align pass (app.py default 40)')
    p.add_argument('--no-align', action='store_true', help='skip the IntrinsiX align stage; export the per-LoRA maps')
    p.add_argument('--unwrap-only', action='store_true', help='3DMM fit and UV unwrap only (no LongCat)')
    a = p.parse_args()
    assert len(a.image) == len(a.out)
    images, outs = [i.resolve() for i in a.image], [o.resolve() for o in a.out]
    m = Marcus(mode=a.offload, steps=a.steps, align_steps=a.align_steps, align=not a.no_align, diffusion=not a.unwrap_only)
    if a.unwrap_only:
        for i, o in zip(images, outs):
            m.stage0(i, o)
        return
    for i, o in zip(images, outs):
        if not (o/'albedo.png').exists():
            m.stage1(i, o)
    for o in outs:
        m.stage2(o)


if __name__ == '__main__':
    main()
