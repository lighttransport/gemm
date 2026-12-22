"""UE-vs-Cycles comparison: render MetaHuman identities through vhuman's Cycles path with the reference cameras.

usage: python -m server.vhuman.metahuman.compare_render [--ids id,..] [--every 10] [--cameras front,...] [--build-only]
       python -m server.vhuman.metahuman.compare_render --report [--ids ...]

For each reference-rendered sample (samples/<id>/renders/renders_done.json):
  1. Pseudo-candidate: GNM skin vertices = binding.evaluate(MH head) (exact surface), remaining anatomy (eyes, mouth,
     teeth) from the GNM identity fit of that skin; skin albedo = MH base colour resampled through the GNM-UV texel map
     (invalid texels: nearest valid). Normal map flat (the MH tangent-space normal conversion is not built yet); ORM /
     specular, observation masks and eye parameters come from the template GNM candidate (UV-region authored maps).
  2. The candidate and every camera are translated so the head centre sits where vhuman's fitted heads sit (the studio
     lamp rig is placed around that point); rotation and focal length are unchanged, so views match the UE ones.
  3. offline_render.render(..., explicit_camera=...) per camera (quality 'full', B settings), outputs under
     COMPARE_ROOT/<id>/cycles/<cam>/.
Report (--report): per camera, silhouette agreement (Cycles alpha vs the UE show-only base-colour pass, restricted to
the rows the GNM head covers: the UE body/torso has no GNM counterpart) and exposure-matched LPIPS/DISTS/Lab dE on the
parser skin crops (ab_metrics.compare_region). The two renderers use different lighting (UE 'Studio' level vs vhuman's
authored studio rig) until the ColorChecker calibration exists, so appearance numbers are relative, not absolute.
Outputs stay outside the repo (derived renders of generated MetaHuman characters; see README policy).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import DATASET_ROOT
from .binding import evaluate, load_binding
from .images import read_exr
from .register import OUT_DIR, load_gnm, umeyama
from .samples import V1, load_sample, to_vhuman

ROOT = Path(__file__).resolve().parents[3]
COMPARE_ROOT = DATASET_ROOT / 'compare_v1'
TEMPLATE = DATASET_ROOT / 'compare_template/candidate'     # plain GNM candidate (no refined ears); every head replaces its geometry and maps
TEMPLATE_FIT = DATASET_ROOT / 'compare_template/fit.json'
HEAD_ANCHOR = np.array([0., -.07, -.075])     # vhuman fitted-head centre (s1 B front render targets['head'])
CAMERAS = ('front', 'yaw_p40', 'yaw_m40', 'yaw_p90', 'yaw_m90', 'ear_left', 'ear_right', 'eye_left', 'eye_right', 'mouth')
RENDER = dict(quality='full', displacement_scale=.25, micro_scale=.25, preset='final', samples=128, include_hair=False,
              accessories='omit', save_blend=False, lighting='studio')


def _sha(path):
    from ..reconstruction.observations import sha256
    return sha256(path)


def gnm_identity(skin):
    """Full GNM anatomy for bound skin vertices: identity fit in the GNM frame, mapped back with the inverse similarity."""
    from ..rig.gnm_model import GNMModel
    gnm = load_gnm(); model = GNMModel()
    ids = gnm['skin_ids']; tmpl = gnm['template'][ids]; basis = gnm['basis'][:, ids].reshape(len(gnm['basis']), -1)
    s, r, t = umeyama(skin, tmpl)
    d = ((s * (r @ skin.T)).T + t - tmpl).reshape(-1)
    beta = np.linalg.solve(basis @ basis.T + 1e-3 * np.eye(len(basis)), basis @ d)
    identity = np.zeros(model.identity_dim); identity[:len(beta)] = beta
    native, joints = model.evaluate(identity)
    back = lambda x: ((np.asarray(x, np.float64) - t) @ r) / s            # inverse of x -> s R x + t
    full = back(native); full[ids] = skin
    return dict(full=full, joints=back(joints), native=np.asarray(native, np.float64), identity=identity, scale=1. / s,
                alignment=r.T, offset=-(r.T @ t) / s, fit_rms_mm=float(1e3 * np.sqrt(((back(native)[ids] - skin) ** 2).sum(1).mean())),
                model=model)


def fill_nearest(img, valid):
    from scipy.ndimage import distance_transform_edt
    _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
    return img[iy, ix]


def build_candidate(sid, *, force=False):
    """COMPARE_ROOT/<id>/head/{fit.json, reconstruction/mh/} (layout expected by offline_assets.prepare)."""
    from ..reconstruction.provenance import validate_candidate
    from ..reconstruction.reference import Camera
    d = V1 / 'samples' / sid
    head_dir = COMPARE_ROOT / sid / 'head'; out = head_dir / 'reconstruction' / 'mh'
    if (out / 'manifest.json').is_file() and not force:
        return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copyfile(TEMPLATE_FIT, head_dir / 'fit.json')
    for p in TEMPLATE.iterdir():
        if p.is_file():
            shutil.copyfile(p, out / p.name)
    s = load_sample(d)
    skin = evaluate(load_binding(), to_vhuman(s['face']['head'][0]))
    fit = gnm_identity(skin)
    cams = json.loads((d / 'cameras.json').read_text())
    shift = HEAD_ANCHOR - np.asarray(cams['targets']['head'])
    full = fit['full'] + shift; joints = fit['joints'] + shift
    model = fit['model']; ext = model.group('skin_exterior')
    g = dict(np.load(TEMPLATE / 'geometry.npz'))
    n_pose = len(g['full_captured'])
    g.update(full_neutral=full.astype(np.float32), full_captured=np.repeat(full[None], n_pose, 0).astype(np.float32),
             neutral=full[ext].astype(np.float32), captured=np.repeat(full[ext][None], n_pose, 0).astype(np.float32),
             gnm_identity=fit['identity'], gnm_expressions=np.zeros_like(g['gnm_expressions']),
             gnm_rotations=np.zeros_like(g['gnm_rotations']), gnm_translations=np.zeros_like(g['gnm_translations']),
             gnm_joint_positions=joints, scale=np.float64(fit['scale']), rotation=fit['alignment'],
             gnm_alignment_offset=fit['offset'] + shift,
             gnm_bind_residual=full - (fit['scale'] * fit['native'] @ fit['alignment'].T + fit['offset'] + shift))
    np.savez_compressed(out / 'geometry.npz', **g)
    # albedo: MH base colour through the GNM-UV texel map (2048 if built)
    tm_path = OUT_DIR / 'texel_map_2048.npz'
    tm = dict(np.load(tm_path if tm_path.is_file() else OUT_DIR / 'texel_map_1024.npz'))
    from .register import resample
    base = np.asarray(Image.open(d / 'tex' / 'basecolor.png').convert('RGB'))
    rgb, ok = resample(base, tm)
    rgb = fill_nearest(rgb, ok)
    res = Image.open(TEMPLATE / 'skin_basecolor.png').size
    img = Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255 + .5))
    if img.size != res:
        img = img.resize(res, Image.LANCZOS)
    img.save(out / 'skin_basecolor.png')
    write_normal(out, d, s, skin, tm, res)
    # portrait = UE front render (display transform) so parsing/accessory/hair stages see this identity, bald
    front = read_exr(d / 'renders' / 'front__studio.exr')[..., :3]
    gain = .8 / max(float(np.percentile(front, 99)), 1e-6)
    x = np.clip(front * gain, 0, 1); x = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    Image.fromarray(np.uint8(x * 255 + .5)).save(out / 'portrait.png')
    fc = cams['cameras']['front']['vhuman']; size = fc['size']
    camera = Camera(float(fc['focal_px']), size[0] / 2, size[1] / 2, np.asarray(fc['origin']) + shift, np.asarray(fc['rotation']))
    obs = json.loads((out / 'observations.json').read_text())
    xy, _ = camera.project(joints[[3, 2]])                                 # eye_right = joint 3, eye_left = joint 2
    for k, p in zip(('eye_right', 'eye_left'), xy):
        obs['views'][0]['anchors'][k]['xy'] = [float(p[0]), float(p[1])]
    (out / 'observations.json').write_text(json.dumps(obs, indent=2))
    manifest = json.loads((out / 'manifest.json').read_text())
    manifest['id'] = f'mh_compare_{sid}'
    manifest['geometry_sha256'] = _sha(out / 'geometry.npz'); manifest['portrait_sha256'] = _sha(out / 'portrait.png')
    manifest['geometry']['fitted_cameras'] = [camera.as_dict()]
    manifest['geometry']['metahuman_pseudo_candidate'] = dict(
        sample=sid, template=str(TEMPLATE), translation_m=shift.tolist(), gnm_identity_fit_rms_mm=fit['fit_rms_mm'],
        texel_map=tm_path.name if tm_path.is_file() else 'texel_map_1024.npz', texel_valid_fraction=float(ok.mean()),
        limitations=['skin normal = MH tangent normals converted to GNM tangent space (used only with skin_normal_map=True)', 'ORM/specular and eye parameters from the template candidate',
                     'eyes/mouth/teeth from the GNM identity fit, not the MH meshes', 'portrait is the UE front render'])
    completion = json.loads((out / 'generated_skin.json').read_text())
    completion['basecolor_sha256'] = _sha(out / 'skin_basecolor.png'); completion['source_geometry_sha256'] = manifest['geometry_sha256']
    completion['metahuman_albedo'] = dict(sample=sid, new_view_evidence=False)
    manifest['material']['synthetic_completion'] = completion
    for name, obj in (('manifest.json', manifest), ('generated_skin.json', completion), ('skin_material.json', manifest['material'])):
        (out / name).write_text(json.dumps(obj, indent=2) + '\n')
    validate_candidate(out)
    return out


def write_normal(out, d, s, skin, tm, res):
    """skin_normal.png = the sample's MH tangent normals in GNM tangent space (normal_map.convert); flat where unmapped."""
    from .normal_map import convert, encode
    n, ok = convert(np.asarray(Image.open(d / 'tex' / 'normal.png')), to_vhuman(s['face']['head'][0]).astype(np.float64), skin, tm)
    img = Image.fromarray(encode(n))
    if img.size != res:
        img = img.resize(res, Image.LANCZOS)
    img.save(out / 'skin_normal.png')
    return float(ok.mean())


def update_normal(sid):
    """Add the converted normal to an existing pseudo-candidate (built before normal_map existed)."""
    out = COMPARE_ROOT / sid / 'head' / 'reconstruction' / 'mh'
    m = json.loads((out / 'manifest.json').read_text())['geometry']['metahuman_pseudo_candidate']
    d = V1 / 'samples' / sid; s = load_sample(d)
    skin = evaluate(load_binding(), to_vhuman(s['face']['head'][0]))
    tm = dict(np.load(OUT_DIR / m['texel_map']))
    return write_normal(out, d, s, skin, tm, Image.open(out / 'skin_basecolor.png').size)


VARIANTS = {'': {}, 'normal': dict(skin_normal_map=True), 'normal_eyes': dict(skin_normal_map=True),   # dir suffix -> render options
            'mat_r125_c0': dict(skin_normal_map=True, material_overrides=dict(roughness_scale=1.25, skin_coat=0.)),
            'ear_sss2': dict(skin_normal_map=True, material_overrides=dict(ear_sss_scale=2.)),
            'ear_sss4': dict(skin_normal_map=True, material_overrides=dict(ear_sss_scale=4.)),
            'mat_r125_dual': dict(skin_normal_map=True, material_overrides=dict(roughness_scale=1.25, skin_coat=0., dual_lobe=1.)),
            # per-texel MH normal faded on the (coarser) GNM ears: strength x (1 - (1 - s) ear weight)
            'normal_ear0': dict(skin_normal_map=True, material_overrides=dict(normal_ear_scale=0.)),
            'normal_ear50': dict(skin_normal_map=True, material_overrides=dict(normal_ear_scale=.5)),
            'normal_eyes2': dict(skin_normal_map=True)}
# UE MetaHuman skin shading (ue_scripts/dump_skin_material.py -> v1/presets/skin_material.json): SSP_skin_unified mean
# free path colour x distance = 1.05/.41/.26 mm, material Opacity (Scatter Distance Base .5 x Global .5) scales it; dual
# specular lobes .8r/1.1r mixed .5, no coat; region roughness ~.55-.65 x1.0 (~1.25x vhuman's template); Specular ~.75 ->
# F0 ~.06 (vhuman .028 at level .5). Variants on 'normal' (Subsurface Weight 1 = all diffuse through the random walk).
UE_MFP_MM = (1.05, .41, .26)
UE_SSS = {f'ue_sss{int(k * 100)}': dict(subsurface_weight=1., subsurface_radius=list(UE_MFP_MM), subsurface_scale=k) for k in (.25, .5, 1.)}
UE_MATCH = dict(roughness_scale=1.25, skin_coat=0.)
VARIANTS.update({k: dict(skin_normal_map=True, material_overrides=v) for k, v in UE_SSS.items()})
VARIANTS.update(ue_spec=dict(skin_normal_map=True, material_overrides=dict(specular_scale=1.8)),
                ue_match=dict(skin_normal_map=True, material_overrides=dict(UE_MATCH, **UE_SSS['ue_sss50'])),
                ue_match_spec=dict(skin_normal_map=True, material_overrides=dict(UE_MATCH, specular_scale=1.8, **UE_SSS['ue_sss50'])))
MH_EYES = {'normal_eyes': 1, 'normal_eyes2': 2}   # variants rendered with MetaHuman-mapped eye parameters -> eye_map version


# Material sweep (plan 7b), one parameter at a time around the 'normal' variant, scored against the VHStudio references.
# material_overrides keys go to cycles_scene.full_skin_graph; skin_normal_strength / micro_scale are render arguments.
SWEEP = {'roughness_scale': (.8, 1.25, 1.5), 'specular_scale': (.5, .75, 1.25), 'skin_coat': (0., .05, .2),
         'subsurface_weight': (.3, .45, .8), 'subsurface_scale': (.25, .75, 1.), 'skin_normal_strength': (.5, 1.5),
         'micro_scale': (0., .5)}
SWEEP_IDS = ('mh_000000', 'mh_000145', 'mh_000300')      # three skin tones / ages among the comparison ids
SWEEP_CAMERAS = ('front', 'yaw_p40')
RENDER_ARGS = ('skin_normal_strength', 'micro_scale')

# Eye optics sweep: 'normal_eyes2' (eye_map v2) + one Cycles eye-material setting (cycles_scene material_overrides; the
# authored values are cornea roughness .025, IOR 1.376, Specular IOR Level .5, sclera roughness .25, iris .55).
EYE_SWEEP = {'cornea_roughness': (0., .08, .15), 'cornea_ior': (1.3, 1.336, 1.42), 'cornea_specular': (0., .25, 1.),
             'sclera_roughness': (.15, .4, .6), 'iris_roughness': (.3, .8)}
EYE_SWEEP_IDS = ('mh_000000', 'mh_000145', 'mh_000300', 'mh_000358')
EYE_SWEEP_CAMERAS = ('eye_left', 'eye_right', 'front')
COMBO_EXTRA_PARAMS = ('iris_emit', 'iris_emission_strength', 'cornea_camera', 'ear_roughness_scale')   # c_ params: diagnostics + ears-only roughness
EYE_EXTRA_PARAMS = ('iris_gain', 'iris_sat', 'cornea_shadow', 'sclera_sat', 'sclera_gain', 'iris_specular')   # ew_ params outside the original sweep (2026-11-05 iris brightness test)


def sweep_variant(param, value):
    return f'sw_{param}_{value:g}'


def eye_variant(param, value):
    return f'ew_{param}_{value:g}'


EYE_SWEEP_VARIANTS = tuple(eye_variant(p, v) for p, values in EYE_SWEEP.items() for v in values)


def eye_version(variant):
    """eye_map version a variant renders with (0 = template eyes)."""
    if variant.startswith(('iso_iris4', 'iso_layered2')):
        return 4
    if variant.startswith('iso_iris3'):
        return 3
    return 2 if variant.startswith(('ew_', 'c_', 'iso_', 'peri_')) or variant in ('combo', 'combo_is0', 'combo_is0_gain15', 'combo_is0_gain25') else MH_EYES.get(variant, 0)


# Default MetaHuman comparison render (2026-11-06, user-approved; README "12 h goal round" combined confirm): MH eye
# placement + per-identity roughness x1.25 x MH roughness/1.03 + coat 0 + sclera x.85, eye_map v2 (LPIPS -.0111 vs
# 'normal', 87/96 views, eye dE -15.1). 'normal' stays the experiment baseline name.
DEFAULT_VARIANT = 'peri_profile5'
MH_ROUGHNESS_MEAN = 1.03   # mean MetaHuman skin 'roughness' multiplier of the 12 comparison heads


def vascular_overlay_strength(vascularity):
    """Experimental mapping from MetaHuman vascularity to overlay strength."""
    return min(1., max(0., .15 + .46 * float(vascularity)))


# Periocular study variants (2026-11-07): face-visible eye cameras, layered on the default 'combo'.
PERI = {
    'peri_l2': {'eye_model_layered2': 1.},
    'peri_l2_car': {'eye_model_layered2': 1., 'peri_caruncle': 1.},
    'peri_l2_men': {'eye_model_layered2': 1., 'peri_meniscus': 1.},
    'peri_l2_ao': {'eye_model_layered2': 1., 'peri_eye_ao': .6},
    'peri_l2_all': {'eye_model_layered2': 1., 'peri_caruncle': 1., 'peri_meniscus': 1., 'peri_eye_ao': .6},
    'peri_l2_ao10': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .003},
    'peri_l2_rect': {'eye_model_layered2': 1., 'peri_eye_ao': .6, 'eye_rect_lights': 1., 'eye_rect_align': 1.},
    'peri_l2_car2': {'eye_model_layered2': 1., 'peri_eye_ao': .6, 'peri_caruncle': 1.},
    'peri_r2': {'eye_model_layered2': 1., 'peri_eye_ao': .6, 'eye_rect_lights': 1., 'eye_rect_align': 1.},
    'peri_r2_lid': {'eye_model_layered2': 1., 'peri_eye_ao': .6, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_lid_sss': 2.},
    'peri_r2_men': {'eye_model_layered2': 1., 'peri_eye_ao': .6, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1.},
    'peri_r3_ao5': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                    'eye_rect_align': 1., 'peri_meniscus': 1.},
    'peri_r3_back': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                     'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0008},
    'peri_r3_back14': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                       'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014},
    'peri_r4_sock': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                     'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'peri_socket': 1.},
    'peri_r4_sock08': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                       'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0008, 'peri_socket': 1.},
    'peri_r4_notear': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                       'eye_rect_align': 1., 'peri_eye_back': .0014, 'peri_no_tearline': 1.},
    'peri_r5': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014},   # tear lines follow the eye (.7)
    'peri_r5_ue1': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_weight': 1., 'subsurface_radius': [1.05, .41, .26], 'subsurface_scale': 1.},
    'peri_r5_w1': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_weight': 1.},
    'peri_r5_s1': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_scale': 1.},
    'peri_r6': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_weight': 1., 'subsurface_scale': 1.},
    'peri_r6_veil': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_weight': 1., 'subsurface_scale': 1., 'peri_lid_veil': .7},
    'peri_r5_s07': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_scale': .7},
    'peri_r5_s1w8': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_scale': 1., 'subsurface_weight': .8},
    'peri_r5_loc': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014},     # = peri_r5, rendered on the local GPU (agreement check)
    'peri_r7k': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_scale': 1., 'peri_eye_ao': .7, 'peri_knobs': 1.},   # sweep base: r5 + s1.0 + ao .7 + knobs
    # best periocular variant (2026-11-07 knobs2 sweep: lid roughness x.8 -> .2568, 8/8 views better than peri_r7k)
    'peri_r8': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1., 'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_eye_back': .0014, 'subsurface_scale': 1., 'peri_eye_ao': .7, 'peri_knobs': 1., 'peri_k_lid_rough': .8},
    'peri_r3_margin2': {'eye_model_layered2': 1., 'peri_eye_ao': 1., 'peri_eye_ao_dist': .005, 'eye_rect_lights': 1.,
                        'eye_rect_align': 1., 'peri_meniscus': 1., 'peri_margin': 1.},
    'peri_r3_margin': {'eye_model_layered2': 1., 'peri_eye_ao': .6, 'eye_rect_lights': 1., 'eye_rect_align': 1.,
                       'peri_meniscus': 1., 'peri_margin': 1.},
}
PERI['peri_contact01'] = dict(PERI['peri_r8'], peri_contact_shading=1., peri_contact_width_m=.0005)
PERI['peri_surface02'] = dict(PERI['peri_r8'], peri_contact_shading=1., peri_contact_atlas=1., peri_contact_width_m=.0005)
PERI['peri_material03'] = dict(PERI['peri_r8'])
PERI['peri_profile'] = dict(PERI['peri_r8'], skin_lighting_profile=1.,
                            skin_scatter_scale=.5, skin_scatter_weight=1., eye_contact_blur=1.,
                            eye_contact_strength=.35739718109334984,
                            eye_contact_skin_strength=0.,
                            skin_normal_weighted_blend=0., skin_micro_isotropic=0., skin_pore_scale=1.,
                            skin_normal_preserve_lids=0.)
PERI['peri_profile2'] = dict(PERI['peri_profile'], skin_normal_weighted_blend=1.,
                             skin_micro_isotropic=1., skin_pore_scale=.5)
PERI['peri_profile3'] = dict(PERI['peri_profile2'], skin_normal_preserve_lids=1.)
PERI['peri_profile4'] = dict(PERI['peri_profile3'], eye_contact_skin_strength=1.,
                             eye_contact_skin_width_m=.0012)
PERI['peri_profile5'] = dict(PERI['peri_profile4'], eye_contact_strength=.8472126447375768)
PERI['peri_profile6'] = dict(PERI['peri_profile5'], eye_contact_width_m=.0018,
                             eye_contact_sigma_m=.00035, eye_contact_skin_sigma_m=.00025,
                             eye_contact_strength=.5855533446742217)
PERI['peri_profile7'] = dict(PERI['peri_profile6'], eye_contact_strength=.6709080431492216,
                             eye_contact_tint=[.9969585649012283,1.,1.],
                             eye_contact_skin_tint=[1.,.904661,.896269])
PERI['peri_profile8'] = dict(PERI['peri_profile7'], eye_contact_upper_strength=.7701849107616328,
                             eye_contact_lower_strength=.42947561568953274)
PERI['peri_profile5_temporal'] = dict(PERI['peri_profile5'], eye_contact_thin_aperture=1.,
                                     eye_contact_skin_coverage=1.)
PERI['peri_waterline04'] = dict(PERI['peri_surface02'], peri_no_tearline=1., peri_contact_wetness=0.,
    peri_contact_sss_weight=.6, peri_contact_sss_scale=1., peri_waterline_coat=.7)



# iso_layered2 sub-variants: eye2_* material overrides on top of the layered eye defaults (cycles_scene.eye2_layered).
LAYERED2 = {
    'iso_layered2': {},                                                 # veil limbus (default)
    'iso_layered2_paint': {'eye2_limbus_paint': 1.},                   # UE-style painted iris->sclera colour blend
    'iso_layered2_mnee': {'eye2_cornea_shadow': 1.},
    'iso_layered2_bump2': {'eye2_bump': 2.},
    'iso_layered2_sss1': {'eye2_sclera_sss': 1.},                       # 2026-11-06 default before dev12
    'iso_layered2_sss05': {'eye2_sclera_sss': .5},
    'iso_layered2_sss0': {'eye2_sclera_sss': 0.},                       # = current default
    'iso_layered2_sssr025': {'eye2_sclera_sss': 1., 'eye2_sss_scale': .25},
}


def variant_options(variant, sid=None):
    """Render options of a variant name: VARIANTS entries, or sw_<param>_<value> = 'normal' + one sweep setting.
    mat_rmh_c0 (per identity, needs sid): roughness x 1.25 x (MH skin roughness / 1.03), coat 0 -- the x1.25 gain per head
    correlates with MH's sampled roughness multiplier (r -.71), mh_000145 (.91) is hurt."""
    if variant in PERI:
        # periocular study: default MH comparison render ('combo', face visible) + the layered eye and periocular toggles
        opts = variant_options('combo', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], **PERI[variant])
        return opts
    if variant in LAYERED2:
        # Fresh physically layered eye (server/vhuman/eye2). Inherits the guided baseline's camera framing, lights and
        # staged per-eye textures (used only as colour/pupil measurements); the old eye meshes are hidden.
        opts = variant_options('iso_iris4_bilateral_organic_guided', sid)
        keep = ('roughness_scale', 'skin_coat', 'eye_only', 'eye_zoom', 'eye_rect_lights', 'eye_rect_align')
        mo = {k: v for k, v in opts['material_overrides'].items() if k in keep or k.startswith(('eye_zoom_', 'eye_offset_'))}
        opts['material_overrides'] = dict(mo, eye_model_layered2=1., **LAYERED2[variant])
        return opts
    if variant in ('iso_iris4_bilateral_organic_guided_sss03', 'iso_iris4_bilateral_organic_guided_sss06'):
        opts = variant_options('iso_iris4_bilateral_organic_guided', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_sss_weight=.3 if variant.endswith('03') else .6)
        return opts
    if variant == 'iso_iris4_bilateral_organic_selfsafe':
        opts = variant_options('iso_iris4_bilateral_organic_guided', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_selfsafe=1.)
        return opts
    if variant == 'iso_iris4_bilateral_organic_nocross':
        opts = variant_options('iso_iris4_bilateral_organic_guided', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_nocross=1.)
        return opts
    if variant == 'iso_iris4_bilateral_organic_guided':
        opts = variant_options('iso_iris4_bilateral_organic_gain15', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_guided=1.)
        return opts
    if variant in ('iso_iris4_bilateral_organic_gain15', 'iso_iris4_bilateral_organic_gain2'):
        opts = variant_options('iso_iris4_bilateral_organic_dense', sid)
        opts['material_overrides'] = dict(opts['material_overrides'],
                                          sclera_vessel_all_strength=1.5 if variant.endswith('15') else 2.)
        return opts
    if variant == 'iso_iris4_bilateral_organic_dense':
        opts = variant_options('iso_iris4_bilateral_organic', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_organic_dense=1.)
        return opts
    if variant == 'iso_iris4_bilateral_organic':
        opts = variant_options('iso_iris4_bilateral_framed_tissue', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_organic=1.)
        return opts
    if variant in ('iso_iris4_bilateral_framed_colorbase', 'iso_iris4_bilateral_framed_tissuebase',
                   'iso_iris4_bilateral_framed_tissue'):
        opts = variant_options('iso_iris4_bilateral_framed', sid)
        mo = dict(opts['material_overrides'])
        if 'tissue' in variant:
            path = ROOT / 'tmp/vhuman-mh/eye_isolate/tissue_strengths.json'
            fitted = json.loads(path.read_text())
            if fitted.get('side') != 'left' or sid not in fitted.get('strengths', {}):
                raise ValueError(f'{path} has no left-eye tissue fit for {sid}')
            mo['sclera_tissue_strength'] = float(fitted['strengths'][sid])
        if variant.endswith('base'):
            mo['eye_basecolor_only'] = 1.
            for name in ('eye_ue_split', 'unified_surface_bump_distance', 'unified_surface_bump_patchy'):
                mo.pop(name, None)
        opts['material_overrides'] = mo
        return opts
    if variant == 'iso_iris4_bilateral_framed':
        if sid is None:
            raise ValueError('bilateral framing requires a sample id')
        path = ROOT / 'tmp/vhuman-mh/eye_isolate/zoom_fit.json'
        sample = json.loads(path.read_text()).get('samples', {}).get(sid)
        if not sample or not all(side in sample for side in ('left', 'right')):
            raise ValueError(f'{path} has no complete eye-camera fit for {sid}')
        opts = variant_options('iso_iris4_bilateral_bump15', sid)
        opts['material_overrides'] = dict(opts['material_overrides'],
                                          eye_zoom_left=float(sample['left']['zoom']),
                                          eye_zoom_right=float(sample['right']['zoom']))
        return opts
    if variant in ('iso_iris4_bilateral_caustic05', 'iso_iris4_bilateral_caustic1'):
        opts = variant_options('iso_iris4_bilateral_bump15', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], unified_key_caustic_strength=.5 if variant.endswith('05') else 1.)
        return opts
    if variant in ('iso_iris4_bilateral_smooth', 'iso_iris4_bilateral_bump15'):
        opts = variant_options('iso_iris4_bilateral', sid)
        opts['material_overrides'] = dict(opts['material_overrides'])
        if variant.endswith('smooth'):
            opts['material_overrides'].pop('unified_surface_bump_distance', None)
            opts['material_overrides'].pop('unified_surface_bump_patchy', None)
        else:
            opts['material_overrides']['unified_surface_bump_distance'] = .00015
        return opts
    if variant == 'iso_iris4_bilateral_asymprobe':
        opts = variant_options('iso_iris4_bilateral', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_right_probe_size_offset=.02)
        return opts
    if variant in ('iso_iris4_bilateral', 'iso_iris4_bilateralbase'):
        opts = variant_options('iso_iris4_ring_selectbase' if variant.endswith('base') else 'iso_iris4_ring_select', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_per_side=1., eye_bilateral_select=1.)
        return opts
    if variant in ('iso_iris4_ring_select', 'iso_iris4_ring_selectbase'):
        if sid is None:
            raise ValueError('ring selection requires a sample id')
        path = ROOT / 'tmp/vhuman-mh/eye_isolate/ring_selection.json'
        sample = json.loads(path.read_text())['samples'].get(sid)
        if not sample or sample.get('choice') not in ('neutral', 'baseline'):
            raise ValueError(f'{path} has no valid ring selection for {sid}')
        selected = 'iso_iris4_ring_none' if sample['choice'] == 'neutral' else 'iso_iris4_sparse_bands'
        return variant_options(selected + ('base' if variant.endswith('base') else ''), sid)
    if variant in ('iso_iris4_ring_soft', 'iso_iris4_ring_softbase', 'iso_iris4_ring_none', 'iso_iris4_ring_nonebase'):
        opts = variant_options('iso_iris4_sparse_bandsbase' if variant.endswith('base') else 'iso_iris4_sparse_bands', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_ring_soft=1. if '_soft' in variant else 0.,
                                          iris_ring_none=1. if '_none' in variant else 0.)
        return opts
    if variant in ('iso_iris4_sparse_fibers_fit', 'iso_iris4_sparse_fibers_fitbase'):
        opts = variant_options('iso_iris4_sparse_fibersbase' if variant.endswith('base') else 'iso_iris4_sparse_fibers', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_fiber_chroma_fit=1.)
        return opts
    if variant in ('iso_iris4_sparse_fibers', 'iso_iris4_sparse_fibersbase'):
        opts = variant_options('iso_iris4_sparse_bandsbase' if variant.endswith('base') else 'iso_iris4_sparse_bands', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_fiber_chroma=.6)
        return opts
    if variant in ('iso_iris4_sparse_swap', 'iso_iris4_sparse_swapbase'):
        opts = variant_options('iso_iris4_sparse_bandsbase' if variant.endswith('base') else 'iso_iris4_sparse_bands', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_swap_regions=1.)
        return opts
    if variant in ('iso_iris4_sparse_bands', 'iso_iris4_sparse_bandsbase'):
        opts = variant_options('iso_iris4_sparse_adaptbase' if variant.endswith('base') else 'iso_iris4_sparse_adapt', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_radial_bands=1.)
        return opts
    if variant in ('iso_iris4_sparse_adapt', 'iso_iris4_sparse_adaptbase'):
        opts = variant_options('iso_iris4_vascular_sparsebase' if variant.endswith('base') else 'iso_iris4_sparse_patch4', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_adaptive_contrast=1.)
        return opts
    if variant in ('iso_iris4_sparse_patch2', 'iso_iris4_sparse_patch4'):
        opts = variant_options('iso_iris4_sparse_bump1', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], unified_surface_bump_patchy=1.,
                                          unified_surface_bump_distance=.0002 if variant.endswith('2') else .0004)
        return opts
    if variant in ('iso_iris4_sparse_bump1', 'iso_iris4_sparse_bump4'):
        opts = variant_options('iso_iris4_sparse_split', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], unified_sclera_roughness=.12,
                                          unified_surface_bump_distance=.0001 if variant.endswith('1') else .0004)
        return opts
    if variant in ('iso_iris4_sparse_split', 'iso_iris4_sparse_split_n4'):
        opts = variant_options('iso_iris4_vascular_sparse', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_ue_split=1.)
        if variant.endswith('_n4'):
            opts['material_overrides'].update(unified_sclera_roughness=.12, unified_shell_normal_strength=4.)
        return opts
    if variant in ('iso_iris4_vascular_sparse', 'iso_iris4_vascular_sparsebase'):
        opts = variant_options('iso_iris4_vascular_finebase' if variant.endswith('base') else 'iso_iris4_vascular_fine', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_density=1., sclera_vessel_all_strength=1.)
        return opts
    if variant in ('iso_iris4_vascular_fine', 'iso_iris4_vascular_finebase'):
        opts = variant_options('iso_iris4_vascular_linesbase' if variant.endswith('base') else 'iso_iris4_vascular_lines', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_surface_fine=1.)
        return opts
    if variant in ('iso_iris4_vascular_lines', 'iso_iris4_vascular_linesbase'):
        opts = variant_options('iso_iris4_vascular_surfacebase' if variant.endswith('base') else 'iso_iris4_vascular_surface', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_lines_only=1.)
        return opts
    if variant in ('iso_iris4_vascular_surface', 'iso_iris4_vascular_surfacebase'):
        opts = variant_options('iso_iris4_vascularbase' if variant.endswith('base') else 'iso_iris4_vascular', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_surface_microtexture=.05)
        return opts
    if variant in ('iso_iris4_vascular', 'iso_iris4_vascularbase'):
        if sid is None:
            raise ValueError('vascular diagnostic requires a sample id')
        from .eye_map import mh_eye
        settings = json.loads((V1 / 'samples' / sid / 'params.json').read_text())['eyes']['settings']
        vascularity = float(mh_eye(settings, 'left')['sclera']['vascularity_intensity'])
        opts = variant_options('iso_iris4_dense_irregularbase' if variant.endswith('base') else 'iso_iris4_dense_irregular', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_vessel_all_strength=vascular_overlay_strength(vascularity))
        return opts
    if variant in ('iso_iris4_dense_irregular', 'iso_iris4_dense_irregularbase'):
        opts = variant_options('iso_iris4_clean_irregularbase' if variant.endswith('base') else 'iso_iris4_clean_irregular', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_dense_vessels=1., sclera_vessel_all_strength=1.)
        return opts
    if variant in ('iso_iris4_clean_irregular', 'iso_iris4_clean_irregularbase'):
        opts = variant_options('iso_iris4_irregularbase' if variant.endswith('base') else 'iso_iris4_irregular', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_clean_base=1.)
        return opts
    if variant in ('iso_iris4_irregular', 'iso_iris4_irregularbase'):
        opts = variant_options('iso_iris4_layeredbase' if variant.endswith('base') else 'iso_iris4_layered', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_irregular_vessels=1., sclera_vessel_all_strength=.5)
        return opts
    if variant in ('iso_iris4_curvy', 'iso_iris4_curvybase'):
        opts = variant_options('iso_iris4_trans05base' if variant.endswith('base') else 'iso_iris4_trans05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], sclera_curvy_vessels=1., sclera_vessel_all_strength=.5)
        return opts
    if variant in ('iso_iris4_framed_layered', 'iso_iris4_side_layered', 'iso_iris4_side_layeredbase'):
        if variant == 'iso_iris4_side_layeredbase':
            opts = variant_options('iso_iris4_adapt_trans05', sid)
            opts['material_overrides'] = dict(opts['material_overrides'], eye_basecolor_only=1., eye_per_side=1.)
        else:
            opts = variant_options('iso_iris4_side_split' if variant == 'iso_iris4_side_layered' else 'iso_iris4_framed_split', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_layered_calibrate=1.)
        return opts
    if variant in ('iso_iris4_framed_split', 'iso_iris4_side_split'):
        opts = variant_options('iso_iris4_framed_n4_surface05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_ue_split=1.)
        if variant == 'iso_iris4_side_split':
            opts['material_overrides']['eye_per_side'] = 1.
        return opts
    if variant in ('iso_iris4_contrast', 'iso_iris4_contrastbase'):
        opts = variant_options('iso_iris4_layeredbase' if variant.endswith('base') else 'iso_iris4_layered', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_adaptive_contrast=1.)
        return opts
    if variant in ('iso_iris4_layered', 'iso_iris4_layeredbase'):
        opts = variant_options('iso_iris4_trans05base' if variant.endswith('base') else 'iso_iris4_trans05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_layered_calibrate=1.)
        return opts
    if variant in ('iso_iris4_radial', 'iso_iris4_radialbase'):
        opts = variant_options('iso_iris4_trans05base' if variant.endswith('base') else 'iso_iris4_trans05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], iris_radial_calibrate=1.)
        return opts
    if variant in ('iso_iris4_side', 'iso_iris4_sidebase', 'iso_iris4_side_radial', 'iso_iris4_side_radialbase'):
        if variant == 'iso_iris4_side_radialbase':
            opts = variant_options('iso_iris4_adapt_trans05', sid)
            opts['material_overrides'] = dict(opts['material_overrides'], eye_basecolor_only=1.)
        else:
            opts = variant_options('iso_iris4_adaptbase' if variant.endswith('base') else 'iso_iris4_framed_n4_surface05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_per_side=1.)
        if 'radial' in variant:
            opts['material_overrides']['iris_radial_calibrate'] = 1.
        return opts
    if variant in ('iso_iris4_surface05', 'iso_iris4_surface10', 'iso_iris4_surface05base', 'iso_iris4_surface10base'):
        opts = variant_options('iso_iris4_trans05base' if variant.endswith('base') else 'iso_iris4_trans05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'],
                                          sclera_surface_microtexture=.05 if 'surface05' in variant else .1)
        return opts
    if variant in ('iso_iris4_split', 'iso_iris4_split_n4', 'iso_iris4_split_sss03'):
        opts = variant_options('iso_iris4_trans05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_ue_split=1.)
        if variant.endswith('n4'):
            opts['material_overrides'].update(unified_sclera_roughness=.12, unified_shell_normal_strength=4.)
        if variant.endswith('sss03'):
            opts['material_overrides']['sclera_sss_weight'] = .3
        return opts
    if variant in ('iso_iris4_micro10', 'iso_iris4_micro20', 'iso_iris4_micro10base', 'iso_iris4_micro20base'):
        opts = variant_options('iso_iris4_trans05base' if variant.endswith('base') else 'iso_iris4_trans05', sid)
        opts['material_overrides'] = dict(opts['material_overrides'],
                                          sclera_microtexture=.1 if 'micro10' in variant else .2)
        return opts
    if variant in ('iso_iris4_framed', 'iso_iris4_framed_trans', 'iso_iris4_framed_trans05',
                   'iso_iris4_framed_n4', 'iso_iris4_framed_n4_sss03',
                   'iso_iris4_framed_n4_surface05', 'iso_iris4_framed_n4_surface05_sss03'):
        if sid is None:
            raise ValueError(f'{variant} requires a sample id')
        fit_path = ROOT / 'tmp/vhuman-mh/eye_isolate/zoom_fit.json'
        fit = json.loads(fit_path.read_text())
        sample = fit.get('samples', {}).get(sid)
        if not sample or not all(side in sample for side in ('left', 'right')):
            raise ValueError(f'{fit_path} has no complete eye-camera fit for {sid}')
        base = ('iso_iris4_adapt_trans05' if variant.endswith('trans05') or '_n4' in variant else
                'iso_iris4_adapt_trans' if variant.endswith('trans') else 'iso_iris4_adapt')
        opts = variant_options(base, sid)
        opts['material_overrides'] = dict(opts['material_overrides'],
                                          eye_zoom_left=float(sample['left']['zoom']),
                                          eye_zoom_right=float(sample['right']['zoom']))
        if '_n4' in variant:
            opts['material_overrides'].update(unified_sclera_roughness=.12, unified_shell_normal_strength=4.)
        if 'surface05' in variant:
            opts['material_overrides']['sclera_surface_microtexture'] = .05
        if variant.endswith('sss03'):
            opts['material_overrides']['sclera_sss_weight'] = .3
        return opts
    if variant in ('iso_iris4_adapt', 'iso_iris4_adaptbase', 'iso_iris4_adapt_trans', 'iso_iris4_adapt_trans05'):
        if sid is None:
            raise ValueError(f'{variant} requires a sample id')
        fit_path = ROOT / 'tmp/vhuman-mh/eye_isolate/tissue_strengths.json'
        fit = json.loads(fit_path.read_text())
        if fit.get('side') != 'left' or sid not in fit.get('strengths', {}):
            raise ValueError(f'{fit_path} has no left-eye tissue fit for {sid}')
        base = ('iso_iris4_calbase' if variant.endswith('base') else
                'iso_iris4_trans05' if variant.endswith('trans05') else
                'iso_iris4_trans1' if variant.endswith('trans') else 'iso_iris4_rectalign')
        opts = variant_options(base, sid)
        opts['material_overrides'] = dict(opts['material_overrides'],
                                          sclera_tissue_strength=float(fit['strengths'][sid]))
        return opts
    isolated = {
        'iso_base': {}, 'iso_vessel1': {'sclera_vessel_strength': 1.},
        'iso_vessel2': {'sclera_vessel_strength': 2.},
        'iso_sss03': {'sclera_sss_weight': .3}, 'iso_sss06': {'sclera_sss_weight': .6},
        'iso_vessel1_sss03': {'sclera_vessel_strength': 1., 'sclera_sss_weight': .3},
        'iso_ue_n1': {'iris_normal_strength': 1., 'cornea_roughness': .075},
        'iso_ue_n05': {'iris_normal_strength': .5, 'cornea_roughness': .075},
        'iso_ue_n1_gain15': {'iris_normal_strength': 1., 'cornea_roughness': .075, 'iris_gain': 1.5},
        'iso_unified': {'eye_unified': 1.},
        'iso_unified_sss03': {'eye_unified': 1., 'sclera_sss_weight': .3},
        'iso_unified_rect': {'eye_unified': 1., 'eye_rect_lights': 1.},
        'iso_unified_weld': {'eye_unified': 1., 'eye_rect_lights': 1.},
        'iso_unified_basecolor': {'eye_unified': 1., 'eye_basecolor_only': 1.},
        'iso_unified_v2': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5},
        'iso_tissue05': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': .5},
        'iso_tissue1': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.},
        'iso_tissue_base': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 1.},
        'iso_iris3': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.},
        'iso_iris3_soft': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                           'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7},
        'iso_iris3_smooth': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                             'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6},
        'iso_iris3_smoothbase': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 1.,
                                 'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6},
        'iso_iris3_cal': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                          'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7,
                          'iris_angular_smoothing': .6, 'iris_calibrate': 1.},
        'iso_iris3_calbase': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 1.,
                              'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6, 'iris_calibrate': 1.},
        'iso_iris4_cal': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                          'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7,
                          'iris_angular_smoothing': .6, 'iris_calibrate': 1.},
        'iso_iris4_calbase': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 1.,
                              'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6, 'iris_calibrate': 1.},
        'iso_iris4_plainbase': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 0.,
                                'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6, 'iris_calibrate': 1.},
        'iso_iris4_rectalign': {'eye_unified': 1., 'eye_rect_lights': 1., 'eye_rect_align': 1.,
                                'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.,
                                'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6, 'iris_calibrate': 1.},
        'iso_iris4_normal4': {'eye_unified': 1., 'eye_rect_lights': 1., 'eye_rect_align': 1.,
                              'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.,
                              'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6, 'iris_calibrate': 1.,
                              'unified_sclera_roughness': .12, 'unified_shell_normal_strength': 4.},
        'iso_iris4_normal8': {'eye_unified': 1., 'eye_rect_lights': 1., 'eye_rect_align': 1.,
                              'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.,
                              'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6, 'iris_calibrate': 1.,
                              'unified_sclera_roughness': .12, 'unified_shell_normal_strength': 8.},
        'iso_iris4_trans05': {'eye_unified': 1., 'eye_rect_lights': 1., 'eye_rect_align': 1.,
                              'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.,
                              'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6,
                              'iris_calibrate': 1., 'sclera_transmission_compensation': .5},
        'iso_iris4_trans1': {'eye_unified': 1., 'eye_rect_lights': 1., 'eye_rect_align': 1.,
                             'sclera_vessel_all_strength': .5, 'sclera_tissue_strength': 1.,
                             'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6,
                             'iris_calibrate': 1., 'sclera_transmission_compensation': 1.},
        'iso_iris4_trans05base': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 1.,
                                  'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6,
                                  'iris_calibrate': 1., 'sclera_transmission_compensation': .5},
        'iso_iris4_trans1base': {'eye_unified': 1., 'eye_basecolor_only': 1., 'sclera_tissue_strength': 1.,
                                 'iris_blend_softness_floor': .7, 'iris_angular_smoothing': .6,
                                 'iris_calibrate': 1., 'sclera_transmission_compensation': 1.},
        'iso_iris4_sss03': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                            'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7,
                            'iris_angular_smoothing': .6, 'iris_calibrate': 1., 'sclera_sss_weight': .3},
        'iso_iris4_sss07': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                            'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7,
                            'iris_angular_smoothing': .6, 'iris_calibrate': 1., 'sclera_sss_weight': .7},
        'iso_iris4_sss07x3': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                              'sclera_tissue_strength': 1., 'iris_blend_softness_floor': .7,
                              'iris_angular_smoothing': .6, 'iris_calibrate': 1., 'sclera_sss_weight': .7,
                              'unified_sss_radius_scale': 3.},
        'iso_sclera_r12': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                           'sclera_tissue_strength': 1., 'unified_sclera_roughness': .12},
        'iso_sclera_r25': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                           'sclera_tissue_strength': 1., 'unified_sclera_roughness': .25},
        'iso_sclera_normal': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5,
                              'sclera_tissue_strength': 1., 'unified_sclera_roughness': .12, 'unified_shell_normal_strength': 1.},
        'iso_unified_rect_sss03': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_sss_weight': .3},
        'iso_unified_all025': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .25},
        'iso_unified_all05': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': .5},
        'iso_unified_all1': {'eye_unified': 1., 'eye_rect_lights': 1., 'sclera_vessel_all_strength': 1.},
    }
    if variant in isolated:
        opts = variant_options('combo_is0', sid)
        opts['material_overrides'] = dict(opts['material_overrides'], eye_only=1., eye_zoom=2.5, **isolated[variant])
        return opts
    if variant == 'mat_rmh_c0':
        if sid is None:
            raise ValueError('mat_rmh_c0 needs sid')
        r = json.loads((V1 / 'samples' / sid / 'params.json').read_text())['skin']['roughness']
        return dict(VARIANTS['normal'], material_overrides=dict(roughness_scale=1.25 * r / MH_ROUGHNESS_MEAN, skin_coat=0.))
    if variant in VARIANTS:
        return dict(VARIANTS[variant])
    if variant.startswith('sw_'):
        for param in SWEEP:
            if variant.startswith(f'sw_{param}_'):
                value = float(variant[len(f'sw_{param}_'):])
                opts = dict(VARIANTS['normal'])
                if param in RENDER_ARGS:
                    opts[param] = value
                else:
                    opts['material_overrides'] = {param: value}
                return opts
    if variant in ('combo', 'combo_is0', 'combo_is0_gain15', 'combo_is0_gain25'):
        # 2026-11-05 winners together: per-identity roughness + coat 0 (mat_rmh_c0) + MH eye placement (ew_eye_place),
        # sclera x.85, eye_map v2; combo_is0 also turns the iris's own specular off
        mo = dict(variant_options('mat_rmh_c0', sid)['material_overrides'], **variant_options('ew_eye_place', sid)['material_overrides'])
        mo['sclera_gain'] = .85        # item 3: sclera x.85 (eye dE -.74, 32/35 eyes, 12/12 heads)
        if variant != 'combo':
            mo['iris_specular'] = 0.
        if variant in ('combo_is0_gain15', 'combo_is0_gain25'):
            mo['iris_gain'] = 1.5 if variant.endswith('15') else 2.5
        return dict(VARIANTS['normal_eyes2'], material_overrides=mo)
    if variant == 'ew_eye_place':
        if sid is None:
            raise ValueError('ew_eye_place needs sid')
        off = eye_place_offsets(sid)
        return dict(VARIANTS['normal_eyes2'], material_overrides={f'eye_offset_{s}_m': off[s] for s in ('left', 'right')})
    if variant == 'ew_shadow0_irisspec0':
        return dict(VARIANTS['normal_eyes2'], material_overrides=dict(cornea_shadow=0., iris_specular=0.))
    if variant == 'ew_shadow0_gain15':
        return dict(VARIANTS['normal_eyes2'], material_overrides=dict(cornea_shadow=0., iris_gain=1.5))
    if variant.startswith('c_'):
        # c_<param>_<value>: the default 'combo' + one setting (2026-11-06 follow-ups; skin RENDER_ARGS as render arguments)
        for param in sorted((*EYE_SWEEP, *EYE_EXTRA_PARAMS, *SWEEP, *COMBO_EXTRA_PARAMS), key=len, reverse=True):
            if variant.startswith(f'c_{param}_'):
                opts = variant_options('combo', sid); value = float(variant[len(f'c_{param}_'):])
                if param in RENDER_ARGS:
                    opts[param] = value
                else:
                    opts['material_overrides'] = dict(opts['material_overrides'], **{param: value})
                return opts
    if variant.startswith('ew_'):
        for param in (*EYE_SWEEP, *EYE_EXTRA_PARAMS):
            if variant.startswith(f'ew_{param}_'):
                return dict(VARIANTS['normal_eyes2'], material_overrides={param: float(variant[len(f'ew_{param}_'):])})
    raise ValueError(f'unknown variant {variant!r}')


def sweep(env='vhstudio', score=False):
    """score=False: render every sweep setting (GPU; finished views are skipped). score=True: score each setting and the
    'normal' baseline against the UE references (run CPU-only, HIP_VISIBLE_DEVICES=) and rank by skin LPIPS."""
    variants = [sweep_variant(p, v) for p, values in SWEEP.items() for v in values]
    if not score:
        for v in variants:
            for sid in SWEEP_IDS:
                print(v, sid, render_sample(sid, SWEEP_CAMERAS, v), flush=True)
        return None
    rows = {v: report(SWEEP_IDS, SWEEP_CAMERAS, env, v, write_summary=False) for v in ['normal'] + variants}
    def mean(summary, key):
        vals = [c[key] for c in summary.values() if isinstance(c.get(key), (int, float))]
        return float(np.mean(vals)) if vals else None
    table = {v: dict(lpips=mean(r, 'lpips'), dists=mean(r, 'dists'), delta_e=mean(r, 'delta_e'), gain=mean(r, 'cycles_to_ue_gain'))
             for v, r in rows.items()}
    ranked = sorted(table, key=lambda v: table[v]['lpips'] if table[v]['lpips'] is not None else 9)
    out = dict(env=env, ids=list(SWEEP_IDS), cameras=list(SWEEP_CAMERAS), sweep={k: list(v) for k, v in SWEEP.items()},
               table=table, ranked_by_lpips=ranked, per_camera=rows)
    (COMPARE_ROOT / f'sweep_{env}.json').write_text(json.dumps(out, indent=1) + '\n')
    return out


# Confirmation of the sweep's candidates (2026-11-04) on all comparison heads and the skin-heavy views.
CONFIRM = ('sw_roughness_scale_1.25', 'sw_skin_coat_0', 'mat_r125_c0')
CONFIRM_CAMERAS = ('front', 'yaw_p40', 'yaw_m40', 'yaw_p90', 'yaw_m90', 'mouth')
# Ear experiment (2026-11-04): the MH normal regressed ear views on 9/12 heads; fade it on the GNM ears.
EYE_SET = dict(variants=('normal_eyes', 'normal_eyes2'), cameras=('eye_left', 'eye_right', 'front', 'yaw_p40', 'yaw_m40'))
EYE_SWEEP_SET = dict(variants=EYE_SWEEP_VARIANTS, cameras=EYE_SWEEP_CAMERAS, baseline='normal_eyes2')
# 2026-11-05: cornea IOR 1.0 = an invisible cornea (no refraction, no reflection): is the cornea veil the eye dE gap?
EYE_IOR1_SET = dict(variants=('ew_cornea_ior_1',), cameras=EYE_SWEEP_CAMERAS, baseline='normal_eyes2')
# 2026-11-05: iris texture brightness (the rendered iris reads grey/dark vs UE): base colour x .7 / 1.5 / 2.5
EYE_IRIS_SET = dict(variants=tuple(eye_variant('iris_gain', g) for g in (.7, 1.5, 2.5)), cameras=EYE_SWEEP_CAMERAS,
                    baseline='normal_eyes2')
# 2026-11-05: iris saturation (Cycles irises read grey vs UE's brown/green/blue): HSV saturation x 1.5 / 2 / 3
EYE_SAT_SET = dict(variants=tuple(eye_variant('iris_sat', s) for s in (1.5, 2, 3)), cameras=EYE_SWEEP_CAMERAS,
                   baseline='normal_eyes2')
# 2026-11-05: the iris is lit only through the glass cornea (caustic paths; Cycles' shadow rays stop at glass), so it
# renders warm/grey from skin bounce. cornea_shadow 0 = cornea + tear film cast no shadows (iris gets direct light);
# + iris_gain 1.5 (the brightness test's best).
# 2026-11-05: GNM eye joints sit ~1.9 mm above (and ~.9 mm medial of) the MetaHuman eye centres; ew_eye_place moves
# the eyeballs by the per-head x/y offset (head/eye_place_offset.json, write_eye_place_offsets).
EYE_PLACE_SET = dict(variants=('ew_eye_place',), cameras=EYE_SWEEP_CAMERAS, baseline='normal_eyes2')


def write_eye_place_offsets(sid, scene_assets):
    """head/eye_place_offset.json: per side [dx, dy, 0] (m) moving the Cycles iris centre onto the MetaHuman eye centre
    (camera target) in x/y; scene_assets = a staged base's scene_assets.npz (scene frame = vhuman + candidate shift)."""
    cams = json.loads((V1 / 'samples' / sid / 'cameras.json').read_text())
    cand = build_candidate(sid)
    shift = np.asarray(json.loads((cand / 'manifest.json').read_text())['geometry']['metahuman_pseudo_candidate']['translation_m'])
    z = np.load(scene_assets)
    off = {}
    for side in ('left', 'right'):
        d = np.asarray(cams['targets'][f'eye_{side}']) - (z[f'{side}_iris_positions'].mean(0) - shift)
        off[side] = [float(d[0]), float(d[1]), 0.]
    (COMPARE_ROOT / sid / 'head' / 'eye_place_offset.json').write_text(json.dumps(off, indent=1) + '\n')
    return off


def eye_place_offsets(sid, root=None):
    """head/eye_place_offset.json, written on first use: stages a CPU-only eye_map v2 base (offline_render stage_only, no
    Blender) under tmp/vhuman-mh/eye_place/<sid> and measures the iris centres in its scene_assets.npz."""
    f = COMPARE_ROOT / sid / 'head' / 'eye_place_offset.json'
    if f.is_file():
        return json.loads(f.read_text())
    from ..reconstruction.offline_render import render
    base = Path(root or Path(__file__).resolve().parents[3] / 'tmp/vhuman-mh/eye_place') / sid
    if not (base / 'scene_assets.npz').is_file():
        if base.exists():
            shutil.rmtree(base)
        opts = dict(RENDER, **variant_options('normal')); opts.pop('preset'); opts.pop('samples'); opts.pop('material_overrides', None)
        render(build_candidate(sid), base, device='cpu', preset='final', stage_only=True, head_fit=write_eye_fit(sid, 2), **opts)
    return write_eye_place_offsets(sid, base / 'scene_assets.npz')


# item 3: sclera texture saturation (red-veined MH sclera renders solid pink) and brightness
EYE_SCLERA_SET = dict(variants=('ew_sclera_sat_0.5', 'ew_sclera_sat_0', 'ew_sclera_gain_0.85', 'ew_sclera_gain_1.15'),
                      cameras=EYE_SWEEP_CAMERAS, baseline='normal_eyes2')
# the iris albedo is ~.03 linear, so its own F0 ~.04 reflection of the studio sky greys it out (a real iris sits under
# the aqueous humour: almost no specular of its own); iris Specular IOR Level 0, alone and with cornea_shadow 0
EYE_IRISSPEC_SET = dict(variants=('ew_iris_specular_0', 'ew_shadow0_irisspec0'), cameras=EYE_SWEEP_CAMERAS, baseline='normal_eyes2')
EYE_SHADOW_SET = dict(variants=('ew_cornea_shadow_0', 'ew_shadow0_gain15'), cameras=EYE_SWEEP_CAMERAS, baseline='normal_eyes2')
UE_SET = dict(variants=('ue_sss25', 'ue_sss50', 'ue_sss100', 'ue_spec', 'ue_match', 'ue_match_spec'), cameras=('front', 'yaw_p40', 'yaw_m40'))
UE_CONFIRM_SET = dict(variants=('ue_match', 'ue_match_spec', 'mat_r125_c0'), cameras=CONFIRM_CAMERAS)
COMBO_SET = dict(variants=('combo', 'combo_is0'), cameras=CONFIRM_CAMERAS + ('eye_left', 'eye_right'))   # item 8, vs normal
# 2026-11-06 goal (goal-vhuman-next.md), all vs the default 'combo':
# item 1 iris hue diagnostics: camera rays skip the cornea/tear film; iris = emission of its texture (no shading)
IRIS_DIAG_SET = dict(variants=('c_cornea_camera_0', 'c_iris_emit_1'), cameras=EYE_SWEEP_CAMERAS, baseline='combo')
IRIS_FILL_SET = dict(variants=('c_iris_emission_strength_0.25', 'c_iris_emission_strength_0.5',
                               'c_iris_emission_strength_1'), cameras=EYE_SWEEP_CAMERAS, baseline='combo')
IRIS_FILL_CONFIRM_SET = dict(variants=('c_iris_emission_strength_0.5', 'c_iris_emission_strength_1'),
                             cameras=EYE_SWEEP_CAMERAS, baseline='combo')
# Alternate numeric spellings preserve the pilot while repeating those four heads without another worker job running.
IRIS_FILL_REPEAT_SET = dict(variants=('c_iris_emission_strength_0.50', 'c_iris_emission_strength_1.0'),
                            cameras=EYE_SWEEP_CAMERAS, baseline='combo')
IRIS_PHYSICAL_SET = dict(variants=('combo_is0_gain15', 'combo_is0_gain25'), cameras=EYE_SWEEP_CAMERAS, baseline='combo')
# item 4 skin re-check on the new baseline (SSS scale .375 = x.75 of .5)
SKIN_RECHECK_SET = dict(variants=('c_specular_scale_0.75', 'c_specular_scale_1.25', 'c_subsurface_scale_0.375', 'c_skin_normal_strength_1.5'),
                        cameras=CONFIRM_CAMERAS, baseline='combo')
# item 5 ears dE: ears mask roughness unscaled (x1) / x1.1 instead of the per-identity scale; combo vs normal on ear cameras too
EAR_ROUGH_SET = dict(variants=('combo', 'c_ear_roughness_scale_1', 'c_ear_roughness_scale_1.1'),
                     cameras=('ear_left', 'ear_right', 'yaw_p90', 'yaw_m90', 'front'), baseline='normal')
# item 7 wider confirm: the default on render_ids[::5] (24 heads; disk-limited), vs normal
WIDE_SET = dict(variants=('combo',), cameras=CONFIRM_CAMERAS + ('eye_left', 'eye_right'))
EYE_WIDE_SET = dict(variants=('combo',), cameras=EYE_SWEEP_CAMERAS, baseline='normal')
RMH_SET = dict(variants=('mat_rmh_c0',), cameras=CONFIRM_CAMERAS)
EAR_SSS_SET = dict(variants=('ear_sss2', 'ear_sss4'), cameras=('ear_left', 'ear_right', 'yaw_p90', 'yaw_m90', 'front'))   # item 7: ear thin-part transmission (ear cameras)
DUAL_SET = dict(variants=('mat_r125_dual',), cameras=CONFIRM_CAMERAS, baseline='mat_r125_c0')   # item 5: UE dual lobes   # 2026-11-05: per-identity roughness (item 6)
EAR_SET = dict(variants=('', 'normal_ear0', 'normal_ear50'), cameras=('ear_left', 'ear_right', 'yaw_p90', 'yaw_m90', 'front'))


def confirm(ids, env='vhstudio', score=False, profile='full', variants=CONFIRM, cameras=CONFIRM_CAMERAS, name='confirm',
            baseline='normal'):
    """score=False: render CONFIRM x ids x CONFIRM_CAMERAS (GPU). score=True: per-view paired deltas vs 'normal'
    (LPIPS / DISTS / dE), means, and how many views each variant improves -> compare_v1/confirm_<env>.json.
    profile 'fast': score the Windows CPU renders (win_cycles, 512 px / 32 spp, 'normal' included) against each other
    -> confirm_<env>__fast.json; a fast variant is only ever paired with the fast baseline.
    variants/cameras/name: other experiments with the same pairing (EAR_SET -> ears_<env>...json); ear_* metrics
    (parser ear labels only) are compared too when present."""
    if not score:
        for v in variants:
            for sid in ids:
                print(v, sid, render_sample(sid, cameras, v), flush=True)
        return None
    variants = tuple(v for v in variants if v != baseline)
    rows = {v: report(ids, cameras, env, v, write_summary=False, profile=profile) for v in (baseline,) + variants}
    suffix = f'_{env}' if env != 'studio' else ''
    psuf = '' if profile == 'full' else f'__{profile}'
    def load(sid, v):
        path = COMPARE_ROOT / sid / f"compare{suffix}{'_' + v if v else ''}{psuf}.json"
        return json.loads(path.read_text()) if path.is_file() else {}
    per = {v: {sid: load(sid, v) for sid in ids} for v in (baseline,) + variants}
    out = dict(env=env, profile=profile, ids=list(ids), cameras=list(cameras), baseline=baseline, variants={}, per_camera=rows)
    for v in variants:
        d = {k: [] for k in ('lpips', 'dists', 'delta_e') + REGION_KEYS}
        by_id = {}
        for sid in ids:
            for cam in cameras:
                a, b = per[baseline][sid].get(cam), per[v][sid].get(cam)
                if not a or not b or a.get('lpips') is None or b.get('lpips') is None:
                    continue
                for k in d:
                    if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)):
                        d[k].append(b[k] - a[k])
                by_id.setdefault(sid, []).append(b['lpips'] - a['lpips'])
        out['variants'][v] = dict(
            n=len(d['lpips']), **{f'n_{r}': len(d[f'{r}_lpips']) for r in REGION_METRICS if d[f'{r}_lpips']}, **{f'mean_d{k}': float(np.mean(x)) for k, x in d.items() if x},
            **{f'improved_{k}': int(np.sum(np.asarray(x) < 0)) for k, x in d.items() if x},
            heads_improved_lpips=int(sum(np.mean(x) < 0 for x in by_id.values())), per_head_dlpips={k: float(np.mean(x)) for k, x in by_id.items()})
    (COMPARE_ROOT / f'{name}_{env}{psuf}.json').write_text(json.dumps(out, indent=1) + '\n')
    return out


def write_eye_fit(sid, version=None):
    """head/fit_mh_eyes[_v<n>].json: the template fit with eye_params mapped from this sample's MetaHuman eyes (eye_map;
    version None = eye_map.VERSION)."""
    from .eye_map import VERSION, params_for
    version = VERSION if version is None else version
    head = COMPARE_ROOT / sid / 'head'
    fit = json.loads((head / 'fit.json').read_text())
    p, rec = params_for(sid, 'left', version)
    fit['eye_params'] = p
    fit['eye_params_source'] = dict(method='metahuman.eye_map', version=version, sample=sid, side='left',
                                    reproduction_delta_e=rec['reproduction_delta_e'])
    path = head / ('fit_mh_eyes.json' if version == 1 else f'fit_mh_eyes_v{version}.json')
    path.write_text(json.dumps(fit, indent=1) + '\n')
    return path


def render_sample(sid, cameras=CAMERAS, variant=DEFAULT_VARIANT):
    if variant in ('peri_profile','peri_profile2','peri_profile3','peri_profile4','peri_profile5','peri_profile6','peri_profile7','peri_profile8','peri_profile5_temporal'):
        # The layered-eye profile needs the per-eye assets from the persistent
        # staging path, including their source/version checks.
        from .win_cycles import render_local
        render_local([sid], [variant], cameras, 'full', root_name='peri_profile_local', device='hip')
        return [name for name in cameras if
                (COMPARE_ROOT / sid / f'cycles_{variant}' / name / 'render_result.json').is_file()]
    from ..reconstruction.offline_render import render
    cand = build_candidate(sid)
    shift = np.asarray(json.loads((cand / 'manifest.json').read_text())['geometry']['metahuman_pseudo_candidate']['translation_m'])
    cams = json.loads((V1 / 'samples' / sid / 'cameras.json').read_text())['cameras']
    done = []
    for name in cameras:
        out = COMPARE_ROOT / sid / ('cycles' + (f'_{variant}' if variant else '')) / name
        if (out / 'render_result.json').is_file():
            done.append(name); continue
        if out.exists():
            shutil.rmtree(out)
        v = cams[name]['vhuman']
        explicit = dict(origin=(np.asarray(v['origin']) + shift).tolist(), rotation=v['rotation'], focal_px=v['focal_px'], size=v['size'])
        opts = dict(RENDER, **variant_options(variant, sid)); preset = opts.pop('preset'); samples = opts.pop('samples')
        opts['material_overrides']=dict(opts.get('material_overrides') or {})
        opts['material_overrides'].setdefault('skin_lighting_profile',0.)
        if eye_version(variant):
            opts['head_fit'] = write_eye_fit(sid, eye_version(variant))
        render(cand, out, device='hip', preset=preset, samples=samples, resolution=int(v['size'][0]), explicit_camera=explicit,
               hard_limit_mib=14336, **opts)
        done.append(name)
    return done


REGION_METRICS = {'ear': (('ear_', 'yaw_p90', 'yaw_m90'), ('left_ear', 'right_ear')),
                  'eyes': (('eye_', 'front'), ('left_eye', 'right_eye')),
                  # periocular window: eyes + brows with a wide margin (lids, canthi, lashes, brow band); LPIPS/DISTS score
                  # the whole window, delta E the eye+brow labels
                  'periocular': (('eye_',), ('left_eye', 'right_eye', 'left_brow', 'right_brow'))}
REGION_MARGIN = {'periocular': .45}
REGION_KEYS = tuple(f'{r}_{m}' for r in REGION_METRICS for m in ('lpips', 'dists', 'delta_e'))


def box_down(x, size):
    """Box-downsample an HxWxC image to size x size (integer factor); unchanged when it already has that size."""
    if x.shape[:2] == (size, size):
        return x
    f = x.shape[0] // size
    if f < 1 or x.shape[0] != f * size or x.shape[1] != f * size:
        raise ValueError(f'{x.shape[:2]} is not an integer multiple of {size}')
    return x.reshape(size, f, size, f, -1).mean((1, 3))


_PARSER = None


def report(ids, cameras=CAMERAS, env='studio', variant=DEFAULT_VARIANT, write_summary=True, profile='full'):
    """Score Cycles vs UE per view. Per-head compare<suffix>.json is merged (cameras not scored here are kept), so
    subset runs (sweep, confirm: write_summary=False) never drop results; summary<suffix>.json only from full runs.
    profile != 'full' reads win_cycles' <variant dir>__<profile> renders and box-downsamples the UE references to their size."""
    from .win_cycles import variant_dir
    from ..face_parsing import FaceParser
    from ..reconstruction import ab_metrics as am
    global _PARSER
    if _PARSER is None:
        _PARSER = FaceParser()   # cached: batch scoring of many variants in one process
    parser = _PARSER; rows = {}
    suffix = ('' if env == 'studio' else f'_{env}') + (f'_{variant}' if variant else '') + ('' if profile == 'full' else f'__{profile}')
    for sid in ids:
        rec = {}
        for name in cameras:
            c = COMPARE_ROOT / sid / variant_dir(variant, profile) / name / 'beauty.exr'
            ue = V1 / 'samples' / sid / 'renders' / f'{name}__{env}.exr'
            ub = V1 / 'samples' / sid / 'renders' / f'{name}__basecolor.exr'
            if not (c.is_file() and ue.is_file()):
                continue
            cy = read_exr(c); u = read_exr(ue)[..., :3]; ubc = read_exr(ub)[..., :3]
            u, ubc = box_down(u, cy.shape[0]), box_down(ubc, cy.shape[0])
            um = ubc.max(-1) > 1e-4
            cm = cy[..., 3] > .5 if cy.shape[-1] == 4 else cy[..., :3].max(-1) > 1e-4
            rows_c = np.flatnonzero(cm.any(1))
            band = np.zeros_like(cm)
            if len(rows_c):
                band[rows_c.min():rows_c.max() + 1] = True
            inter = (cm & um & band).sum(); union = ((cm | um) & band).sum()
            both = cm & um
            gain = float(np.median(u[both].mean(-1)) / max(np.median(cy[..., :3][both].mean(-1)), 1e-6)) if both.any() else 1.
            disp = lambda x: np.uint8(np.clip(np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - .055), 0, 1) * 255 + .5)
            k = .6 / max(float(np.percentile(u[um], 95)), 1e-6) if um.any() else 1.
            a, b = disp(u * k), disp(cy[..., :3] * gain * k)
            r = am.compare_region(a, b, parser, ['skin', 'nose'], aligned=True)
            r.pop('crops', None)
            rec[name] = dict(silhouette_iou_head_rows=float(inter / max(union, 1)), cycles_to_ue_gain=gain,
                             lpips=r.get('lpips'), dists=r.get('dists'), delta_e=(r.get('delta_e') or {}).get('mean'), status=r['status'])
            for key, (prefixes, labels) in REGION_METRICS.items():      # region-only scores (parser labels) on its views
                if name.startswith(prefixes):
                    e = am.compare_region(a, b, parser, list(labels), aligned=True, margin=REGION_MARGIN.get(key, .25))
                    rec[name].update({f'{key}_lpips': e.get('lpips'), f'{key}_dists': e.get('dists'),
                                      f'{key}_delta_e': (e.get('delta_e') or {}).get('mean'), f'{key}_status': e['status']})
            Image.fromarray(np.concatenate([a, b], 1)).save(COMPARE_ROOT / sid / f'{name}_ue{suffix}_cycles.png')
        rows[sid] = rec
        path = COMPARE_ROOT / sid / f'compare{suffix}.json'
        merged = json.loads(path.read_text()) if path.is_file() else {}
        merged.update(rec)
        path.write_text(json.dumps(merged, indent=1) + '\n')
    summary = {}
    for name in cameras:
        vals = [rows[s][name] for s in rows if name in rows[s]]
        if vals:
            summary[name] = {k: float(np.nanmean([v[k] for v in vals if isinstance(v.get(k), (int, float))] or [np.nan]))
                             for k in ('silhouette_iou_head_rows', 'cycles_to_ue_gain', 'lpips', 'dists', 'delta_e') + REGION_KEYS
                             if any(isinstance(v.get(k), (int, float)) for v in vals)} | dict(n=len(vals))
    if write_summary:
        (COMPARE_ROOT / f'summary{suffix}.json').write_text(json.dumps(dict(ids=list(rows), env=env, variant=variant, cameras=summary), indent=1) + '\n')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--ids', default=''); ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--cameras', default=','.join(CAMERAS)); ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--variant', default=DEFAULT_VARIANT, help=f'Cycles render variant (default {DEFAULT_VARIANT}; \'\' = original): ' + ', '.join(VARIANTS) + ', or sw_<param>_<value> (sweep)')
    ap.add_argument('--confirm', action='store_true', help='render (or with --report: score) the CONFIRM variants on the selected ids x CONFIRM_CAMERAS')
    ap.add_argument('--sweep', action='store_true', help='material sweep renders (SWEEP x SWEEP_IDS x SWEEP_CAMERAS); with --report: score and rank them')
    ap.add_argument('--update-normal', action='store_true', help='write the converted MH normal into existing pseudo-candidates')
    ap.add_argument('--ears', action='store_true', help='score the EAR_SET experiment (normal_ear* vs normal; renders via win_cycles)')
    ap.add_argument('--eyes', action='store_true', help='score the EYE_SET experiment (MH eye mapping v1/v2 vs normal)')
    ap.add_argument('--ue-match', action='store_true', help='score the UE_SET experiment (UE-derived SSS/specular vs normal)')
    ap.add_argument('--eye-sweep', action='store_true', help='score the EYE_SWEEP experiment (ew_* eye optics vs normal_eyes2)')
    ap.add_argument('--profile', default='full', choices=('full', 'fast'), help="with --confirm --report: 'fast' scores win_cycles' 512 px / 32 spp renders")
    ap.add_argument('--ue-env', default='studio', help="UE reference lighting: studio (MetaHuman Studio) or vhstudio (calibrated vhuman rig)")
    a = ap.parse_args()
    render_ids = sorted(json.loads((V1 / 'sampling.json').read_text())['render_ids'])
    ids = a.ids.split(',') if a.ids else render_ids[::a.every]
    cams = tuple(a.cameras.split(','))
    if a.sweep:
        out = sweep(a.ue_env, score=a.report)
        for v in (out or {}).get('ranked_by_lpips', []):
            print(v, json.dumps(out['table'][v]))
        return
    if a.ears or a.eyes or a.eye_sweep or a.ue_match:
        name, exp = (('ears', EAR_SET) if a.ears else ('eyes', EYE_SET) if a.eyes else ('ue_match', UE_SET) if a.ue_match
                     else ('eye_sweep', EYE_SWEEP_SET))
        out = confirm(a.ids.split(',') if a.eye_sweep and a.ids else EYE_SWEEP_IDS if a.eye_sweep else ids,
                      a.ue_env, score=True, profile=a.profile, name=name, **exp)
        for v, r in out['variants'].items():
            print(v, json.dumps({k: x for k, x in r.items() if k != 'per_head_dlpips'}))
        return
    if a.confirm:
        out = confirm(ids, a.ue_env, score=a.report, profile=a.profile)
        for v, r in (out or {}).get('variants', {}).items():
            print(v, json.dumps({k: x for k, x in r.items() if k != 'per_head_dlpips'}))
        return
    if a.report:
        print(json.dumps(report(ids, cams, a.ue_env, a.variant), indent=1)); return
    if a.update_normal:
        for sid in ids:
            print(sid, 'normal valid', update_normal(sid), flush=True)
        return
    for sid in ids:
        if a.build_only:
            print(sid, build_candidate(sid, force=True), flush=True); continue
        print(sid, render_sample(sid, cams, a.variant), flush=True)


if __name__ == '__main__':
    main()
