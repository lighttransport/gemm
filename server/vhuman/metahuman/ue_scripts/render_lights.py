# One-light-at-a-time captures of MetaHuman looks for the skin-colour model (runs inside UE; jobs: ../estimator_jobs.py,
# host side: ../estimator_pack.py, which also starts this script).
# usage (via launch.py): render_lights.py <batch.json>
#   batch = {"jobs": jobs.json, "ids": [look ids], "raw": folder, "result": file, "max_seconds": 780, "additivity": {look id: [cameras]}}
# Writes <raw>/<look>/<camera>.exr   4 x 4 tiles: L00..L13 (scene-linear, one light on); the last camera's tile 14 is L00 of the
#                                    first camera once more, taken at the end: shows whether anything changed on the way
#        <raw>/<look>/maps.exr       5 x 4 tiles, one row per camera: base colour, UE world normal, base colour with coded paint,
#                                    skin matte, hair matte (the first four without hair)
#        <raw>/<look>/record.json    {ok, files, seconds, ...} or {ok: false, error}; a look with ok is skipped
# Tiles that a look does not use keep old pixels.
#
# How the images are made
#   lit      SceneCapture2D with SCS_SceneColorHDR: the lit scene colour with subsurface scattering, hair and hair shadows but
#            before every post effect (no exposure, bloom, tone curve or temporal filter), so images of single lights add up.
#            Rendered at twice the size and averaged 2 x 2 on the GPU.
#   lights   Virtual shadow maps blur a shadow edge from one shadow map per light, which is only right for small emitters.
#            Large emitters are therefore split into n x n smaller ones, rendered in groups of at most 12 (UE drops shadows
#            beyond 16 lights per pixel) and added up in the render target (SCCM_Additive).
#   blockers boxes and balls with a material that is invisible to cameras but solid in shadow maps (Shadow Pass Switch). They
#            exist only while their own light is captured.
#   mattes   all lights off, every surface replaced by a plain emissive material: hair strands keep their coverage and
#            sorting, so red = facial hair, green = scalp hair, blue = everything else, and the sum is the alpha. A second
#            matte without hair separates skin (red) from eyes, teeth and wetness (green) and clothes and body (blue).
#   paint    MetaHuman also paints brows, stubble and a scalp cap into the skin colour under the strands. The base colour and
#            normal passes switch that paint off. One more base colour pass has it in pure red (facial) and green (scalp):
#            together with the clean base colour that gives its coverage, which the host adds to the hair masks.
import json
import math
import os
import time
import traceback

import unreal

import gen_batch as gb
import mh_common as mh
import render_batch as rb

PKG = '/Game/MHGen/Estimator'
GROOMS = '/MetaHumanCharacter/Optional/Grooms/Bindings'
FOLDER = dict(Hair='Hair', Eyebrows='Eyebrows', Eyelashes='Eyelashes', Beard='Beards', Mustache='Mustaches')
OUTFITS = '/MetaHumanCharacter/Optional/Clothing'
FACIAL = ('Eyebrows', 'Eyelashes', 'Beard', 'Mustache', 'Peachfuzz')
SRC, MODE = unreal.SceneCaptureSource, unreal.SceneCaptureCompositeMode
MEL, MP = unreal.MaterialEditingLibrary, unreal.MaterialProperty
LIB = unreal.RenderingLibrary
GRID = 4                        # tiles per side of a camera's atlas
MAPS = ('albedo', 'normal', 'paint', 'skin', 'hair')        # columns of maps.exr
GROUP = 12                      # emitters per capture
PAINTED = dict(Hair=(0., 1., 0.), Eyebrows=(1., 0., 0.), Beard=(1., 0., 0.), Mustache=(1., 0., 0.))       # slots with a painted layer, code colour
SETTLE_S, SETTLE_TICKS = 1.5, 40
VRAM_LIMIT_GIB = 13.5
CVARS = {
    'r.Shadow.Virtual.Enable': 1,
    'r.Shadow.Virtual.SMRT.RayCountLocal': 16, 'r.Shadow.Virtual.SMRT.SamplesPerRayLocal': 12,
    'r.Shadow.Virtual.SMRT.MaxRayAngleFromLight': .15,
    'r.HairStrands.Visibility.MSAA.SamplePerPixel': 8,
    'r.Streaming.FullyLoadUsedTextures': 1,
    'r.DynamicGlobalIlluminationMethod': 0, 'r.ReflectionMethod': 0, 'r.Lumen.HardwareRayTracing': 0,
}


def vec(p, k=1.):
    """vhuman (x left, y up, z facing) -> UE vector (x left, y facing, z up), times k."""
    return unreal.Vector(p[0]*k, p[2]*k, p[1]*k)


def vram_gib():
    """Used memory of the first card above 8 GB (sysfs); 0 if it cannot be read."""
    import glob
    for d in sorted(glob.glob('/sys/class/drm/card*/device')):
        try:
            if int(open(f'{d}/mem_info_vram_total').read()) > 8 << 30:
                return int(open(f'{d}/mem_info_vram_used').read())/2**30
        except OSError:
            continue
    return 0.


# --- materials ----------------------------------------------------------------------------------------------------------------

def _material(name, build):
    path = f'{PKG}/{name}'
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.load_asset(path)
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, PKG, unreal.Material, unreal.MaterialFactoryNew())
    build(mat); MEL.recompile_material(mat); unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def _constant(mat, value, y=0):
    c = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, y); c.set_editor_property('r', value)
    return c


def _usage(mat, *names):
    for n in names:
        mat.set_editor_property('used_with_'+n, True)


def _blocker(mat):
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); mat.set_editor_property('two_sided', True)
    s = MEL.create_material_expression(mat, unreal.MaterialExpressionShadowReplace, -200, 0)
    MEL.connect_material_expressions(_constant(mat, 0.), '', s, 'Default')
    MEL.connect_material_expressions(_constant(mat, 1., 200), '', s, 'Shadow')
    MEL.connect_material_property(s, '', MP.MP_OPACITY_MASK)


def _matte(mat, hair):
    v = MEL.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -400, 0)
    v.set_editor_property('parameter_name', 'Matte')
    if hair:
        mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_HAIR); _usage(mat, 'hair_strands')
        MEL.connect_material_property(_constant(mat, 0., 300), '', MP.MP_BASE_COLOR)
    else:
        mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_UNLIT); _usage(mat, 'skeletal_mesh', 'morph_targets', 'clothing')
    MEL.connect_material_property(v, 'RGB', MP.MP_EMISSIVE_COLOR)


def _hidden(mat):
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); _usage(mat, 'skeletal_mesh', 'morph_targets')
    MEL.connect_material_property(_constant(mat, 0.), '', MP.MP_OPACITY_MASK)


def _card(mat):
    MEL.connect_material_property(_constant(mat, 1.), '', MP.MP_BASE_COLOR)
    MEL.connect_material_property(_constant(mat, 1., 200), '', MP.MP_ROUGHNESS)
    MEL.connect_material_property(_constant(mat, 0., 400), '', MP.MP_SPECULAR)


def make_materials(world):
    parent = dict(hair=_material('M_MatteHair', lambda m: _matte(m, True)), surface=_material('M_MatteSurface', lambda m: _matte(m, False)))
    out = dict(blocker=_material('M_Blocker', _blocker), hidden=_material('M_Hidden', _hidden), card=_material('M_WhiteCard', _card))
    for name, kind, rgb in (('facial', 'hair', (1, 0, 0)), ('scalp', 'hair', (0, 1, 0)), ('rest', 'surface', (0, 0, 1)), ('skin', 'surface', (1, 0, 0)), ('eye', 'surface', (0, 1, 0))):
        m = unreal.MaterialLibrary.create_dynamic_material_instance(world, parent[kind])
        m.set_vector_parameter_value('Matte', unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.)); out[name] = m
    return out


# --- the rig ------------------------------------------------------------------------------------------------------------------

class Rig:
    """Capture camera, emitters, blockers and the tile atlas."""

    def __init__(self, world, size):
        self.world, self.size = world, size
        self.eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        self.cap, self.comp, _ = rb.make_capture_actor(world, 64)
        self.comp.primitive_render_mode = unreal.SceneCapturePrimitiveRenderMode.PRM_USE_SHOW_ONLY_LIST
        fmt, black = unreal.TextureRenderTargetFormat.RTF_RGBA16F, unreal.LinearColor(0, 0, 0, 0)
        self.rt = LIB.create_render_target2d(world, 2*size, 2*size, fmt, black, False); self.comp.texture_target = self.rt
        self.atlas = LIB.create_render_target2d(world, GRID*size, GRID*size, fmt, black, False)
        self.maps = LIB.create_render_target2d(world, len(MAPS)*size, GRID*size, fmt, black, False)
        self.mat = make_materials(world)
        self.emitters = [self._emitter(i) for i in range(GROUP)]
        self.shapes = {form: [self._shape(form, i) for i in range(n)] for form, n in (('box', 9), ('ball', 17))}
        self.captures, self.on = 0, 0
        o = unreal.ImageWriteOptions(); o.format = unreal.DesiredImageFormat.EXR; o.async_ = True; o.overwrite_file = True
        o.compression_quality = 1                                                # EImageCompressionQuality::Uncompressed
        self.write = o

    def _emitter(self, i):
        a = self.eas.spawn_actor_from_class(unreal.RectLight, unreal.Vector(0, 300, 150), unreal.Rotator(0, 0, 0)); c = a.rect_light_component
        c.set_mobility(unreal.ComponentMobility.MOVABLE)
        for k, v in (('barn_door_angle', 0.), ('barn_door_length', 0.), ('attenuation_radius', 5000.), ('use_temperature', False),
                     ('intensity_units', unreal.LightUnits.CANDELAS), ('cast_shadows', True), ('cast_deep_shadow', True), ('contact_shadow_length', 0.)):
            c.set_editor_property(k, v)
        c.set_light_color(unreal.LinearColor(1, 1, 1, 1)); c.set_intensity(0.); a.set_actor_label(f'estimator_light_{i:02d}')
        return a, c

    def _shape(self, form, i):
        a = self.eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0)); c = a.static_mesh_component
        c.set_mobility(unreal.ComponentMobility.MOVABLE)
        c.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Cube.Cube' if form == 'box' else '/Engine/BasicShapes/Sphere.Sphere'))
        c.set_material(0, self.mat['blocker']); a.set_actor_label(f'estimator_{form}_{i:02d}'); c.set_visibility(False)
        return a, c

    def labels(self):
        return {a.get_actor_label() for a in [self.cap]+[a for a, _ in self.emitters]+[a for s in self.shapes.values() for a, _ in s]}

    def show_only(self, actor):
        """Hidden parts of the list do not matter: blockers must be listed to cast shadows, their material hides them."""
        self.comp.clear_show_only_components(); self.comp.show_only_actor_components(actor, True)
        for s in self.shapes.values():
            for a, _ in s:
                self.comp.show_only_actor_components(a, True)

    def aim(self, cam):
        ue = cam['ue']
        rot = unreal.MathLibrary.make_rot_from_xz(unreal.Vector(*ue['forward']), unreal.Vector(*ue['up']))
        self.cap.set_actor_location_and_rotation(unreal.Vector(*ue['location_cm']), rot, False, True); self.comp.fov_angle = ue['fov_deg']

    def capture(self, source, add=False):
        self.comp.capture_source = source; self.comp.composite_mode = MODE.SCCM_ADDITIVE if add else MODE.SCCM_OVERWRITE
        self.comp.capture_scene(); self.captures += 1

    def cells(self, light, grid=None):
        """Emitters (location, rotation, width, height in cm, candela) of one light."""
        n = grid or light['grid']; d, u = light['direction'], light['up']
        r = [u[1]*d[2]-u[2]*d[1], u[2]*d[0]-u[0]*d[2], u[0]*d[1]-u[1]*d[0]]; w, h = light['size']
        rot = unreal.MathLibrary.make_rot_from_xz(vec(d), vec(u)); cd = light['radiance']*w*h/(n*n); out = []     # candela = radiance x area
        for i in range(n*n):
            x, y = (((i % n)+.5)/n-.5)*w, (((i//n)+.5)/n-.5)*h
            out.append((vec([light['position'][k]+x*r[k]+y*u[k] for k in range(3)], 100.), rot, 100*w/n, 100*h/n, cd))
        return out

    def set_emitters(self, cells):
        for i, (a, c) in enumerate(self.emitters):
            if i < len(cells):
                loc, rot, w, h, cd = cells[i]
                a.set_actor_location_and_rotation(loc, rot, False, True); c.set_source_width(w); c.set_source_height(h); c.set_intensity(cd)
            elif i < self.on:
                c.set_intensity(0.)
        self.on = len(cells)

    def set_blocker(self, blocker):
        left = {form: list(s) for form, s in self.shapes.items()}
        for p in blocker['parts'] if blocker else ():
            a, c = left[p['form']].pop(0); x, y = vec(p['x_axis']), vec(p['y_axis'])
            a.set_actor_location_and_rotation(vec(p['position'], 100.), unreal.MathLibrary.make_rot_from_xy(x, y), False, True)
            a.set_actor_scale3d(unreal.Vector(*[max(s, 1e-4) for s in p['size']])); c.set_visibility(True)     # engine shapes are 1 m
        for s in left.values():
            for _, c in s:
                if c.is_visible():
                    c.set_visibility(False)

    def light(self, light, grid=None, blocker=True):
        """Lit image of one light into the render target."""
        self.set_blocker(light['blocker'] if blocker else None)
        self.sum(self.cells(light, grid))

    def sum(self, cells):
        n = math.ceil(len(cells)/GROUP)
        for g in range(n):
            self.set_emitters(cells[g::n]); self.capture(SRC.SCS_SCENE_COLOR_HDR, add=g > 0)

    def dark(self):
        self.set_blocker(None); self.set_emitters([])

    def tile(self, col, row, target=None):
        """Average the render target 2 x 2 into a tile (bilinear reads at texel corners are exactly that)."""
        canvas, _, ctx = LIB.begin_draw_canvas_to_render_target(self.world, target or self.atlas); s = self.size
        canvas.draw_texture(self.rt, unreal.Vector2D(s*col, s*row), unreal.Vector2D(s, s), unreal.Vector2D(0, 0), unreal.Vector2D(1, 1),
                            unreal.LinearColor(1, 1, 1, 1), unreal.BlendMode.BLEND_OPAQUE, 0., unreal.Vector2D(0, 0))
        LIB.end_draw_canvas_to_render_target(self.world, ctx)

    def export(self, path, target=None):
        """Queue an atlas for writing; the pixel read waits until the GPU has finished everything before it."""
        target = target or self.atlas
        unreal.ImageWriteBlueprintLibrary.export_to_disk(target, path, self.write); self.pixel(0, 0)
        return file_bytes(target.size_x, target.size_y)

    def pixel(self, x, y):
        p = LIB.read_render_target_raw_pixel(self.world, self.rt, int(x), int(y))
        return p.r, p.g, p.b

    def point(self, cam, p):
        """Render-target pixel of a vhuman point."""
        c = cam['vhuman']; d = [p[k]-c['origin'][k] for k in range(3)]; x, y, z = [sum(r[k]*d[k] for k in range(3)) for r in c['rotation']]
        f = 2*c['focal_px']
        return self.size-f*x/z, self.size+f*y/z


def file_bytes(w, h):
    """Smallest size of a complete uncompressed half RGBA EXR."""
    return h*(16+8*w)+300


# --- the character ------------------------------------------------------------------------------------------------------------

class Model:
    """One MetaHuman character kept open and re-dressed for every look: opening one costs about 15 s, changing it 2-3 s."""

    def __init__(self, world):
        self.world, self.sub, self.keys, self.actor, self.matted = world, mh.subsystem(), {}, None, False
        self.character = mh.create_character('/Game/MHGen/Lights', 'estimator')
        # before the edit session: the preview material is chosen when editing starts (later writes leave the 'Topology' material)
        self.character.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
        self.edit = mh.Editing(self.character); self.edit.__enter__()

    def close(self):
        if self.actor:
            self.actor.destroy_actor()
        self.edit.__exit__(); mh.delete_asset(self.character)

    def dress(self, look, params, eyes):
        sub, ch = self.sub, self.character
        sub.set_face_model_coefficients(character=ch, coefficients=[float(x) for x in params['coefficients']]); sub.commit_face_state(character=ch)
        ch.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
        skin = gb.skin_settings_from_job(look['skin']); s = skin.skin; s.show_top_underwear = False; skin.skin = s       # it bleeds onto the neck
        sub.commit_skin_settings(character=ch, skin_settings=skin)
        sub.commit_makeup_settings(character=ch, makeup_settings=makeup_settings(look['makeup']))
        gb.apply_eyes(ch, eyes)
        pc = sub.get_preview_collection(ch)
        items = {slot: look['grooms'].get(slot) for slot in FOLDER}; items['Outfits'] = look['outfit']
        for slot, item in items.items():
            key = self._key(pc, slot, item['asset']) if item else unreal.MetaHumanPaletteItemKey()
            pc.default_instance.set_single_slot_selection(slot_name=slot, item_key=key)
        sub.on_edit_preview_collection(ch); sub.assemble_for_preview(character=ch)
        if self.actor is None:                                   # clothes only reach an actor that exists before the assembly
            self.actor = sub.spawn_meta_human_actor(character=ch); sub.assemble_for_preview(character=ch)
        for slot, item in items.items():
            if item:
                self._params(pc, self._key(pc, slot, item['asset']), dict(item['params']))
        sub.on_edit_preview_collection(ch)

    def _key(self, pc, slot, name):
        if (slot, name) not in self.keys:
            path = f'{OUTFITS}/{name}.{name}' if slot == 'Outfits' else f'{GROOMS}/{FOLDER[slot]}/{name}.{name}'
            item = unreal.load_asset(path)
            if item is None:
                raise RuntimeError('missing wardrobe item '+path)
            self.keys[slot, name] = pc.try_add_item_from_wardrobe_item(slot_name=slot, wardrobe_item=item)
        return self.keys[slot, name]

    def _params(self, pc, key, want):
        T = unreal.MetaHumanCharacterInstanceParameterType
        for p in pc.default_instance.get_instance_parameters(item_path=unreal.MetaHumanPaletteItemPath(item_key=key)):
            v = want.pop(str(p.name), None)
            if v is None:
                continue
            if p.type == T.FLOAT:
                p.set_float(value=float(v))
            elif p.type == T.COLOR:
                p.set_color(value=unreal.LinearColor(v[0], v[1], v[2], 1.))
        if want:
            raise RuntimeError(f'unknown instance parameters {sorted(want)}')

    def parts(self):
        return {c.get_name(): c for c in self.actor.get_components_by_class(unreal.MeshComponent)}

    def finish(self, look):
        """What the assembly leaves undone; the hair bindings must be complete, or the rebuilt strands stay invisible.
        Physics off: simulated strands would drift between the images of one view. Hair paint of empty slots off: the plugin only
        writes the slots in use, so the moustache of an earlier look would stay on the lip."""
        for c in self.actor.get_components_by_class(unreal.GroomComponent):
            slot, asset = c.get_name(), c.get_editor_property('groom_asset')
            if bool(asset) != (slot in look['grooms']):
                raise RuntimeError(f'{slot} wears {asset.get_name() if asset else "nothing"}, wanted {look["grooms"].get(slot)}')
            s = c.simulation_settings
            if not s.override_settings:
                v = s.solver_settings; v.enable_simulation = True; s.solver_settings = v; s.override_settings = True
                c.set_editor_property('simulation_settings', s)
                c.set_enable_simulation(False)                  # only a change rebuilds the strands without physics
        for m in self.skin_materials():
            for slot in set(PAINTED)-set(look['grooms']):
                self._unpaint(m, slot)

    def skin_materials(self):
        c = self.parts()['Face']; slots = [str(s) for s in c.get_material_slot_names()]
        return [c.get_material(i) for i, s in enumerate(slots) if s.startswith('head')]

    def _unpaint(self, m, slot):
        k = slot+'AttributeMap'; old = m.get_texture_parameter_value(k)
        m.set_texture_parameter_value(k, MEL.get_material_default_texture_parameter_value(m.get_base_material(), k))
        return m.set_texture_parameter_value, k, old

    def paint(self, mode):
        """Hair painted into the skin material: 'off', or 'code' = pure red (facial) and green (scalp). Returns an undo function."""
        undo = []
        for m in self.skin_materials():
            for slot, rgb in PAINTED.items():
                if mode == 'off':
                    undo.append(self._unpaint(m, slot)); continue
                for k in ('Melanin', 'Redness', 'WhiteAmount'):      # melanin 0 is white hair, which the dye then colours
                    undo.append((m.set_scalar_parameter_value, slot+k, m.get_scalar_parameter_value(slot+k))); m.set_scalar_parameter_value(slot+k, 0.)
                k = slot+'DyeColor'; undo.append((m.set_vector_parameter_value, k, m.get_vector_parameter_value(k)))
                m.set_vector_parameter_value(k, unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.))
        return lambda: [f(k, v) for f, k, v in undo]

    def hair_visible(self, on):
        for c in self.actor.get_components_by_class(unreal.GroomComponent):
            c.set_visibility(on)

    def matte(self, mat, skin):
        """Plain emissive materials. skin=True: skin red, eyes/teeth/wetness green, body and clothes blue; else all blue."""
        for name, c in self.parts().items():
            slots = [str(s) for s in c.get_material_slot_names()]
            for i in range(c.get_num_materials()):
                slot = slots[i] if i < len(slots) else ''
                if isinstance(c, unreal.GroomComponent):
                    m = mat['scalp' if name == 'Hair' else 'facial']
                elif name == 'Face':
                    if any(k in slot for k in ('saliva', 'cartilage', 'eyelashes', 'eyeshell')):
                        m = mat['hidden']                      # never seen, or a soft shadow layer over lids and eyes
                    else:
                        m = mat['rest'] if not skin else mat['skin'] if slot.startswith('head') else mat['eye']
                else:
                    m = mat['rest']
                c.set_material(i, m)

    def materials(self):
        return [(c, [c.get_material(i) for i in range(c.get_num_materials())]) for c in self.parts().values()]


def makeup_settings(m):
    out = unreal.MetaHumanCharacterMakeupSettings(); color = lambda c: unreal.LinearColor(c[0], c[1], c[2], 1.)
    f = unreal.MetaHumanCharacterFoundationMakeupProperties(); f.apply_foundation = 'foundation' in m
    if 'foundation' in m:
        s = m['foundation']; f.color = color(s['color']); f.intensity, f.roughness, f.concealer = s['intensity'], s['roughness'], s['concealer']
    out.foundation = f
    b = unreal.MetaHumanCharacterBlushMakeupProperties(); b.type = getattr(unreal.MetaHumanCharacterBlushMakeupType, m['blush']['type'] if 'blush' in m else 'NONE')
    if 'blush' in m:
        s = m['blush']; b.color = color(s['color']); b.intensity, b.roughness = s['intensity'], s['roughness']
    out.blush = b
    e = unreal.MetaHumanCharacterEyeMakeupProperties(); e.type = getattr(unreal.MetaHumanCharacterEyeMakeupType, m['eyes']['type'] if 'eyes' in m else 'NONE')
    if 'eyes' in m:
        s = m['eyes']; e.primary_color, e.secondary_color = color(s['primary_color']), color(s['secondary_color'])
        e.roughness, e.opacity, e.metalness = s['roughness'], s['opacity'], s['metalness']
    out.eyes = e
    l = unreal.MetaHumanCharacterLipsMakeupProperties(); l.type = getattr(unreal.MetaHumanCharacterLipsMakeupType, m['lips']['type'] if 'lips' in m else 'NONE')
    if 'lips' in m:
        s = m['lips']; l.color = color(s['color']); l.roughness, l.opacity, l.metalness = s['roughness'], s['opacity'], s['metalness']
    out.lips = l
    return out


# --- one look -----------------------------------------------------------------------------------------------------------------

def settle(world, seconds=SETTLE_S, ticks=SETTLE_TICKS):
    """Generator: tick until assets are compiled and textures and strands are streamed in."""
    t0, n = time.time(), 0
    while n < ticks or time.time()-t0 < seconds:
        if n % 5 == 0:
            unreal.AutomationLibrary.finish_loading_before_screenshot()
        n += 1
        yield


def render_look(rig, model, look, params, eyes, folder, extra=()):
    """Generator: all images of one look. extra: cameras that also get the additivity images. Returns files (with their
    complete sizes) and seconds."""
    os.makedirs(folder, exist_ok=True); files, sec = {}, {}; t = time.time()
    model.dress(look, params, eyes); sec['dress'] = time.time()-t; t = time.time()
    rig.dark(); yield
    unreal.AutomationLibrary.finish_loading_before_screenshot()      # waits for the hair bindings, which are built on another thread
    model.finish(look); yield from settle(rig.world); rig.show_only(model.actor)
    sec['settle'] = time.time()-t; t = time.time(); n0 = rig.captures
    cams = sorted(look['cameras'])

    def export(name, target=None):
        files[name] = rig.export(os.path.join(folder, name), target)

    for name in cams:
        rig.aim(look['cameras'][name])
        for i, light in enumerate(look['lights'][name]):
            rig.light(light); rig.tile(i % GRID, i//GRID)
            if i % 5 == 4:
                yield
        if name == cams[-1]:
            rig.aim(look['cameras'][cams[0]]); rig.light(look['lights'][cams[0]][0]); rig.tile(14 % GRID, 14//GRID)
        export(f'{name}.exr'); yield
        if name in extra:
            rig.aim(look['cameras'][name])                       # the repeat exposure above looks through the first camera
            t1 = time.time(); yield from additivity(rig, look['lights'][name]); export(f'{name}_add.exr'); yield
            t += time.time()-t1
    sec['lit'] = time.time()-t; sec['lit_captures'] = rig.captures-n0; t = time.time()
    rig.dark(); original = model.materials(); undo = []
    f = look['frame']; spots = [rig.point(look['cameras'][cams[0]], [f['centre'][0], f['centre'][1]+k*f['face_height'], f['centre'][2]]) for k in (.3, 0., -.3)]

    def shoot(col, source, want=None):
        """One map of every camera; first wait until forehead, nose or chin have the colour they must have."""
        for _ in range(120):
            for _ in range(3):
                yield
            rig.aim(look['cameras'][cams[0]]); rig.capture(source)
            if want is None or any(all(abs(a-b) < .02 for a, b in zip(rig.pixel(*p), want)) for p in spots):
                break
            unreal.AutomationLibrary.finish_loading_before_screenshot()
        else:
            raise RuntimeError(f'{MAPS[col]} matte is not drawn: {[rig.pixel(*p) for p in spots]}')
        for row, name in enumerate(cams):
            rig.aim(look['cameras'][name]); rig.capture(source); rig.tile(col, row, rig.maps)

    try:
        model.hair_visible(False)
        undo.append(model.paint('off')); yield from shoot(0, SRC.SCS_BASE_COLOR); yield from shoot(1, SRC.SCS_NORMAL); undo.pop()()
        undo.append(model.paint('code')); yield from shoot(2, SRC.SCS_BASE_COLOR); undo.pop()()
        model.matte(rig.mat, True); yield from shoot(3, SRC.SCS_SCENE_COLOR_HDR, (1, 0, 0))
        model.matte(rig.mat, False); model.hair_visible(True)
        if not model.matted:                                    # the first time, the hair version of the matte has to be compiled
            yield from settle(rig.world); model.matted = True
        yield from shoot(4, SRC.SCS_SCENE_COLOR_HDR)
        export('maps.exr', rig.maps)
    finally:
        for f in undo:
            f()
        for c, mats in original:
            for i, m in enumerate(mats):
                c.set_material(i, m)
        model.hair_visible(True)
    sec['maps'] = time.time()-t
    return dict(files=files, seconds=sec)


def additivity(rig, lights):
    """Generator. Tile 0: all 14 lights on in one capture, one emitter each, no blockers; 1..14: the same lights alone; 15:
    every emitter of the lights without blocker, mixed over the captures, to compare with the sum of their stored images."""
    single = [rig.cells(l, 1)[0] for l in lights]
    rig.set_blocker(None)
    extra = [rig._emitter(100+i) for i in range(len(single)-len(rig.emitters))]; rig.emitters += extra
    try:
        yield
        rig.set_emitters(single); rig.capture(SRC.SCS_SCENE_COLOR_HDR); rig.tile(0, 0); yield
        for i, c in enumerate(single):
            rig.set_emitters([c]); rig.capture(SRC.SCS_SCENE_COLOR_HDR); rig.tile((1+i) % GRID, (1+i)//GRID)
        rig.set_emitters([])
    finally:
        rig.emitters = rig.emitters[:GROUP]
        for a, _ in extra:
            a.destroy_actor()
    yield
    cells = [c for l in lights if not l['blocker'] for c in rig.cells(l)]
    rig.sum([cells[(i*37) % len(cells)] for i in range(len(cells))] if len(cells) % 37 else cells); rig.tile(3, 3)


def self_test(rig, look):
    """Generator: a white matte card at the centre of the face must have radiance 1 under each kind of light, also when a
    blocker stands between card and camera, and 0 when it stands between card and light. Compiles the blocker material too: before
    that, UE draws it as solid grey. Returns the measured values; raises when they are off."""
    c0, out = look['frame']['centre'], {}
    a = rig.eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0)); c = a.static_mesh_component
    c.set_mobility(unreal.ComponentMobility.MOVABLE); c.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Plane.Plane')); c.set_material(0, rig.mat['card'])
    a.set_actor_scale3d(unreal.Vector(.02, .02, 1.)); rig.show_only(a)
    part = lambda form, p, x, y: dict(form=form, position=p, x_axis=x, y_axis=y, size=[.1, .1, .003 if form == 'box' else .1])
    try:
        for i in (0, 2, 6, 11):                                                  # soft, large, medium, small
            light = look['lights'][sorted(look['lights'])[0]][i]
            d = [light['position'][k]-c0[k] for k in range(3)]; n = math.sqrt(sum(x*x for x in d)); d = [x/n for x in d]
            x = [d[2], 0., -d[0]] if abs(d[1]) < .9 else [0., -d[2], d[1]]; n = math.sqrt(sum(v*v for v in x)); x = [v/n for v in x]
            y = [d[1]*x[2]-d[2]*x[1], d[2]*x[0]-d[0]*x[2], d[0]*x[1]-d[1]*x[0]]
            eye = [c0[k]+.3*(.6*d[k]+.8*x[k]) for k in range(3)]; to = [c0[k]-eye[k] for k in range(3)]                 # 53 degrees off the light
            a.set_actor_location_and_rotation(vec(c0, 100.), unreal.MathLibrary.make_rot_from_z(vec(d)), False, True)
            rig.cap.set_actor_location_and_rotation(vec(eye, 100.), unreal.MathLibrary.make_rot_from_x(vec(to)), False, True); rig.comp.fov_angle = 2.
            seen = [part(f, [c0[k]+.5*(eye[k]-c0[k]) for k in range(3)], x, y) for f in ('box', 'ball')]
            shade = lambda f: [part(f, [c0[k]+.12*d[k] for k in range(3)], x, y)]
            row = []
            for parts in ([], seen, shade('box'), shade('ball')):
                rig.set_blocker(dict(parts=parts))
                if i == 0:
                    yield from settle(rig.world, .5, 10)
                rig.sum(rig.cells(light)); row.append(round(rig.pixel(rig.size, rig.size)[1], 4))
            out[light['kind'].split('+')[0]] = row; yield
    finally:
        a.destroy_actor(); rig.dark()
    # a soft light is larger than the test blocker, so only the smaller kinds must go dark. UE's soft shadows let up to 3 % through
    # behind a ball (seen: .026, .029); a blocker that is not drawn, or drawn too early in solid grey, gives .3 to 1
    bad = [k for k, (free, front, box, ball) in out.items() if abs(free-1) > .02 or abs(front-free) > .02 or (k in ('medium', 'small') and max(box, ball) > .08)]
    if bad:
        raise RuntimeError(f'self test failed for {bad}: card radiance free, blocker in front of camera, box, ball before the light: {out}')
    return out


# --- the batch ----------------------------------------------------------------------------------------------------------------

def batch_steps(batch, results):
    t0 = time.time(); jobs = json.load(open(batch['jobs'])); looks = {l['look_id']: l for l in jobs['looks']}
    raw = batch['raw']; os.makedirs(raw, exist_ok=True)
    todo = [i for i in batch['ids'] if not finished(os.path.join(raw, i))]
    results['looks'] = {i: 'skip' for i in batch['ids'] if i not in todo}
    if not todo:
        return
    world = rb.load_environment(None)
    for k, v in CVARS.items():
        unreal.SystemLibrary.execute_console_command(world, f'{k} {v}')
    rig = Rig(world, int(jobs['size'])); results['hidden'] = rb.hide_environment(world, keep=rig.labels())
    yield from settle(world, 1.)
    results['self_test'] = yield from self_test(rig, looks[todo[0]])
    model = Model(world); pending = []; results['start_s'] = time.time()-t0
    params = lambda head: json.load(open(os.path.join(rb.V1, 'samples', head, 'params.json')))

    def fail(lid, why):
        mh.log(why); mh.write_json(os.path.join(raw, lid, 'record.json'), dict(ok=False, look_id=lid, error=why)); results['looks'][lid] = 'fail'

    try:
        for lid in todo:
            if time.time()-t0 > batch.get('max_seconds', 780) or vram_gib() > VRAM_LIMIT_GIB:
                results['stopped'] = f'{time.time()-t0:.0f} s, {vram_gib():.1f} GiB'; break
            look, t = looks[lid], time.time(); folder = os.path.join(raw, lid); os.makedirs(folder, exist_ok=True)
            try:
                p = params(look['head_id']); eyes = p['eyes'] if look['eyes_from'] == look['head_id'] else params(look['eyes_from'])['eyes']
                rec = yield from render_look(rig, model, look, p, eyes, folder, batch.get('additivity', {}).get(lid, ()))
                rec['seconds']['total'] = time.time()-t; pending.append(dict(rec, look_id=lid))
            except Exception:      # noqa: BLE001
                fail(lid, traceback.format_exc()); rig.dark()
            pending = [r for r in pending if not finalise(folder_of(raw, r), r, results)]
            mh.log(f'{lid}: {time.time()-t:.1f} s, vram {vram_gib():.1f} GiB')
        t = time.time()
        while pending and time.time()-t < 60:                                    # the last atlases are still being written
            pending = [r for r in pending if not finalise(folder_of(raw, r), r, results)]; yield
        for r in pending:
            fail(r['look_id'], 'image files incomplete')
    finally:
        model.close()
    results['seconds'] = time.time()-t0


def folder_of(raw, rec):
    return os.path.join(raw, rec['look_id'])


def finished(folder):
    try:
        return json.load(open(os.path.join(folder, 'record.json')))['ok']
    except (OSError, ValueError, KeyError):
        return False


def finalise(folder, rec, results):
    """Write the look's record once all its files are complete."""
    size = lambda f: os.path.getsize(os.path.join(folder, f)) if os.path.isfile(os.path.join(folder, f)) else 0
    if any(size(f) < n for f, n in rec['files'].items()):
        return False
    mh.write_json(os.path.join(folder, 'record.json'), dict(ok=True, look_id=rec['look_id'], files=sorted(rec['files']), seconds=rec['seconds'],
                                                            vram_gib=vram_gib(), finished=time.time()))
    results['looks'][rec['look_id']] = 'ok'
    return True


def run_ticked(batch):
    """Advance batch_steps once per editor tick (rendering and compilation happen between the steps); quit at the end."""
    results = {}; steps = batch_steps(batch, results); state = {}

    def end(ok, **more):
        state['done'] = True
        unreal.unregister_slate_post_tick_callback(state['handle']); unreal.EditorPythonScripting.set_keep_python_script_alive(False)
        mh.finish(batch['result'], dict(results, **more), ok=ok)

    def tick(_dt):
        if state.get('busy') or state.get('done'):
            return                     # level loads and exports pump Slate ticks re-entrantly
        state['busy'] = True
        try:
            next(steps)
        except StopIteration:
            end(True)
        except Exception:      # noqa: BLE001
            tb = traceback.format_exc(); mh.log(tb); end(False, error=tb)
        finally:
            state['busy'] = False

    unreal.EditorPythonScripting.set_keep_python_script_alive(True)
    state['handle'] = unreal.register_slate_post_tick_callback(tick)


if __name__ != 'render_lights':     # executed by -ExecutePythonScript (private scope)
    run_ticked(json.load(open(mh.script_args()[0])))
