"""Fit local surface splats to ear crops and bake into a dedicated UV texture."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from ..reconstruction import ear_mesh as em
from ..reconstruction.observations import sha256
from ..rig.common import vertex_normals


def ear_bounds(mask):
    labels, count = nd.label(nd.binary_closing(mask, iterations=2))
    if not count:
        raise ValueError('no ear')
    sizes = np.bincount(labels.ravel())[1:]
    if sizes.max() < max(180, .65*sizes.sum()):
        raise ValueError('small or ambiguous ear')
    mask = labels == 1+sizes.argmax()
    y, x = np.where(mask)
    w, h = np.ptp(x)+1, np.ptp(y)+1
    if not .22 < w/h < 1.45 or h < 32:
        raise ValueError('implausible ear bounds')
    return mask, x, y, h


def observe(row, parser, folder):
    path = folder/row['image']
    rgb = np.asarray(Image.open(path).convert('RGB'))
    if row.get('sha256', sha256(path)) != sha256(path):
        raise ValueError('view hash mismatch')
    extra = {}
    if row.get('mask'):
        mask = np.asarray(Image.open(folder/row['mask']).convert('L')) > 127
        if mask.shape != rgb.shape[:2]:
            raise ValueError('mask dimensions')
        mask, x, y, h = ear_bounds(mask)
    else:
        labels, conf = parser.predict(rgb)
        try:
            mask, x, y, h = ear_bounds(np.isin(labels,[7,8]) & (conf > .5))
        except ValueError:
            # Retry dark profiles. Restore original coordinates before pose checks.
            gain = 215/np.maximum(np.percentile(rgb[::8,::8],98,axis=(0,1)),40)
            adjusted = np.clip(rgb[:,::-1]*gain.astype('f'),0,255).astype('uint8')
            labels, conf = parser.predict(adjusted)
            labels, conf = labels[:,::-1], conf[:,::-1]
            mask, x, y, h = ear_bounds(np.isin(labels,[7,8]) & (conf > .5))
            extra['mirrored_parse'] = True
        skin = (labels == 1) & (conf > .6)
        face = np.isin(labels, [1, 10])
        nose = labels == 10
        if nose.sum() > 50 and face.sum() and (np.where(nose)[1].mean()-np.where(face)[1].mean())*row['yaw'] > 0:
            raise ValueError('profile direction mismatch')
    crop = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    if not row.get('mask'):
        x0, y0 = max(0,x.min()-h), max(0,y.min()-h)
        region = np.s_[y0:y.max()+h+1, x0:x.max()+h+1]
        extra['context'] = (rgb[region].copy(), skin[region].copy(), [x.min()-x0,y.min()-y0])
    return dict(**extra, rgb=rgb[crop].astype(np.float32)/255, mask=mask[crop], yaw=float(row['yaw']),
                pitch=float(row.get('pitch', 0)), synthetic=row['kind']=='generated',
                image=str(path), sha256=sha256(path))


def projection_frame(p, row):
    yaw, pitch = np.deg2rad([row['yaw'], row['pitch']])
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    axis = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
    rotation = np.stack([right, np.cross(right, axis), axis], 1)
    local = p@rotation
    low = local[:, :2].min(0)
    extent = np.maximum(np.ptp(local[:, :2], axis=0), 1e-6)
    return rotation, low, extent


def project(p, normals, row):
    rotation, low, extent = projection_frame(p, row)
    local = p@rotation
    uv = (local[:, :2]-low)/extent
    depth = local[:, 2]
    facing = np.clip(normals@rotation[:,2], 0, 1)
    # Suppress the posterior sheet even when the pinna curls back towards the camera.
    near = cKDTree(uv).query(uv, k=min(12, len(p)))[1]
    visible = depth >= depth[near].max(1)-.0018
    return uv, depth, facing*visible, rotation, extent


def sample(view, uv):
    xy = (uv*(np.array(view['mask'].shape[::-1])-1)).astype(np.float32)
    def read(a):
        return np.concatenate([cv2.remap(a, block[:, None], None, cv2.INTER_LINEAR)[:, 0]
                               for block in np.array_split(xy, 1+len(xy)//30000)])
    valid = read(nd.distance_transform_edt(np.pad(view['mask'],1))[1:-1,1:-1].astype(np.float32))
    rgb = read(view['rgb'])
    ok = (valid > 2) & (rgb.max(1) < .98) & (rgb.mean(1) > .08)
    return rgb, ok


def optimize(points, normals, triangles, lock, views, steps, mode):
    """Differentiable local disc compositing. Coordinates in mm, one crop per update."""
    import torch as th
    th.set_num_threads(min(4, th.get_num_threads()))
    def tensor(x):
        return th.as_tensor(x, dtype=th.float32)
    n = len(points)
    edges = np.unique(np.sort(np.stack([triangles.ravel(), np.roll(triangles, 1, 1).ravel()], 1), 1), axis=0)
    i, j = th.from_numpy(edges.T.copy()).long()
    prepared = []
    for view in views:
        uv, depth, face, rot, extent = project(points, normals, view)
        active = np.flatnonzero(face > .12)
        if len(active) < 32:
            continue
        size = 112
        pixels = cv2.resize(view['rgb'], (size, size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(view['mask'].astype('uint8'), (size, size)) > 0
        y, x = np.where(nd.binary_erosion(mask, iterations=2))
        grid = np.stack([x, y], 1)
        dist, knn = cKDTree(uv[active]*(size-1)).query(grid, k=12)
        good = dist[:, 0] < 2.5
        if good.sum() < 128:
            continue
        color = pixels[y[good], x[good]]
        target = np.log(np.maximum(color, .04))
        target -= np.median(target, axis=0)
        prepared.append((view, tensor(uv), tensor((depth-depth.mean())*1000), tensor(face),
                         tensor(rot), tensor(extent*1000), tensor(grid[good]), th.tensor(active[knn[good]]),
                         tensor(target)))
    if not prepared:
        raise ValueError('no projected ear support')
    def variable(*shape):
        return th.zeros(*shape, requires_grad=True)
    height, albedo, radius = variable(n), variable(n, 3), variable(n)
    camera, light = variable(len(prepared), 2, 3), variable(len(prepared), 3, 3)
    opt = th.optim.Adam([height, albedo, radius, camera, light], lr=.035)
    norm = tensor(normals)
    direction_count = len({(round(v[0]['yaw']/20), round(v[0]['pitch']/20)) for v in prepared})
    allow_shape = direction_count >= 2
    weight = tensor(lock)*float(allow_shape)
    synthetic_count = sum(v[0]['synthetic'] for v in prepared)
    history = []
    for step in range(steps*len(prepared)):
        k = step % len(prepared)
        view, uv, depth, face, rot, extent, grid, ids, target = prepared[k]
        opt.zero_grad()
        h = weight*th.tanh(height)*1.2
        delta = (norm*h[:, None])@rot
        xy = uv+delta[:, :2]/extent
        matrix = th.tanh(camera[k])*.035
        xy = xy+(xy-.5)@matrix[:, :2].T+matrix[:, 2]
        z = (depth+delta[:, 2])[ids]
        d = xy[ids]*(size-1)-grid[:, None]
        sigma = 1.1+.45*th.tanh(radius) if mode == 'splat' else th.ones_like(radius)*.65
        logits = -.5*d.square().sum(2)/sigma[ids].square()+face[ids].log()+z/.65
        blend = logits.softmax(1)
        diffuse = th.tanh(albedo)*.48
        radiance = diffuse+norm@light[k]
        prediction = (blend[..., None]*radiance[ids]).sum(1)
        residual = ((prediction-target).square()+.0004).sqrt().mean()
        distortion = ((z-(z*blend).sum(1, keepdim=True)).abs()*blend).sum(1).mean()
        strength = .35/max(1, synthetic_count) if view['synthetic'] else 1.
        loss = strength*(residual+.015*distortion)+.02*(diffuse[i]-diffuse[j]).abs().mean()
        loss = loss+.025*(h[i]-h[j]).square().mean()+.003*h.square().mean()+.001*radius.square().mean()
        loss = loss+.01*matrix.square().sum()+.01*light.square().mean()
        loss.backward()
        opt.step()
        history.append(float(residual.detach()))
    with th.no_grad():
        h = (weight*th.tanh(height)*1.2).numpy()
        offsets = (th.tanh(camera)*.035).numpy()
        maps = []
        for k, (view, uv, depth, face, rot, extent, *_) in enumerate(prepared):
            xy = uv.numpy()+(normals*h[:, None]@rot.numpy())[:, :2]/extent.numpy()
            xy += (xy-.5)@offsets[k,:,:2].T+offsets[k,:,2]
            maps.append((view, xy, face.numpy(), normals@light[k].numpy()))
        state = dict(height_mm=h, log_albedo=(th.tanh(albedo)*.48).numpy(),
                     sigma_px=sigma.numpy(), camera=offsets, light=light.numpy())
    return state, maps, dict(start=float(np.mean(history[:len(prepared)])),
                              end=float(np.mean(history[-len(prepared):])), directions=direction_count)


def align_colors(colors, valid):
    """Bounded forward/backward optical flow on a common ear UV chart."""
    if len(colors) < 2:
        return colors
    ref = max(colors, key=lambda c: c[1].sum()*(.35 if c[0]['synthetic'] else 1))
    res = len(valid)
    scale = min(384, res)
    def gray(log):
        buf = np.zeros(valid.shape, np.float32)
        buf[valid] = np.clip(128+log.mean(1)*80,0,255)
        return cv2.resize(buf,(scale,scale),interpolation=cv2.INTER_AREA)
    anchor = gray(ref[2])
    yy, xx = np.indices(valid.shape, dtype=np.float32)
    def flow(a,b):
        f = cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
        return cv2.resize(f,(res,res))*res/scale
    aligned = []
    for item in colors:
        if item is ref:
            aligned.append(item)
            continue
        view, weight, log = item
        moving = gray(log)
        f = flow(anchor,moving)
        mx, my = xx+f[...,0], yy+f[...,1]
        def warp(a):
            return cv2.remap(a, mx, my, cv2.INTER_LINEAR)
        cycle = np.linalg.norm(f+warp(flow(moving,anchor)),axis=2)
        safe = (cycle < 1.5*res/scale) & (np.linalg.norm(f,axis=2)<.025*res)
        buf = np.zeros((*valid.shape,4),np.float32)
        buf[valid] = np.column_stack([log,weight])
        mapped = warp(buf)[valid]
        shared = (ref[1]>.15) & (weight>.15)
        good = shared & safe[valid] & (mapped[:,3]>.15)
        good &= np.abs(mapped[:,:3]-ref[2]).mean(1) < np.abs(log-ref[2]).mean(1)
        corrected = np.where(good[:,None],mapped[:,:3],log)
        disagreement = np.abs(corrected-ref[2]).mean(1)
        confidence = np.where(shared, np.exp(-np.maximum(disagreement-.15,0)*5), 1)
        aligned.append((view,weight*confidence,corrected))
    return aligned


def bake(data, ids, selected, local_tri, maps, state, out, side, res, base):
    from ..rig.bake import rasterize_uv
    original = data['skin_uvs'][selected]
    uv = (original-original.min((0,1)))/np.maximum(np.ptp(original, axis=(0,1)), 1e-6)*.96+.02
    tid, bary = rasterize_uv(uv.reshape(-1,2), np.arange(uv.size//2).reshape(-1,3), res)
    valid = tid >= 0
    faces = local_tri[tid[valid]]
    def interp(v):
        return (v[faces]*bary[valid,:,None]).sum(1)
    tex = (original[tid[valid]]*bary[valid,:,None]).sum(1)
    coords = (tex[:, ::-1]*len(base)-.5).T
    anchor = np.stack([nd.map_coordinates(ch.astype(float), coords, order=1, mode='nearest') for ch in base.transpose(2,0,1)], 1)
    anchor = np.maximum(anchor/255, .04)
    real = np.zeros(len(anchor))
    generated = np.zeros_like(real)
    total = np.zeros_like(anchor)
    synthetic = np.zeros_like(total)
    colors = []
    for view, xy, facing, illumination in maps:
        rgb, ok = sample(view, interp(xy))
        weight = interp(facing[:,None])[:,0]**2 * ok
        if np.count_nonzero(weight > .1) < 64:
            continue
        log = np.log(np.maximum(rgb, .04))-interp(illumination)
        core = weight > .1
        log += np.median(np.log(anchor[core])-log[core], axis=0)
        colors.append((view, weight, log))
    if not colors:
        raise ValueError('no reliable texture samples')
    # Select fine detail from a single view, blend the slow component.
    best = np.zeros_like(real)
    high = np.zeros_like(total)
    for view, w, log in align_colors(colors, valid):
        grid = np.zeros((res,res,4), np.float32)
        grid[valid] = np.column_stack((log*w[:,None], w))
        blurred = nd.gaussian_filter(grid, (res/90,res/90,0))[valid]
        low = blurred[:,:3]/np.maximum(blurred[:,3:], 1e-6)
        score = w*(.35 if view['synthetic'] else 1.)
        take = score > best
        high[take] = (log-low)[take]
        best[take] = score[take]
        if view['synthetic']:
            generated += w
            synthetic += low*w[:,None]
        else:
            real += w
            total += low*w[:,None]
    capped = np.minimum(.35, generated*.35)
    total += synthetic*(capped/np.maximum(generated,1e-6))[:,None]
    low = total/np.maximum(real+capped,1e-6)[:,None]
    prior = np.log(anchor)
    delta = np.clip(low-prior, -.28, .28)
    # A single synthetic view carries studio shadows and may invent a second
    # helix. Transfer primarily chroma and soft fine detail until corroborated.
    single = (real == 0) & (generated < 1.05)
    chroma = delta-delta.mean(1, keepdims=True)
    signal = .55*delta+.25*interp(state['log_albedo'])+np.clip(high,-.22,.22)
    signal[single] = (.28*chroma+.12*delta+.4*np.clip(high,-.12,.12))[single]
    color = np.exp(prior+signal)
    confidence = np.zeros(valid.shape,np.float32)
    confidence[valid] = np.clip(best*2,0,1)
    smooth = nd.gaussian_filter(confidence,res/128)[valid]
    alpha = np.minimum(smooth,confidence[valid])*interp(data['auricle_weight'][ids,None])[:,0]
    img = np.zeros((res,res,4), np.uint8)
    img[valid] = np.rint(np.clip(np.column_stack((color,alpha)),0,1)*255).astype(np.uint8)
    nearest = nd.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    img[~valid,:3] = img[tuple(nearest[:,~valid])][:,:3]
    Image.fromarray(img).save(out/f'ear_{side}.png')
    provenance = np.zeros_like(tid, np.uint8)
    provenance[valid] = np.where(alpha > 0, np.where(real>0, np.where(generated>0, 3, 1), 2), 0)
    Image.fromarray(provenance).save(out/f'support_{side}.png')
    channel = np.zeros_like(data['skin_uvs'])
    channel[selected] = uv
    data[f'ear_uv_{side}'] = channel
    return int((alpha > .05).sum())


def bake_side(data, ids, maps, state, out, side, res):
    """Transfer masked log reflectance detail in the fitted ear camera frame."""
    from ..rig.bake import rasterize_uv
    if not any('context' in view for view, *_ in maps):
        return 0
    p, t = data['skin_positions'], data['skin_triangles']
    distance = cKDTree(p[ids]).query(p)[0]
    region = (distance[t].min(1) < .045) & ~data['auricle_mask'][t].all(1)
    if not region.any():
        return 0
    original = data['skin_uvs'][region]
    uv = (original-original.min((0,1)))/np.maximum(np.ptp(original,axis=(0,1)),1e-6)*.96+.02
    tid, bary = rasterize_uv(uv.reshape(-1,2), np.arange(uv.size//2).reshape(-1,3), res)
    valid = tid >= 0
    faces = t[region][tid[valid]]
    if not len(faces):
        return 0

    def interpolate(values):
        return (values[faces]*bary[valid,:,None]).sum(1)

    points = interpolate(p)
    vertex_n = vertex_normals(p,t)
    normals = interpolate(vertex_n)
    fade = em.smoothstep((.045-interpolate(distance[:,None])[:,0])/.018)
    fade *= em.smoothstep((abs(normals[:,0])-.35)/.45)
    best = np.zeros(len(points))
    detail = np.zeros_like(points)
    for k, (view, *_) in enumerate(maps):
        if 'context' not in view:
            continue
        rgb, skin, origin = view['context']
        rot, low, extent = projection_frame(p[ids], view)
        xy = ((points@rot)[:,:2]-low)/extent
        offset = state['camera'][k]
        xy += (xy-.5)@offset[:,:2].T+offset[:,2]
        pixels = xy*(np.array(view['mask'].shape[::-1])-1)+origin
        # Normalize only over skin so hair and the pinna cannot darken the blur.
        mask = skin.astype(np.float32)
        log = np.log(np.maximum(rgb.astype(np.float32)/255, .04))
        sigma = max(2., len(view['mask'])*.055)
        smooth = cv2.GaussianBlur(np.dstack((log*mask[:,:,None],mask)), (0,0), sigma)
        residual = log-smooth[:,:,:3]/np.maximum(smooth[:,:,3:],1e-5)
        coords = pixels[:,::-1].T
        margin = nd.map_coordinates(cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5),coords,order=1)
        score = np.clip(normals@rot[:,2],0,1)**2 * em.smoothstep((margin-2)/sigma)
        score *= .18 if view['synthetic'] else 1.
        take = score > best
        if take.any():
            detail[take] = np.stack([nd.map_coordinates(ch,coords[:,take],order=1)
                                     for ch in residual.transpose(2,0,1)],1)
            best[take] = score[take]
    alpha = best*fade
    count = int((alpha>.05).sum())
    if not count:
        return 0
    # Linear RGB multiplier encoded around 0.5, decoded in Cycles.
    img = np.full((res,res,4),128,np.uint8)
    img[:,:,3] = 0
    img[valid,:3] = np.rint(128*np.exp(2.2*np.clip(detail,-.16,.16))).astype(np.uint8)
    img[valid,3] = np.rint(255*np.clip(alpha,0,1)).astype(np.uint8)
    Image.fromarray(img).save(out/f'side_{side}.png')
    channel = np.zeros_like(data['skin_uvs'])
    channel[region] = uv
    data[f'side_uv_{side}'] = channel
    return count


def fuse_depth(points, normals, height_mm, maps):
    """Sparse TSDF columns on the original mesh. Accept supported zero crossings only."""
    offsets = np.linspace(-1.4,1.4,17)
    field = np.zeros((len(points), len(offsets)))
    weights = np.zeros_like(field)
    supports = []
    # Millimetres. Fuse depths from fitted splats in a local tangent tube,
    # retaining the original mesh connectivity and boundary constraints.
    fitted = points*1000+height_mm[:,None]*normals
    for view, xy, facing, _ in maps:
        rgb, ok = sample(view, xy)
        active = (facing > .32) & ok
        if active.sum() < 12:
            continue
        _, _, _, axes, _ = project(points, normals, view)
        log = np.log(np.maximum(rgb, .04))
        log -= np.median(log[active],0)
        supports.append((axes[:,2],active,log))
        p = fitted@axes
        tree = cKDTree(p[active,:2])
        for ix in np.array_split(np.flatnonzero(active), max(1, int(active.sum()/512))):
            q = ((points[ix,None,:]*1000 + normals[ix,None,:]*offsets[None,:,None])@axes)
            dist, nn = tree.query(q[:,:,:2], k=6)
            # Intersect the query ray with each tangent disc. Using disc
            # centre depths here biases oblique surfaces toward the camera.
            centers = p[active][nn]
            directions = (normals[active]@axes)[nn]
            lateral = q[:,:,None,:2]-centers[...,:2]
            depths = centers[...,2]-(lateral*directions[...,:2]).sum(3)/directions[...,2]
            blend = np.exp(-.5*(dist/.55)**2 + (depths-depths.max(2,keepdims=True))/.35)
            z = (blend*depths).sum(2)/np.maximum(blend.sum(2),1e-12)
            w = (dist[:,:,0]<1.1)*facing[ix,None]**2
            w *= .35/len(maps) if view['synthetic'] else 1.
            field[ix] += w*np.clip(q[:,:,2]-z,-.75,.75)
            weights[ix] += w
    corroborated = np.zeros(len(points),bool)
    for axis, active, first in supports:
        for other, mask, second in supports:
            if axis@other < np.cos(np.radians(18)):
                corroborated |= active & mask & (np.abs(first-second).mean(1)<.22)
    field /= np.maximum(weights,1e-9)
    crosses = ((field[:,:-1]<=0) & (field[:,1:]>0) &
               (weights[:,:-1]>0) & (weights[:,1:]>0))
    idx = np.argmin(np.where(crosses, abs(offsets[:-1]-height_mm[:,None]), np.inf),1)
    rows = np.arange(len(points))
    a, b = field[rows,idx], field[rows,idx+1]
    root = offsets[idx] - a/np.maximum(b-a,1e-9)*(offsets[1]-offsets[0])
    trusted = crosses.any(1) & corroborated & (abs(root-height_mm)<.55)
    return np.where(trusted, root, 0), trusted


def fit(root, manifest, out, *, res=1024, steps=32, mode='splat'):
    import shutil
    from ..face_parsing import FaceParser
    from ..rig.gnm_model import GNMModel
    from .auricle import build
    manifest = Path(manifest).resolve()
    rows = json.loads(manifest.read_text())['views']
    if not 1 <= len(rows) <= 32 or steps < 1 or res not in (256,512,1024,2048):
        raise ValueError('invalid reconstruction size')
    report = dict(inputs=[], ears={}, method=mode, steps=steps, resolution=res, manifest=sha256(manifest))
    parsed = []
    parser = None
    for row in rows:
        if row['kind'] not in ('photo','generated') or not 30 <= abs(row['yaw']) <= 150 or abs(row.get('pitch',0)) > 60:
            raise ValueError('invalid side view')
        if not row.get('mask') and parser is None:
            parser = FaceParser()
        try:
            view = observe(row, parser, manifest.parent)
            if any(other['sha256'] == view['sha256'] for other in parsed):
                raise ValueError('duplicate image')
            parsed.append(view)
            report['inputs'].append(dict(row, sha256=view['sha256'], accepted=True,
                                         mirrored_parse=view.get('mirrored_parse', False)))
        except ValueError as error:
            report['inputs'].append(dict(row, accepted=False, reason=str(error)))
    source = root/'auricle'
    if source.is_dir():
        shutil.copytree(source/'scene',out/'scene')
        shutil.copyfile(source/'ear_color.png',out/'ear_color.png')
    else:
        build(root, out)
    path = out/'scene/scene_assets.npz'
    with np.load(path) as archive:
        data = dict(archive)
    p, t = data['skin_positions'], data['skin_triangles']
    if 'auricle_mask' not in data:
        with np.load(root/'scene/scene_assets.npz') as z:
            native = GNMModel().group('ears')[z['skin_native_ids']]
        data['auricle_mask'] = np.r_[native,np.ones(len(p)-len(native),bool)]
    base = np.array(Image.open(out/'ear_color.png').convert('RGB'))
    for sign, side in ((1,'left'),(-1,'right')):
        views = [v for v in parsed if v['yaw']*sign > 0]
        if not views:
            report['ears'][side] = dict(fallback='no valid views')
            continue
        ear = data['auricle_mask'] & (sign*(p[:,0]-np.median(p[:,0])) > 0)
        ids = np.flatnonzero(ear)
        selected = ear[t].all(1)
        tri = np.searchsorted(ids,t[selected])
        normal = vertex_normals(p,t)[ids]
        initial = p[ids].copy()
        lock = data['auricle_weight'][ids]
        try:
            state, maps, stats = optimize(initial, normal, tri, lock, views, steps, mode)
            support = bake(data, ids, selected, tri, maps, state, out, side, res, base)
        except ValueError as error:
            report['ears'][side] = dict(fallback=str(error))
            continue
        stats['side_texels'] = bake_side(data, ids, maps, state, out, side, res)
        fused, trusted = fuse_depth(initial, normal, state['height_mm'], maps)
        stats['supported_vertices'] = int(trusted.sum())
        delta = normal*fused[:,None]*.001*lock[:,None]
        if not np.isfinite(delta).all():
            raise ValueError('nonfinite surface correction')
        if all(v['synthetic'] for v in views):
            delta *= .35
        for gain in (1.,.5,.25,.125,0.):
            trial = initial+gain*delta
            if em.oriented_area_ratio(initial,trial,tri).min()>.45 and em.edge_ratio(initial,trial,tri).max()<1.6:
                p[ids] = trial
                break
        np.savez_compressed(out/f'fit_{side}.npz', **state, ids=ids, applied_m=p[ids]-initial)
        report['ears'][side] = dict(stats, texels=support, max_change_mm=float(np.linalg.norm(p[ids]-initial,axis=1).max()*1000))
    np.savez_compressed(path, **data)
    return report


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--views', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--steps', type=int, default=32)
    ap.add_argument('--resolution', type=int, default=1024)
    args = ap.parse_args()
    args.out.mkdir(parents=True)
    result = fit(args.source,args.views,args.out,res=args.resolution,steps=args.steps)
    (args.out/'report.json').write_text(json.dumps(result,indent=2))
    print(result)


def generate(front, out, budget):
    import sys
    from .vram import guarded_worker
    command = [sys.executable, '-m', 'server.vhuman.agentic.stages.gen_angles', '--ear-poses',
               '--portrait', str(Path(front).resolve()), '--out', str(out), '--seeds', '1',
               '--size', '768', '--backend', 'gguf', '--offload-blocks', '1', '--encoder-device', 'cpu']
    attempt = guarded_worker(command, budget_gb=budget, reserve_gb=3.)
    path = out/'generation.json'
    rows = []
    if path.exists() and attempt['accepted']:
        for view in json.loads(path.read_text())['views']:
            image = out/'raw'/view['file']
            rows.append(dict(image=str(image.relative_to(out)), yaw=view['yaw_deg'], pitch=view['pitch_deg'],
                             kind='generated', seed=view['seed'], prompt=view['prompt'], sha256=sha256(image)))
    (out/'views.json').write_text(json.dumps(dict(views=rows),indent=2))
    return dict(attempts=[attempt], count=len(rows), backend='qwen2511')


def fingerprint(path):
    import hashlib
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes())
    for row in json.loads(path.read_text())['views']:
        for field in ('image','mask'):
            if row.get(field):
                digest.update(sha256(path.parent/row[field]).encode())
    return digest.hexdigest()[:16]
