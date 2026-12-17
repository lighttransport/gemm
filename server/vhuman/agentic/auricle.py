"""Contour-relative cartilage relief and robust ear colour for static review scenes."""
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ..reconstruction import ear_mesh as em
from ..rig.common import vertex_normals


def refine(points, faces, uv, ear, profile):
    """Split only ear-ear edges. Split adjacent root triangles without T junctions."""
    edges = np.stack([faces, np.roll(faces, -1, axis=1)], -1)
    active = ear[edges].all(-1)
    pairs, inverse = np.unique(np.sort(edges[active], axis=1), axis=0, return_inverse=True)
    mid = np.full(faces.shape, -1, int)
    mid[active] = len(points) + inverse.ravel()
    count = active.sum(1)
    # A binary vertex mask allows zero, one or three selected edges.
    tris, coords = [faces[count == 0]], [uv[count == 0]]
    for i in range(3):
        pick = (count == 1) & active[:, i]
        a, b, c = np.roll(faces[pick], -i, axis=1).T
        x, y, z = np.roll(uv[pick], -i, axis=1).transpose(1, 0, 2)
        m, v = mid[pick, i], (x+y)/2
        tris.extend([np.stack(t, 1) for t in ((a, m, c), (m, b, c))])
        coords.extend([np.stack(t, 1) for t in ((x, v, z), (v, y, z))])
    full = count == 3
    u = uv[full]
    half = (u + np.roll(u, -1, axis=1))/2
    for data, corners, halves in ((tris, faces[full], mid[full]), (coords, u, half)):
        data.append(halves)
        for i in range(3):
            data.append(np.stack((corners[:, i], halves[:, i], halves[:, i-1]), 1))
    return (np.vstack([points, points[pairs].mean(1)]), np.concatenate(tris), np.concatenate(coords),
            np.r_[ear, np.ones(len(pairs), bool)], np.r_[profile, profile[pairs].mean(1)])


def cartilage(local):
    """Warp a branching fold field to the posterior silhouette at each elevation."""
    a, u, _ = local.T
    y = (u-u.min())/max(np.ptp(u), 1e-6)
    row = np.rint(y*63).astype(int)
    rim = np.full(64, np.inf)
    np.minimum.at(rim, row, a)
    valid = np.flatnonzero(np.isfinite(rim))
    rim = nd.gaussian_filter1d(np.interp(np.arange(64), valid, rim[valid]), 2)
    # Follow the tilted outer helix while leaving the concha near the root.
    width = np.ptp(a)
    x = (a - rim[row]) / np.maximum(a.max()-rim[row], .65*width)
    xy = np.stack((x, y), 1)
    def fold(path, sigma):
        return np.exp(-.5*(em._polyline_distance(xy, path)/sigma)**2)
    def spot(cx, cy, sx, sy):
        return np.exp(-.5*(((x-cx)/sx)**2+((y-cy)/sy)**2))
    stem = fold([(.36,.29),(.29,.38),(.27,.49),(.31,.59),(.37,.64)], .052)
    upper = fold([(.37,.64),(.37,.73),(.39,.84)], .039)
    lower = fold([(.37,.64),(.49,.665),(.68,.70)], .041)
    crus = fold([(.88,.59),(.74,.56),(.60,.55),(.48,.515)], .036)
    valley = fold([(.15,.37),(.13,.52),(.17,.67),(.26,.80),(.40,.875),(.58,.89)], .037)
    bowl = spot(.55,.435,.138,.112)
    ridge = np.maximum.reduce([stem, upper*.82, lower*.85, crus*.83])
    h = (3.15*ridge - 1.15*valley - 1.85*spot(.51,.765,.083,.047)
         - 2.2*bowl - 2.0*spot(.65,.42,.055,.053)
         + 3.7*spot(.78,.445,.070,.061) + 2.2*spot(.40,.315,.064,.045)
         - .9*spot(.56,.29,.06,.038))
    return h * em.smoothstep(np.clip((.98-y)/.11, 0, 1))


def fair(points, faces, ear):
    """Round the subdivided facets without shrinking the helix or opening a root seam."""
    active = ear.copy()
    active[faces[~ear[faces].all(1)]] = False
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(points),)*2)
    degree = np.maximum(graph.sum(1).A, 1)
    p = points.astype(float)
    for _ in range(8):
        for step in (.55, -.38):
            delta = graph@p/degree-p
            p[active] += step*delta[active]
    moving = faces[active[faces].any(1)]
    if not len(moving):
        return points
    for blend in (1., .65, .35):
        result = points + blend*(p-points)
        if (em.oriented_area_ratio(points, result, moving).min() > .25 and
                em.edge_ratio(points, result, moving).max() < 1.9):
            return result.astype(points.dtype)
    return points


def sculpt(points, faces, ear):
    """Move the outward sheet along a common axis. Lock the root and back."""
    normals = vertex_normals(points, faces)
    result = points.copy()
    stats = {}
    for sign in (-1, 1):
        selected = ear & (sign*(points[:, 0]-np.median(points[:, 0])) > 0)
        ids = np.flatnonzero(selected)
        inside = selected[faces]
        root = np.unique(faces[inside.any(1) & ~inside.all(1)])
        root = root[selected[root]]
        if len(ids) < 64 or len(root) < 3:
            continue
        p = points[ids]
        frame = em.ear_frame(points, root, p, sign)
        axis = frame['axes'][:, 2]
        local = (p-frame['origin']) @ frame['axes']
        height = cartilage(local)
        distance = cKDTree(points[root]).query(p)[0]
        weight = em.smoothstep(np.clip(distance/.006, 0, 1))
        facing = np.clip((normals[ids]@axis-.06)/.50, 0, 1)
        # Smooth the activation along connected edges, never through the ear.
        mapping = np.full(len(points), -1)
        mapping[ids] = np.arange(len(ids))
        tri = mapping[faces[inside.all(1)]]
        a, b = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
        adj = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(ids),)*2)
        degree = np.maximum(1, np.asarray(adj.sum(1)).ravel())
        for _ in range(3):
            facing = .4*facing + .6*(adj@facing)/degree
        shift = height * weight * facing * .001
        # Local attenuation avoids collapsing an entire ear for one bad face.
        for step in range(24):
            trial = p + shift[:, None]*axis
            ratio = em.oriented_area_ratio(p, trial, tri)
            stretch = em.edge_ratio(p, trial, tri)
            bad = (ratio < .32) | (stretch > 1.85)
            if not bad.any():
                break
            loss = np.zeros(len(ids))
            loss[np.unique(tri[bad])] = 1.
            for _ in range(3):
                loss = np.maximum(loss, .7*(adj@loss)/degree)
            shift *= 1-.22*loss if step < 15 else .8
        else:
            raise ValueError('ear deformation failed orientation gate')
        for _ in range(3):
            shift = (.6*shift + .4*(adj@shift)/degree)
            shift[distance == 0] = 0
        smooth = p + shift[:, None]*axis
        if (em.oriented_area_ratio(p, smooth, tri).min() > .3 and
                em.edge_ratio(p, smooth, tri).max() < 1.9):
            trial = smooth
        ratio = em.oriented_area_ratio(p, trial, tri)
        stretch = em.edge_ratio(p, trial, tri)
        shift = (trial-p)@axis
        result[ids] = trial
        stats[str(sign)] = dict(vertices=len(ids), min_area=float(ratio.min()), max_edge=float(stretch.max()),
                                relief_mm=[float(shift.min()*1000), float(shift.max()*1000)])
    return result, stats


def colour(base, support, observed, cheek):
    """Reject blue/grey contamination in log chromaticity, preserving shading."""
    rgb = base.astype(float)+4
    samples = rgb[cheek & observed]
    if len(samples) < 32:
        return base.copy(), np.zeros_like(support)
    def chroma(c):
        return np.log(c/c.mean(-1, keepdims=True))
    center = np.median(chroma(samples), 0)
    chrom = chroma(rgb)
    deficit = (center[0]-center[2]) - (chrom[..., 0]-chrom[..., 2])
    mask = em.smoothstep(np.clip((deficit-.045)/.16, 0, 1))*support
    # Preserve warm rim colour. Keep uncertain shadows above a cheek-relative floor.
    target = np.exp(center+[.04, -.015, -.025])
    target /= target.mean()
    value = rgb.mean(-1, keepdims=True)
    floor = .85*np.median(samples.mean(1))
    corrected = target*np.maximum(value, floor)
    out = rgb + mask[..., None]*(corrected-rgb)
    return np.clip(np.rint(out-4), 0, 255).astype(np.uint8), mask > 0


def build(root, out):
    from ..rig.gnm_model import GNMModel
    from ..rig.bake import rasterize_uv
    from ..reconstruction.observations import sha256
    source = root/'scene'
    shutil.copytree(source, out/'scene')
    scene = json.loads((source/'scene.json').read_text())
    candidate = Path(scene['candidate'])
    with np.load(source/'scene_assets.npz') as z:
        data = dict(z)
    p, t, uv, profile = [data['skin_'+key] for key in ('positions','triangles','uvs','profile_weight')]
    ear = GNMModel().group('ears')[data['skin_native_ids']]
    base = np.array(Image.open(candidate/'skin_basecolor.png').convert('RGB'))
    observed = np.array(Image.open(candidate/'skin_coverage.png').convert('L')) > 0
    with np.load(root/'skin/skin_detail.npz') as z:
        cheek = z['region_masks'][8:10].max(0) > .5
    ids, _ = rasterize_uv(uv.reshape(-1,2), np.arange(uv.size//2).reshape(-1,3), len(base))
    support = (ids >= 0) & ear[t].any(1)[ids]
    corrected, changed = colour(base, support, observed, cheek)
    Image.fromarray(corrected).save(out/'ear_color.png')
    Image.fromarray(changed.astype(np.uint8)*255).save(out/'correction.png')
    for _ in range(2):
        p, t, uv, ear, profile = refine(p, t, uv, ear, profile)
    rounded = fair(p, t, ear)
    updated, stats = sculpt(rounded, t, ear)
    stats['fairing_mm'] = float(np.max(np.linalg.norm(rounded-p, axis=1))*1000)
    # The refined mesh has no native animation bindings. Never export it as the rig.
    data.pop('skin_native_ids')
    scene['static_ear_detail'] = True
    (out/'scene/scene.json').write_text(json.dumps(scene, indent=2))
    # Fade the local cavity term across the seam, including shared root vertices.
    border = t[~ear[t].all(1)]
    distance = cKDTree(updated[np.unique(border)]).query(updated)[0]
    data['auricle_weight'] = em.smoothstep(distance/.005).astype(np.float32)
    data['auricle_mask'] = ear
    data.update(skin_positions=updated, skin_triangles=t, skin_uvs=uv, skin_profile_weight=profile)
    np.savez_compressed(out/'scene/scene_assets.npz', **data)
    return dict(ears=stats, corrected=int(changed.sum()), corrected_observed=int((changed & observed).sum()),
                source_sha256=sha256(candidate/'skin_basecolor.png'), static_only=True)
