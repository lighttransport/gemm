"""Robust staged PCA portrait fit with neutral identity and per-view expression.

Original least-squares objective; camera translation is nuisance, not metric
scale recovery. Single-view identity/expression ambiguity is reported explicitly.
"""
import sys as _sys
import hashlib
from pathlib import Path
import numpy as np
from .reference import Camera


def topology_hash(triangles):
    import hashlib
    return hashlib.sha256(np.asarray(triangles, '<i4').tobytes()).hexdigest()


def safe_geometry(base, candidate, triangles):
    a, b = base[triangles], candidate[triangles]
    n0 = np.cross(a[:, 1]-a[:, 0], a[:, 2]-a[:, 0])
    n1 = np.cross(b[:, 1]-b[:, 0], b[:, 2]-b[:, 0])
    area0, area1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    active = area0 > 1e-12
    return bool(np.isfinite(candidate).all() and (area1[active] > area0[active]*.1).all()
                and (np.sum(n0[active]*n1[active], axis=1) > 0).all())


def anchor_indices(vertices, camera, anchors, anatomical=None):
    """Explicit ids override fixed anatomy; unknown names use a provisional fallback.

    Known names never select correspondence from the portrait's projected pixels.
    A centroid attachment may span several vertices (for example eyelid centres).
    """
    xy, z = camera.project(vertices)
    out = []
    for name, a in anchors.items():
        if 'vertex' in a or 'vertices' in a:
            i = np.asarray(a.get('vertices', [a.get('vertex')]),int)
            if i.ndim!=1 or not 1<=len(i)<=32 or (i<0).any() or (i>=len(vertices)).any():
                raise ValueError('anchor vertex outside model')
        elif anatomical and name in anatomical:
            i = np.asarray(anatomical[name],int)
        else:
            d = np.linalg.norm(xy - a['xy'], axis=1)
            valid = np.flatnonzero((d < d.min()+2) & (z > 0))
            i = np.array([int(valid[np.argmin(z[valid])]) if len(valid) else int(np.argmin(d))])
        out.append((name, i, np.asarray(a['xy'], float), float(a.get('weight', 1))))
    return out


def attached_point(vertices, row, anchors):
    ids = row[1]
    weight = np.asarray(anchors[row[0]].get('barycentric', np.full(len(ids),1/len(ids))),float)
    if weight.shape != ids.shape or not np.isfinite(weight).all() or (weight<0).any() or abs(weight.sum()-1)>1e-5:
        raise ValueError('invalid barycentric landmark weights')
    return (vertices[...,ids,:]*weight[:,None]).sum(-2)


def initialize(source, subject):
    """Align model anatomy to analytic eyes before weak surface fitting.

Eye positions anchor the metric frame; generated hair/neck never determine
head height or move the model's sockets. This is a neutral initialization.
"""
    if source.eye_centers is None:
        raise ValueError('face source lacks anatomical eye centres')
    source_eyes = np.asarray(source.eye_centers)
    target = np.array([e['center'] for e in subject.eyes])
    def basis(eyes):
        x = eyes[1]-eyes[0]
        x /= np.linalg.norm(x)
        z = np.cross(x,[0,1,0]);z /= np.linalg.norm(z)
        y = np.cross(z,x)
        return np.column_stack((x,y,z))
    rotation = basis(target) @ basis(source_eyes).T
    scale = np.linalg.norm(target[1]-target[0])/np.linalg.norm(source_eyes[1]-source_eyes[0])
    p = scale*(source.vertices-source_eyes.mean(0)) @ rotation.T+target.mean(0)
    return p, float(scale), rotation, np.zeros(0)


def fit(source, initial, views, *, scale=1., rotation=None, max_modes=24, iterations=80, surface_prior=None,
        freeze_pose=False, expression_groups=None, seed=None, fixed_pose_views=()):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from scipy.spatial import cKDTree
    rotation = np.eye(3) if rotation is None else rotation
    identity = source.identity_basis
    expr = source.expression_basis
    expression_names = getattr(source,'expression_names',None)
    authored = False
    if expr is None and getattr(source,'authored_shapes',{}):
        expression_names = sorted(source.authored_shapes)
        expr = np.stack([source.authored_shapes[name] for name in expression_names])
        authored = True
    # Compact optimization basis; full export topology remains unchanged.
    ib = np.zeros((0, len(initial), 3)) if identity is None else scale*identity[:max_modes] @ rotation.T
    expression_modes = np.zeros(0, int) if expr is None else np.argsort(-np.mean(expr**2, axis=(1,2)))[:12]
    eb = np.zeros((0, len(initial), 3)) if expr is None else scale*expr[expression_modes] @ rotation.T
    ni, ne, nv = len(ib), len(eb), len(views)
    groups=list(range(nv)) if expression_groups is None else list(expression_groups)
    if len(groups)!=nv:raise ValueError('expression group count mismatch')
    unique=list(dict.fromkeys(groups));group_index=[unique.index(g) for g in groups];ng=len(unique)
    cams = [Camera.from_dict(v['camera']) for v in views]
    from .correspondence import attachments, occlusion_weight
    anatomical = attachments(source)
    anchors = [anchor_indices(initial, c, v.get('anchors', {}), anatomical) for c, v in zip(cams, views)]
    anchors = [[(name,ids,xy,w*occlusion_weight(v,xy)) for name,ids,xy,w in rows] for v,rows in zip(views,anchors)]
    if sum(sum(a[3]>0 for a in rows) for rows in anchors) < 4:
        raise ValueError('geometry fitting needs at least four weighted anchors')
    prior_ids = np.arange(0,len(initial),max(1,len(initial)//500))
    prior_target, prior_normal, prior_weight = None, None, None
    if surface_prior is not None:
        from ..rig.common import vertex_normals
        surface, normals = surface_prior
        dist, nearest = cKDTree(surface).query(initial[prior_ids])
        prior_target, prior_normal = surface[nearest], normals[nearest]
        agreement = (vertex_normals(initial,source.triangles)[prior_ids]*prior_normal).sum(1)
        prior_weight = (agreement>.75)*(dist<.01)*.2
    directions = np.column_stack((np.cos(np.linspace(0,2*np.pi,32,endpoint=False)),
                                  np.sin(np.linspace(0,2*np.pi,32,endpoint=False))))
    from .silhouette import prepare
    # Long hair can hide almost all of the outline: drop the term for that view
    # (landmarks + prior still fit) and report it instead of failing.
    silhouette_dropped = []
    silhouettes = [prepare(initial,source.triangles,c,v,notes=silhouette_dropped) for c,v in zip(cams,views)]
    eye_guard = np.linalg.norm(initial,axis=1)<0  # no implicit anatomical guess
    if source.eye_centers is not None:
        # Initial model eye centres have already been transformed to H's origin.
        eye_h = np.array([initial[anatomical[name]].mean(0) for name in ('eye_right','eye_left')]) if all(name in anatomical for name in ('eye_right','eye_left')) else scale*(source.eye_centers-source.eye_centers.mean(0))@rotation.T
        eye_guard = np.min(np.linalg.norm(initial[:,None]-eye_h[None],axis=2),axis=1)<.022
    # Pose translation and expression are independent per view; shared identity.
    count = ni + ng*(6+ne)
    x = np.zeros(count)
    if seed:
        coefficients=np.asarray(seed.get('identity_coefficients',[]))
        x[:min(ni,len(coefficients))]=coefficients[:ni]
        for j in range(nv):
            off=ni+group_index[j]*(6+ne)
            x[off:off+3]=seed['pose_translations'][j]
            x[off+3:off+6]=seed['pose_rotations'][j]
            old=dict(zip(seed['expression_modes'],seed['expression_coefficients'][j]))
            x[off+6:off+6+ne]=[old.get(int(mode),0) for mode in expression_modes]
    def split(x, j):
        off = ni+group_index[j]*(6+ne)
        return x[:ni], x[off:off+3], x[off+6:off+6+ne], x[off+3:off+6]
    def neutral(x):
        return initial + np.einsum('i,ivc->vc', x[:ni], ib)
    def objective(x):
        p = neutral(x)
        residual = []
        for j, c in enumerate(cams):
            _, trans, expression, pose_rotation = split(x, j)
            attachments_p = np.array([attached_point(p,a,views[j]['anchors']) for a in anchors[j]])
            attachments_e = np.stack([attached_point(eb,a,views[j]['anchors']) for a in anchors[j]],axis=1)
            moving = (attachments_p + np.einsum('i,ivc->vc', expression, attachments_e)) @ Rotation.from_rotvec(pose_rotation).as_matrix().T + trans
            pixels, depth = c.project(moving)
            target = np.array([a[2] for a in anchors[j]])
            weights = np.sqrt([a[3] for a in anchors[j]])[:, None]
            residual.extend(((pixels-target)*weights/3).reshape(-1))
            residual.extend(np.minimum(depth-.02, 0)*1000)
            residual.extend(expression*(12 if views[j].get('synthetic') else 3))
            residual.extend(trans*100)
            residual.extend(pose_rotation*.5)
            if silhouettes[j] is not None:
                from .silhouette import residual as silhouette_residual
                posed = (p + np.einsum('i,ivc->vc',expression,eb)) @ Rotation.from_rotvec(pose_rotation).as_matrix().T + trans
                residual.extend(silhouette_residual(posed,c,silhouettes[j]))
            elif view_silhouette := views[j].get('silhouette'):
                posed = (p + np.einsum('i,ivc->vc',expression,eb)) @ Rotation.from_rotvec(pose_rotation).as_matrix().T + trans
                projected,depth_all = c.project(posed)
                support = (projected[depth_all>.02] @ directions.T).max(0)
                target_support = (np.asarray(view_silhouette) @ directions.T).max(0)
                residual.extend((support-target_support)*.05)
        residual.extend(x[:ni]*.6)
        if prior_target is not None:
            plane = ((p[prior_ids]-prior_target)*prior_normal).sum(1)
            residual.extend(np.clip(plane,-.005,.005)*prior_weight*100)
        residual.extend(((p[eye_guard]-initial[eye_guard])*200).reshape(-1))
        # Weak surface prior: initialization is not a hard projection target.
        sample = np.arange(0, len(initial), max(1, len(initial)//500))
        residual.extend(((p[sample]-initial[sample])*50).reshape(-1))
        return np.asarray(residual)
    lo, hi = np.full(count, -2.), np.full(count, 2.)
    for j in range(ng):
        off = ni+j*(6+ne)
        lo[off:off+3], hi[off:off+3] = -.03, .03
        lo[off+3:off+6], hi[off+3:off+6] = -.8, .8
        if authored:
            lo[off+6:off+6+ne],hi[off+6:off+6+ne] = 0,1
    # A seed from an earlier (differently bounded) solve may sit outside these bounds; least_squares rejects that.
    x = np.clip(x, lo, hi)
    # Camera/pose first, then shared identity and expression.
    pose_ids = np.array([ni+j*(6+ne)+k for j in range(ng) for k in range(6)], int)
    fixed_groups = {group_index[i] for i in fixed_pose_views}
    fixed_ids = np.array([ni+j*(6+ne)+k for j in fixed_groups for k in range(6)], int)
    variable_pose_ids = np.setdiff1d(pose_ids, fixed_ids)
    def pose_fun(y):
        xx = x.copy()
        xx[variable_pose_ids] = y
        return objective(xx)
    if not freeze_pose and len(variable_pose_ids):
        pose = least_squares(pose_fun, x[variable_pose_ids], bounds=(lo[variable_pose_ids], hi[variable_pose_ids]),
                             loss='soft_l1', max_nfev=iterations)
        x[variable_pose_ids] = pose.x
    before = float(np.mean(objective(np.zeros(count))**2))
    active=np.setdiff1d(np.arange(count),pose_ids if freeze_pose else fixed_ids)
    if not len(active):raise ValueError('no free shape parameters with fixed pose')
    def active_objective(parameters):
        full=x.copy();full[active]=parameters;return objective(full)
    solve = least_squares(active_objective, x[active], bounds=(lo[active], hi[active]), loss='soft_l1', max_nfev=iterations)
    x[active] = solve.x
    candidate = neutral(x)
    factor = 1.
    while not safe_geometry(initial, candidate, source.triangles) and factor > 1/128:
        factor *= .5
        x[:ni] *= .5
        candidate = neutral(x)
    if not safe_geometry(initial, candidate, source.triangles):
        raise ValueError('unsafe fitted topology')
    captured = []
    expression_steps = []
    for j in range(nv):
        _,trans,expression,pose_rotation = split(x,j)
        step = 1.
        moving = candidate+np.einsum('i,ivc->vc',expression,eb)
        while not safe_geometry(candidate,moving,source.triangles) and step>1/128:
            step *= .5
            expression *= .5
            moving = candidate+np.einsum('i,ivc->vc',expression,eb)
        if not safe_geometry(candidate,moving,source.triangles):
            expression[:] = 0
            moving = candidate.copy()
            step = 0
        captured.append(moving)
        expression_steps.append(step)
    after = float(np.mean(objective(x)**2))
    for j in range(nv):
        _,trans,expression,pose_rotation = split(x,j)
        rot = Rotation.from_rotvec(pose_rotation).as_matrix()
        cams[j].origin = rot.T @ (cams[j].origin-trans)
        cams[j].rotation = cams[j].rotation @ rot
    report = dict(objective_before=before, objective_after=after,
                  anatomical_anchors=anatomical,
                  anatomical_anchors_sha256=hashlib.sha256((Path(__file__).parent/'data/anatomical_anchors.json').read_bytes()).hexdigest() if anatomical else None,
                  identity_coefficients=x[:ni].tolist(), expression_coefficients=[split(x,j)[2].tolist() for j in range(nv)],
                  expression_modes=expression_modes.tolist(), expression_steps=expression_steps,
                  expression_labels=[expression_names[i] for i in expression_modes] if expression_names else None,
                  pose_rotations=[split(x,j)[3].tolist() for j in range(nv)],
                  pose_translations=[split(x,j)[1].tolist() for j in range(nv)],
                  pose_calibration='fixed' if freeze_pose else 'estimated nuisance pose',expression_groups=groups,
                  fixed_pose_views=list(fixed_pose_views),
                  anchors=[{a[0]: a[1].tolist() for a in v} for v in anchors], safe_step=factor,
                  correspondence='topology-pinned anatomy with explicit annotation overrides' if anatomical else 'provisional projected nearest vertex',
                  silhouettes=['mask distance field' if s is not None else 'convex support or absent' for s in silhouettes],
                  silhouette_dropped=silhouette_dropped,
                  converged=bool(solve.success), evaluations=solve.nfev,
                  limitations=['PCA detail only; no inferred pores in geometry',
                               'single-view identity/expression ambiguity',
                               'GNM anatomical mapping is a neutral transfer from ICT; artist review recommended',
                               'camera intrinsics and metric scale held fixed; pose is a nuisance fit',
                               'mask silhouette contour attachments fixed at initialization; large pose changes need new initialization'])
    return candidate.astype(np.float32), np.asarray(captured, np.float32), cams, report


def fit_staged_linear(source, initial, views, **kwargs):
    """Expand identity only when withheld anatomical landmarks improve.

    A portrait enables 32/64 head modes. 170 head modes require multiple
    independently calibrated directions; eye and tooth identity stays frozen.
    Withheld tracker landmarks test correspondence consistency, not true depth.
    """
    import copy
    train=copy.deepcopy(views)
    heldout=[]
    for view in train:
        names=sorted(name for name in view.get('anchors',{}) if name.startswith('mp_'))
        keep={name:view['anchors'].pop(name) for name in names[::10]}
        heldout.append(keep)
    if sum(map(len,heldout))<20:
        return fit(source,initial,views,**kwargs)
    stages=[32,64]
    camera_rot=[Camera.from_dict(v['camera']).rotation for v in views]
    independent = not any(v.get('synthetic') or v.get('camera_kind') == 'estimated' for v in views)
    if independent and len(views)>=3 and max(np.linalg.norm(r-camera_rot[0]) for r in camera_rot)>.25:
        stages.append(170)
    def validation(captured,cameras):
        errors=[]
        for i,anchors in enumerate(heldout):
            rows=anchor_indices(initial,cameras[i],anchors)
            for row in rows:
                from .correspondence import occlusion_weight
                if occlusion_weight(views[i],row[2])<=0:continue
                p=attached_point(captured[i],row,anchors)
                projected,_=cameras[i].project(p[None])
                errors.append(np.linalg.norm(projected[0]-row[2]))
        return float(np.mean(errors)) if errors else float('inf')
    accepted=None;accepted_error=float('inf');history=[]
    initial_seed = kwargs.pop('seed', None)
    for modes in stages:
        result=fit(source,initial,train,max_modes=modes,seed=accepted[3] if accepted else initial_seed,**kwargs)
        error=validation(result[1],result[2])
        take=accepted is None or error<accepted_error*.995
        history.append(dict(modes=modes,withheld_landmark_error_px=error,accepted=take))
        if take:accepted,accepted_error=result,error
        else:break
    accepted[3]['identity_stages']=history
    accepted[3]['identity_validation']='every tenth dense tracker attachment withheld; synthetic correspondence validation, not measured 3D'
    return accepted


def prior_anchor(head_prior):
    """Weight that keeps off-face expression displacement near a learned head prior."""
    if head_prior is None: return 0.
    import os
    return float(os.environ.get('VHUMAN_PRIOR_EXPRESSION_ANCHOR', head_prior.get('expression_anchor', PRIOR_EXPRESSION_ANCHOR)))


PRIOR_EXPRESSION_ANCHOR = float("inf")  # keep the learned head prior's expression (2026-12-18 benchmark)


PRIOR_FOLD_RATIO = .1


def fold_safe_expression_scale(model, beta, expression, limit=PRIOR_FOLD_RATIO):
    """Largest s in (0, 1] (bisection) with the GMR expression s*e not folding the skin against the identity-only
    rest shape. GMR on wide open smiles in real photos (2026-12-20, lao) predicts expressions at the +-3 clip whose
    blend folds the lips (area ratio -1.8), and the fit then rejects every step. Returns (s, ratio at s)."""
    from .gnm_fit import replay, area_ratio, fold_guard_triangles
    tri = fold_guard_triangles(model)
    z = np.zeros((1, 4, 3), np.float32); t = np.zeros((1, 3), np.float32)
    rest, _ = replay(model, beta, np.zeros((1, len(expression)), np.float32), z, t)
    rest = np.asarray(rest[0])
    def ratio(s):
        posed, _ = replay(model, beta, (s*np.asarray(expression, np.float32))[None], z, t)
        return float(area_ratio(rest, np.asarray(posed[0]), tri))
    r = ratio(1.)
    if r >= limit: return 1., r
    lo, hi, r_lo = 0., 1., 1.
    for _ in range(8):
        mid = .5*(lo+hi); rm = ratio(mid)
        if rm >= limit: lo, r_lo = mid, rm
        else: hi = mid
    return lo, r_lo


def fit_staged(source, initial, views, **kwargs):
    """Keep the frozen linear baseline unless full GNM improves held-out anatomy."""
    threads=kwargs.pop('threads',16)
    head_prior=kwargs.pop('head_prior',None)
    if head_prior is not None and getattr(source, 'name', None) != 'gnm_v3':
        raise ValueError('a GMR head prior needs the GNM face model')
    if getattr(source, 'name', None) != 'gnm_v3':
        return fit_staged_linear(source, initial, views, **kwargs)
    if sum(sum(name.startswith('mp_') for name in view.get('anchors',{})) for view in views)<30:
        return fit_staged_linear(source,initial,views,**kwargs)
    from .gnm_fit import solve,observation_arrays,holdout_mask,cpu_threads
    from ..rig.gnm_model import GNMModel
    from scipy.spatial.transform import Rotation
    model = GNMModel(device='cpu')
    sampled,ai,aw,_,_,names,region=observation_arrays(model,views)
    canonical=(model.data['template_vertex_positions'][sampled][ai]*aw[...,None]).sum(1)
    held=holdout_mask(names,region,canonical)
    import copy
    training_views=copy.deepcopy(views)
    for view in training_views:
        for name,withheld in zip(names,held):
            if withheld: view.get('anchors',{}).pop(name,None)
    # The legacy fit remains a reproducible baseline and a pose initializer.
    baseline_kwargs = dict(kwargs)
    baseline_kwargs['iterations'] = min(kwargs.get('iterations', 400), 80)
    with cpu_threads(threads):
        result = fit_staged_linear(source, initial, training_views, **baseline_kwargs)
    old = result[3]
    beta = np.zeros(model.identity_dim, np.float32)
    coefficients = old.get('identity_coefficients', [])
    beta[:len(coefficients)] = coefficients
    expression = np.zeros((len(views), model.expression_dim), np.float32)
    expression[:, old.get('expression_modes', [])] = old.get('expression_coefficients', [])
    if head_prior is not None:
        # Learned regressor (GMR) identity/expression replace the linear fit's; the linear fit keeps the pose.
        beta = np.asarray(head_prior['identity'], np.float32).copy()
        expression[:] = np.asarray(head_prior['expression'], np.float32)
    alignment = np.asarray(kwargs.get('rotation', np.eye(3)))
    scale = kwargs.get('scale', 1.)
    offset = initial[0]-scale*(source.vertices[0]@alignment.T)
    rotations = np.zeros((len(views), 4, 3), np.float32)
    translations = np.zeros((len(views), 3), np.float32)
    joint = model.data['template_joint_positions'][0]+np.einsum('i,ic->c', beta, model.data['joint_identity_basis'][:,0])
    for i, (r, t) in enumerate(zip(old['pose_rotations'], old['pose_translations'])):
        world = Rotation.from_rotvec(r).as_matrix()
        native = alignment.T@world@alignment
        rotations[i,0] = Rotation.from_matrix(native).as_rotvec()
        translations[i] = (native-np.eye(3))@joint + ((world@offset+np.asarray(t)-offset)@alignment)/scale
    independent = not any(v.get('synthetic') or v.get('camera_kind') == 'estimated' for v in views)
    cameras = [Camera.from_dict(v['camera']) for v in views]
    multi = independent and len(views)>=3 and max(np.linalg.norm(c.rotation-cameras[0].rotation) for c in cameras)>.25
    def run_solve(expr):
        return solve(views, identity=beta, expression=expr, rotations=rotations, translation=translations,
                   scale=scale, alignment=alignment, offset=offset, identity_modes=170 if multi else 64,
                   iterations=kwargs.get('iterations',400),threads=threads,groups=kwargs.get('expression_groups'),
                   freeze_pose=kwargs.get('freeze_pose',False), fixed_pose_views=kwargs.get('fixed_pose_views',()),model=model,
                   expression_anchor=prior_anchor(head_prior))
    try:
        fitted = run_solve(expression)
        if head_prior is not None: head_prior = dict(head_prior, expression_scale=1.)
    except ValueError as e:
        # Full GMR expression folded the fit (wide open smiles, 2026-12-20 lao): retry once with the largest
        # fold-safe scale of it. Priors that fit at full scale are never touched.
        if head_prior is None or 'unsafe native GNM' not in str(e): raise
        scale_e, fold = fold_safe_expression_scale(model, beta, expression[0])
        if scale_e >= 1.: raise
        print(f'WARNING: GMR expression folded the GNM fit; retrying at scale {scale_e:.3f}', file=_sys.stderr)
        head_prior = dict(head_prior, expression_scale=scale_e, expression_fold_ratio=fold)
        fitted = run_solve(expression*scale_e)
    diagnostics = fitted['report']
    if head_prior is not None and 'expression_scale' in head_prior:
        diagnostics['gmr_expression_scale'] = head_prior['expression_scale']; diagnostics['gmr_expression_fold_ratio'] = head_prior.get('expression_fold_ratio')
    if not diagnostics['quality_gate']:
        reasons='; '.join(str((row.get('acceptance') or {}).get('reason') or row.get('error') or 'rejected') for row in diagnostics.get('stages',[]))
        message=('GNM refinement rejected by its quality gate; FALLING BACK TO THE LINEAR FIT '
                 f'(held-out {diagnostics["before"].get("heldout_px")} px kept). Stages: {reasons or "none"}')
        diagnostics['fallback']='linear_fit'; diagnostics['warning']=message
        import sys
        print('WARNING: '+message, file=sys.stderr, flush=True)
        old['gnm_refinement'] = diagnostics
        return result
    diagnostics['fallback']=None
    exterior = np.flatnonzero(model.group('skin_exterior'))
    native_joint = model.data['template_joint_positions'][0]+np.einsum('i,ic->c',fitted['identity'],model.data['joint_identity_basis'][:,0])
    world_rotations=[];world_translations=[]
    for r,t in zip(fitted['rotations'][:,0],fitted['translation']):
        native_rotation=Rotation.from_rotvec(r).as_matrix()
        world_rotation=alignment@native_rotation@alignment.T
        world_rotations.append(Rotation.from_matrix(world_rotation).as_rotvec().tolist())
        world_translations.append((scale*alignment@((np.eye(3)-native_rotation)@native_joint+t)+offset-world_rotation@offset).tolist())
    report = dict(old, **diagnostics)
    # Keep both fits' dropped-outline records (linear seed + GNM stages).
    report['silhouette_dropped'] = ([dict(d, fit='linear') for d in old.get('silhouette_dropped') or []]
                                    + [dict(d, fit='gnm') for d in diagnostics.get('silhouette_dropped') or []])
    report.update(identity_coefficients=fitted['identity'].tolist(),
                  expression_modes=list(range(model.expression_dim)), expression_coefficients=fitted['expression'].tolist(),
                  expression_labels=model.data['expression_names'].tolist(),
                  gnm_rotations=fitted['rotations'].tolist(), gnm_translations=fitted['translation'].tolist(),
                  gnm_alignment_offset=offset.tolist(), pose_rotations=world_rotations,pose_translations=world_translations,linear_baseline=old,
                  identity_validation='spatial blocks of weighted anatomical attachments withheld')
    return fitted['neutral'][exterior], fitted['vertices'][:,exterior], cameras, report
