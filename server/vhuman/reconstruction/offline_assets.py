"""Prepare portable metric meshes, optical eyes and separate accessory priors."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .reference import Camera


def projected_plane(camera, pixels, z):
    rays=camera.rays(np.asarray(pixels))
    if (abs(rays[:,2])<1e-6).any():raise ValueError('accessory ray parallel to face plane')
    return camera.origin+rays*((z-camera.origin[2])/rays[:,2])[:,None]


def curved_cap(camera, contour, z, rings=12, rear_depth=.20):
    """Closed ray-calibrated cap; unseen depth is a bounded geometric prior.

    Front rings preserve portrait UVs. The shared silhouette ring joins a
    separate, untextured rear dome, so source badges never stretch onto sides.
    """
    contour=np.asarray(contour,float)
    # Intersect the interior half-planes to find a star-shaped polygon kernel.
    # A plain vertex mean can sit below a concave cap rim and invert the fan.
    following=np.roll(contour,-1,axis=0)
    signed=(contour[:,0]*following[:,1]-contour[:,1]*following[:,0]).sum()
    if signed<0:contour=contour[::-1]
    lo=contour.min(0);hi=contour.max(0)
    kernel=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]],float)
    for a,b in zip(contour,np.roll(contour,-1,axis=0)):
        edge=b-a;clipped=[]
        for x,y in zip(kernel,np.roll(kernel,-1,axis=0)):
            dx=edge[0]*(x-a)[1]-edge[1]*(x-a)[0]
            dy=edge[0]*(y-a)[1]-edge[1]*(y-a)[0]
            if dx>=-1e-9:clipped.append(x)
            if (dx>=0)!=(dy>=0):clipped.append(x+(y-x)*dx/(dx-dy))
        kernel=np.asarray(clipped).reshape(-1,2)
        if not len(kernel):raise ValueError('cap outline is not star-shaped; simplify its parsing contour')
    centre=kernel.mean(0);n=len(contour)
    vertices=[];faces=[];front_count=0
    for rear in (False,True):
        start=len(vertices)
        # Only the front owns the boundary; rear indices reuse that seam.
        for ring in range(rings):
            # A quarter-ellipse retains width near the rim while extending
            # over the scalp. A shrinking linear fan left the temples exposed.
            angle=ring/rings*np.pi/2
            r=np.cos(angle) if rear else 1-ring/rings
            pixels=centre+(contour-centre)*r
            depth=z-rear_depth*np.sin(angle) if rear else z+.018*np.sqrt(1-r*r)
            points=projected_plane(camera,pixels,depth)
            if rear and ring==0:continue
            vertices.extend(points)
        centre_index=len(vertices)
        vertices.extend(projected_plane(camera,centre[None],z+(-rear_depth if rear else .018)))
        def indices(ring):
            if rear and ring==0:return np.arange(n)
            return np.arange(n)+(start+(ring-1)*n if rear else start+ring*n)
        for ring in range(rings-1):
            a=indices(ring);b=indices(ring+1)
            for i in range(n):
                j=(i+1)%n
                faces.extend([[a[i],b[i],b[j]],[a[i],b[j],a[j]]])
        a=indices(rings-1)
        faces.extend([[a[i],centre_index,a[(i+1)%n]] for i in range(n)])
        if not rear:front_count=len(faces)
        else:
            faces[front_count:]=[f[::-1] for f in faces[front_count:]]
    vertices=np.asarray(vertices);faces=np.asarray(faces,int)
    triangles=vertices[faces]
    volume=np.einsum('ij,ij->i',triangles[:,0],np.cross(triangles[:,1],triangles[:,2])).sum()/6
    if volume<0:faces=faces[:,::-1]
    return vertices,faces,front_count


def glasses_temple(boundary, scalp, clearance=.003):
    """Head-space arm following the outer scalp envelope; depth is a prior."""
    boundary=np.asarray(boundary,float);scalp=np.asarray(scalp,float)
    side=1 if boundary[:,0].mean()>0 else -1
    hinge=boundary[np.argmax(side*boundary[:,0])].copy()
    depths=np.linspace(hinge[2],hinge[2]-.12,24)
    path=np.tile(hinge,(len(depths),1));path[:,2]=depths
    for i,z in enumerate(depths[1:],1):
        nearby=(abs(scalp[:,1]-hinge[1])<.008)&(abs(scalp[:,2]-z)<.008)&(side*scalp[:,0]>0)
        if nearby.any():
            outer=(side*scalp[nearby,0]).max()+clearance
            path[i,0]=side*max(side*hinge[0],outer)
        else:path[i,0]=path[i-1,0]
    # A short downward tip behind the ear, explicitly inferred from one image.
    angle=np.linspace(0,np.pi/2,9)[1:]
    hook=np.stack((np.zeros_like(angle),-.009*(1-np.cos(angle)),-.009*np.sin(angle)),-1)
    path=np.concatenate((path,path[-1]+hook))
    return path


def short_scalp_prior(labels,confidence,eye_y):
    """Require substantial unoccluded scalp evidence before a short-hair prior."""
    y,_=np.nonzero((np.asarray(labels)==17)&(np.asarray(confidence)>.4))
    return bool(len(y)>=256 and (np.asarray(labels)==18).sum()<100 and np.mean(y<eye_y)>.5)


def crown_coverage(positions,cutoff,width=.004):
    """Metric smooth transition; coverage follows native vertices under motion."""
    if width<=0 or not np.isfinite(width):raise ValueError('positive crown feather width required')
    t=np.clip((np.asarray(positions)[:,1]-cutoff)/width+.5,0,1)
    return t*t*(3-2*t)


def attachment_frames(points):
    x=points[...,1,:]-points[...,0,:]
    x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
    z=np.cross(x,points[...,2,:]-points[...,0,:])
    z/=np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
    return np.stack((x,np.cross(z,x),z),-1)


def lid_spline(ids, weights, full):
    """Interpolate the native triangle weights so the intermediate samples follow a blink."""
    u = np.linspace(0., len(ids)-1, 4*(len(ids)-1)+1)
    middle = np.rint(u).astype(int)
    delta = u-middle
    # Use linear end spans to reach both corners with continuous tangents.
    basis = np.stack([.5*(.5-delta)**2, .75-delta**2, .5*(.5+delta)**2], axis=1)
    start = middle == 0
    end = middle == len(ids)-1
    basis[start] = np.column_stack((np.zeros(start.sum()), 1-delta[start], delta[start]))
    basis[end] = np.column_stack((-delta[end], 1+delta[end], np.zeros(end.sum())))
    indices = np.clip(middle[:, None]+[-1, 0, 1], 0, len(ids)-1)
    # The first triangle defines the attachment frame for the local offset.
    indices = indices[:, [1, 0, 2]]
    anchors = ids[indices].reshape(len(u), -1)
    bary = (weights[indices]*basis[:, [1, 0, 2], None]).reshape(len(u), -1)
    roots = (full[anchors]*bary[..., None]).sum(1)

    return roots, anchors, bary


def bound_meniscus(ids, weights, full, radius, *, upper=False):
    """A tapered wet strip with a shallow front and a rounded return into the lid."""
    # Keep eight vertices per ring for contact atlas and visibility calculations.
    roots, anchors, bary = lid_spline(ids, weights, full)

    def unit(v):
        return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    tangent = unit(np.gradient(roots, axis=0))
    across = unit(np.cross(tangent, [0., 0., 1.]))
    front = np.cross(across, tangent)
    # The lid-facing edge returns below the skin. The thinner edge extends
    # towards the aperture, with a concave transition on the exposed face.
    reverse = (across[:, 1].mean() < 0) != upper
    inward = -across if reverse else across
    profile = np.array([[-.72, .48], [-.36, .87], [.05, .71], [.56, .43],
                        [1.18, .32], [.95, -.14], [.06, -.48], [-.59, -.32]])
    if reverse:
        profile = profile[::-1]
    taper = .18+.82*np.sin(np.linspace(0., np.pi, len(roots)))
    offset = (radius*taper[:, None, None])*(profile[:, 0, None]*inward[:, None]+profile[:, 1, None]*front[:, None])
    positions = (roots[:, None]+offset).reshape(-1, 3)
    frames = attachment_frames(full[anchors[:, :3]])
    local = np.einsum('nji,nkj->nki', frames, offset).reshape(-1, 3)
    binding = dict(ids=np.repeat(anchors, 8, axis=0), weights=np.repeat(bary, 8, axis=0), offsets=local)
    a = np.arange(len(positions)-8)
    b = a//8*8+(a+1)%8
    cap = np.array([(0, j+1, j) for j in range(1, 7)])
    triangles = np.vstack([np.column_stack((a, b, a+8)), np.column_stack((b, b+8, a+8)),
                           cap, cap[:, ::-1]+len(positions)-8])
    return positions, triangles, binding


def punctum_margin(path, ids, weights, full, radii):
    """Sculpt the visible lower punctum into the rim. No internal duct geometry."""
    # The path runs from temple to nose. Refine only the medial end of the
    # spline, where the opening is much smaller than one longitudinal span.
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    centre = .87*arc[-1]
    at = np.unique(np.r_[arc[np.abs(arc-centre) > .00051], centre+np.linspace(-.00048, .00048, 17)])
    at = at[(at >= 0) & (at <= arc[-1])]
    k = np.clip(np.searchsorted(arc, at, side='right')-1, 0, len(arc)-2)
    f = ((at-arc[k])/np.maximum(arc[k+1]-arc[k], 1e-12))[:, None]
    roots = (1-f)*path[k]+f*path[k+1]
    anchors = np.column_stack((ids[k], ids[k+1]))
    bary = np.column_stack(((1-f)*weights[k], f*weights[k+1]))
    radius = np.interp(at, arc, radii)
    v, t, binding = bound_tubes([roots], [anchors], [bary], full, radius, segments=24)
    radial = v.reshape(len(at), 24, 3)-roots[:, None]
    normal = radial/radius[:, None, None]
    # A shallow papilla with a recessed centre on the upward-facing surface.
    distance = np.sqrt((at[:, None]-centre)**2+np.sum((normal-[0., .6, .8])**2, axis=2)*radius[:, None]**2)
    profile = .000055*np.exp(-((distance-.00014)/.000075)**2)-.000105*np.exp(-(distance/.000085)**2)
    change = (normal*profile[..., None]).reshape(-1, 3)
    frames = attachment_frames(full[binding['ids'][:, :3]])
    binding['offsets'] += np.einsum('vji,vj->vi', frames, change)
    return v+change, t, binding


def corner_fold(unit, radii, centre, axes, ids, weights, full):
    """Taper the nasal mound into a curved fold, carried by both lid edges."""
    x, y, z = unit.T
    fold = np.exp(-((x-.62+.24*y*y)/.15)**2)
    groove = np.exp(-((x-.34+.2*y*y)/.13)**2)
    relief = (.40*fold-.28*groove)*np.maximum(z, 0.)**2
    # Spread the nasal base under the lids and recess the perimeter.
    # Keep the lateral ridge distinct from the flatter transition to skin.
    nasal = .5*(1-x)
    edge = x*x+y*y
    local = np.column_stack((x-.28*nasal**2, y*(1.18+.14*x)+.13*x,
                             .82*z+relief-.48*edge-.18*nasal))
    crest = np.clip((z-.2-.18*nasal)/.6, 0., 1.)
    crest = crest**2*(3.-2.*crest)
    vertices = centre+(local*radii)@axes
    # Most motion comes from the shared corner. The broader lateral end
    # follows the adjacent upper and lower anchors as the lids close.
    share = .22*(x+1.)*.5
    influence = np.column_stack((1-share, share*(1-y)*.5, share*(1+y)*.5))
    anchors = np.broadcast_to(ids.ravel(), (len(unit), ids.size))
    bary = (weights*influence[..., None]).reshape(len(unit), -1)
    roots = (full[anchors]*bary[..., None]).sum(1)
    frames = attachment_frames(full[anchors[:, :3]])
    offsets = np.einsum('vji,vj->vi', frames, vertices-roots)
    return vertices, dict(ids=anchors, weights=bary, offsets=offsets, crest=crest.astype(np.float32))


def bound_tubes(paths,root_ids,root_weights,full,radius, *, segments=8):
    """Small surface-bound tubes for wet lines and eyelashes, in metric H."""
    positions=[];triangles=[];ids=[];weights=[]
    angle=np.linspace(0,2*np.pi,segments,endpoint=False)
    for path,attachments,barycentric in zip(paths,root_ids,root_weights):
        start=len(positions);direction=np.gradient(path,axis=0)
        direction/=np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1e-12)
        x=np.cross(direction,np.array([0,1.,0]))
        bad=np.linalg.norm(x,axis=-1)<1e-8
        x[bad]=np.cross(direction[bad],np.array([1.,0,0]))
        x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
        y=np.cross(direction,x)
        for i,p in enumerate(path):
            positions.extend(p+(radius if np.isscalar(radius) else radius[i])*(np.cos(angle)[:,None]*x[i]+np.sin(angle)[:,None]*y[i]))
            ids.extend([attachments[i]]*segments);weights.extend([barycentric[i]]*segments)
        for i in range(len(path)-1):
            for j in range(segments):
                a=start+i*segments+j;b=start+i*segments+(j+1)%segments
                triangles.extend([[a,b,a+segments],[b,b+segments,a+segments]])
    positions=np.asarray(positions);triangles=np.asarray(triangles);ids=np.asarray(ids);weights=np.asarray(weights)
    roots=(full[ids]*weights[:,:,None]).sum(1)
    frames=attachment_frames(full[ids[:,:3]])
    offsets=np.einsum('vij,vj->vi',frames.transpose(0,2,1),positions-roots)
    return positions,triangles,dict(ids=ids,weights=weights,offsets=offsets)


RUNTIME_EYE_TRIANGLES = 1500      # eyeball shell + iris + pupil cup per side
RUNTIME_EYE_PARTS = ('runtime_eye', 'runtime_iris', 'runtime_pupil', 'eyeshell')


def runtime_eye_parts(part, side, joint, eye_params, profile, place_eye, lid_polygon_eye, medial_sign):
    """The real-time optical parts of one eye: a ~1.2k-triangle welded shell
    (shaded analytically by the mesh eye material; standard viewers see its
    transmission material over the iris disk), a coarse iris disk and pupil
    cup, and a head-bound occlusion cap with per-vertex lid-contact shadow
    in its U coordinate. `lid_polygon_eye` is the fissure outline in the
    eye frame (metres); `part` is the scene's part recorder."""
    from ..eye import geometry, optics
    from ..eye import params as params_module
    from ..head import eyeshell
    shell = geometry.runtime_shell(profile)
    idx = shell.indices.reshape(-1, 3)
    part(side + '_runtime_eye', place_eye(shell.positions), idx, shell.uvs[idx], 'cornea', joint=joint, runtime=True)
    disk = geometry.runtime_iris(eye_params, profile)
    idx = disk.indices.reshape(-1, 3)
    pupil_radius = optics.iris_radius(eye_params, profile) * params_module.pupil_ratio(eye_params)
    radius = np.linalg.norm(disk.positions[:, :2], axis=1)
    idx = idx[(radius[idx] >= pupil_radius).all(1)]
    part(side + '_runtime_iris', place_eye(disk.positions), idx, disk.uvs[idx], 'iris', joint=joint, runtime=True)
    segments = 24
    angle = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    z = profile.iris_z(eye_params['optics']['chamber_depth'])
    ring = np.stack((np.cos(angle) * pupil_radius * 1.4, np.sin(angle) * pupil_radius * 1.4, np.full(segments, z - .0002)), -1)
    cup = np.concatenate((np.array([[0, 0, z - .004]]), ring))
    faces = np.stack((np.zeros(segments, int), np.arange(segments) + 1, np.roll(np.arange(segments), -1) + 1), -1)
    part(side + '_runtime_pupil', place_eye(cup), faces, np.zeros((segments, 3, 2)), 'pupil', joint=joint, runtime=True)
    cap = eyeshell.shell_mesh(rings=6, segments=24, profile=profile)
    alpha = eyeshell.cap_occlusion(cap.positions[:, :2].astype(np.float64), lid_polygon_eye[:, :2], medial_sign)
    uv = np.stack((alpha, np.zeros_like(alpha)), -1).astype(np.float32)
    idx = cap.indices.reshape(-1, 3)
    # The cap follows the head (the lids), not the eyeball: joint 1.
    part(side + '_eyeshell', place_eye(cap.positions), idx, uv[idx], 'eyeshell', joint=1, runtime=True)
    return dict(shell_triangles=int(len(shell.indices)), cap_triangles=int(len(cap.indices)),
                cap_alpha_max=float(alpha.max()), cap_alpha_min=float(alpha.min()))


def enamel_tip(positions, triangles, *, upper):
    """Connected-component (per crown) normalised height: 1 at the incisal edge, 0 at the cervical margin."""
    parent=np.arange(len(positions))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b,c in triangles:
        for x in (b,c):parent[root(int(x))]=root(int(a))
    labels=np.array([root(i) for i in range(len(positions))]);factor=np.zeros(len(positions),np.float32)
    for component in np.unique(labels):
        ids=np.flatnonzero(labels==component);y=positions[ids,1];f=(y-y.min())/max(float(np.ptp(y)),1e-6)
        factor[ids]=1-f if upper else f
    return factor


EYE_JOINTS=(2,3)
EYE_SOCKET_RADIUS=.025


def follow_eye_sockets(joints,full_neutral,full_captured,radius=EYE_SOCKET_RADIUS):
    """Move the eye joints with the skin around each socket.

    GNM joints are evaluated from the identity only, while full_captured adds the fitted expression
    offset, which can carry a rigid shift of several centimetres. Eyes placed on the neutral joints
    then float in front of (or sink behind) the fitted lids. Returns (joints, shift_m per eye joint)."""
    joints=np.array(joints,np.float64,copy=True);neutral=np.asarray(full_neutral,np.float64)
    neutral=neutral[0] if neutral.ndim==3 else neutral
    delta=np.asarray(full_captured,np.float64)-neutral;shift={}
    for j in EYE_JOINTS:
        near=np.linalg.norm(neutral-joints[j],axis=1)<radius
        if near.sum()<20:continue
        shift[j]=np.median(delta[near],axis=0);joints[j]+=shift[j]
    return joints,{int(k):v.tolist() for k,v in shift.items()}


def prepare(candidate, out, *, accessories='keep', detail_preset='mature',head_fit=None,parsing_model=None,
            include_hair=True,fit_eyes=False,eyes=None,material_overrides=None):
    """eyes: optional eye_personalize output directory (eyes.json [+ iris_plate.npz]); its eye_param_overrides are
    applied before validation and the photo iris plate replaces the procedural iris structure."""
    import cv2
    from ..face_parsing import FaceParser
    from ..rig.gnm_model import GNMModel
    from ..rig.common import vertex_normals
    from ..eye import assets,geometry,iris,optics,sclera
    from ..eye import params as params_module
    from .skin_detail import build
    candidate,out=Path(candidate),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    from .provenance import validate_candidate
    manifest=validate_candidate(candidate)
    camera=Camera.from_dict(manifest['geometry']['fitted_cameras'][0])
    with np.load(candidate/'geometry.npz',allow_pickle=False) as z:
        if 'full_captured' not in z:raise ValueError('offline rendering needs complete GNM anatomy; rebuild candidate')
        full=z['full_captured'][0];tri=z['full_triangles'];uv=z['full_triangle_uvs']
        joints=z['gnm_joint_positions'];component=z['full_component_ids'];names=z['component_names']
        if 'full_neutral' in z:joints,eye_socket_shift=follow_eye_sockets(joints,z['full_neutral'],full-z['lid_shift'] if 'lid_shift' in z else full)     # the lids slid over the eyeball; it stays
        else:eye_socket_shift=None
        # Optional refined ears: surface-bound vertices replacing native ear faces.
        bound_keys=('dense_captured','dense_triangles','dense_triangle_uvs','bind_ids','bind_weights','bind_offsets','removed_triangles')
        ear=({k:z['ear_'+k] for k in bound_keys} if 'ear_dense_triangles' in z else None)
        # Optional refined mouth lining with a per-pose lip/arch contact deformer.
        sock=({k:z['sock_'+k] for k in bound_keys} if 'sock_dense_triangles' in z else None)
        if sock is not None:sock['contact']={k:z['sock_contact_'+k] for k in ('active','weight','candidates','params','edges')}
    model=GNMModel();parts=[];runtime_parts=[];arrays={}
    def part(name,positions,triangles,texcoords,material, *, native=False, joint=None,surface=None,runtime=False,optical=False):
        ids,remapped=np.unique(triangles,return_inverse=True)
        arrays[name+'_positions']=np.asarray(positions[ids],np.float32)
        arrays[name+'_triangles']=np.asarray(remapped.reshape(-1,3),np.int32)
        arrays[name+'_uvs']=np.asarray(texcoords,np.float32)
        if native:arrays[name+'_native_ids']=ids
        if surface:
            for key,value in surface.items():arrays[name+'_surface_'+key]=value[ids]
        record=dict(name=name,material=material,native=native,joint=joint,surface_bound=bool(surface))
        if optical:record['optical']=True
        (runtime_parts if runtime else parts).append(record)
    def append_bound(name,ear):
        # Native vertices keep their GNM ids; appended vertices follow anchor triangles
        # exactly like attachment-bound parts (barycentric root + attachment-frame offset).
        native_ids=arrays[name+'_native_ids'];count=len(full);t=ear['dense_triangles']
        if not np.isin(t[t<count],native_ids).all():raise ValueError('refined patch boundary is not on the part: '+name)
        local=np.where(t<count,np.searchsorted(native_ids,np.minimum(t,count-1)),len(native_ids)+t-count)
        arrays[name+'_positions']=np.concatenate((arrays[name+'_positions'],ear['dense_captured'].astype(np.float32)))
        arrays[name+'_triangles']=np.concatenate((arrays[name+'_triangles'],local.astype(np.int32)))
        arrays[name+'_uvs']=np.concatenate((arrays[name+'_uvs'],ear['dense_triangle_uvs'].astype(np.float32)))
        arrays[name+'_bound_ids']=ear['bind_ids'].astype(np.int64)
        arrays[name+'_bound_weights']=ear['bind_weights'].astype(np.float64)
        arrays[name+'_bound_offsets']=ear['bind_offsets'].astype(np.float64)
        part_record=next(p for p in parts if p['name']==name);part_record['bound_vertices']=int(len(ear['dense_captured']))
        if 'contact' in ear:
            # Contact indices refer to the appended bound vertices; shift into part-vertex order.
            c=ear['contact'];arrays[name+'_contact_active']=(c['active']+len(native_ids)).astype(np.int64)
            for key in ('weight','candidates','params'):arrays[name+'_contact_'+key]=c[key]
            arrays[name+'_contact_edges']=(c['edges']+len(native_ids)).astype(np.int64)
    for i,name in enumerate(names):
        if name in ('left_eye','right_eye'):continue
        selected=component==i
        material='skin' if name=='skin' else 'tongue' if name=='tongue' else 'teeth'
        if material=='teeth':
            gum=model.group('gums')[tri].all(1)
            for kind,mask in [('teeth',selected&~gum),('gums',selected&gum)]:
                if mask.any():part(str(name)+'_'+kind,full,tri[mask],uv[mask],kind,native=True)
        elif material=='skin':
            cavity=model.group('mouth_sock')[tri].all(1)
            skin_faces=selected&~cavity
            if ear is not None:
                skin_faces[ear['removed_triangles']]=False
            part('skin',full,tri[skin_faces],uv[skin_faces],'skin',native=True)
            if ear is not None:append_bound('skin',ear)
            cavity_faces=selected&cavity
            if sock is not None:cavity_faces[sock['removed_triangles']]=False
            if sock is not None:
                # The refined lining replaces every sock face; only the native lip rim stays.
                rim=np.unique(sock['dense_triangles'][sock['dense_triangles']<len(full)])
                arrays['mouth_cavity_native_ids']=rim;arrays['mouth_cavity_positions']=full[rim].astype(np.float32)
                arrays['mouth_cavity_triangles']=np.zeros((0,3),np.int32);arrays['mouth_cavity_uvs']=np.zeros((0,3,2),np.float32)
                parts.append(dict(name='mouth_cavity',material='cavity',native=True,joint=None,surface_bound=False))
                append_bound('mouth_cavity',sock)
            elif cavity_faces.any():part('mouth_cavity',full,tri[cavity_faces],uv[cavity_faces],'cavity',native=True)
        else:part(str(name),full,tri[selected],uv[selected],material,native=True)
    head_folder=candidate.parents[1]
    fit_path=Path(head_fit) if head_fit is not None else head_folder/'fit.json'
    from .observations import sha256
    fit_document=json.loads(fit_path.read_text())
    eye_params=fit_document['eye_params']
    eye_personalization=None;iris_plate=None
    if eyes is not None:
        eyes=Path(eyes);eye_personalization=json.loads((eyes/'eyes.json').read_text())
        for group,values in eye_personalization.get('eye_param_overrides',{}).items():
            eye_params.setdefault(group,{}).update(values)
        if eye_personalization.get('plate'):
            with np.load(eyes/eye_personalization['plate'],allow_pickle=False) as plate:
                iris_plate=dict(masks=plate['masks'].astype(np.float32),photo=plate['photo'].astype(np.float32))
    eye_params=params_module.validate(eye_params)
    image=np.asarray(Image.open(candidate/'portrait.png').convert('RGB'))
    Image.fromarray(image).save(out/'accessory_source.png')
    labels,confidence=FaceParser(model=parsing_model).predict(image)
    pupil_status='source eye fitting estimate'
    if (labels==6).sum()>20 and any(e.get('color',{}).get('status','').startswith('native iris') for e in fit_document['eyes']):
        # The native tracker observes iris rings, not pupil boundaries. A dark
        # glasses frame is not pupil evidence; retain a labelled default ratio.
        eye_params['pupil']['dilation']=1.;eye_params['pupil']['scale']=1.
        pupil_status='authored 0.30 ratio under glasses; no pupil boundary measurement'
    profile=optics.profile_from_params(eye_params)
    iris_res=512
    if iris_plate is not None:
        iris_res=int(iris_plate['masks'].shape[0])
        iris_tex=iris.IrisTextures(iris_res,iris_plate['masks'],iris.noise.normal_map(iris_plate['masks'][...,0]*.6,strength=iris_res/64.),None,0.,iris_plate['photo'])
        it,st=assets.structures(eye_params,iris_res,iris_tex=iris_tex)
    else:
        it,st=assets.structures(eye_params,512)
    appearance=(eye_personalization or {}).get('appearance_v2')
    if appearance:
        from ..agentic import eye_appearance
        eye_appearance.bake(eyes,out,appearance,eye_params,it,sclera.sampler(st,eye_params))
    Image.fromarray(assets.srgb_u8(iris.bake_color(it,eye_params,iris_res,sclera.sampler(st,eye_params)))).save(out/'iris.png')
    Image.fromarray(assets.normal_u8(iris.bake_normal(it,eye_params,iris_res))).save(out/'iris_normal.png')
    Image.fromarray(assets.srgb_u8(assets.eye_basecolor(eye_params,it,st,iris_res))).save(out/'eye_unified.png')
    Image.fromarray(assets.to_u8(assets.eye_tissue_factor(eye_params,512))).save(out/'eye_tissue_factor.png')
    shell_textures=assets.shell_textures(eye_params,st,512)
    Image.fromarray(shell_textures['base']).save(out/'sclera.png')
    Image.fromarray(shell_textures['normal']).save(out/'eye_shell_normal.png')
    Image.fromarray(assets.sclera_vessel_texture(st,512)).save(out/'sclera_vessels.png')
    Image.fromarray(assets.to_u8(sclera.isotropic_vessels(eye_params,512))).save(out/'sclera_vessels_all.png')
    eye_mo = material_overrides or {}
    if eye_mo.get('sclera_curvy_vessels',0.) >= .5:
        Image.fromarray(assets.to_u8(sclera.isotropic_vessels(eye_params,512,curvy=True))).save(out/'sclera_vessels_curvy.png')
    if eye_mo.get('sclera_irregular_vessels',0.) >= .5:
        Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512))).save(out/'sclera_vessels_irregular.png')
        if eye_mo.get('sclera_dense_vessels',0.) >= .5:
            Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True))).save(out/'sclera_vessels_dense.png')
            if eye_mo.get('sclera_vessel_lines_only',0.) >= .5:
                Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False))).save(out/'sclera_vessels_lines.png')
                if eye_mo.get('sclera_vessel_density',0.) >= .5:
                    density = min(1., max(0., eye_params['sclera']['vascularity_intensity'] / 2.))
                    Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False,density=density))).save(out/'sclera_vessels_sparse.png')
                    if eye_mo.get('sclera_vessel_organic',0.) >= .5:
                        Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False,density=density,organic=True))).save(out/'sclera_vessels_organic.png')
                        if eye_mo.get('sclera_vessel_organic_dense',0.) >= .5:
                            Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False,density=density,organic=True,organic_dense=True))).save(out/'sclera_vessels_organic_dense.png')
                            if eye_mo.get('sclera_vessel_guided',0.) >= .5:
                                Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False,density=density,organic=True,organic_dense=True,guided=True))).save(out/'sclera_vessels_guided.png')
                                if eye_mo.get('sclera_vessel_selfsafe',0.) >= .5:
                                    Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False,density=density,organic=True,organic_dense=True,guided=True,avoid_self=True))).save(out/'sclera_vessels_selfsafe.png')
                                if eye_mo.get('sclera_vessel_nocross',0.) >= .5:
                                    Image.fromarray(assets.to_u8(sclera.irregular_vessels(eye_params,512,dense=True,mottling=False,density=density,organic=True,organic_dense=True,guided=True,avoid_crossings=True))).save(out/'sclera_vessels_nocross.png')
    if 'sclera_surface_microtexture' in eye_mo:
        strength = float(eye_mo['sclera_surface_microtexture'])
        if strength not in (.05, .1):raise ValueError('sclera_surface_microtexture must be .05 or .1')
        name = 'eye_surface05.png' if strength == .05 else 'eye_surface10.png'
        Image.fromarray(assets.to_u8(assets.eye_sclera_surface_microfactor(eye_params,512,strength))).save(out/name)
        if eye_mo.get('sclera_surface_fine',0.) >= .5:
            Image.fromarray(assets.to_u8(assets.eye_sclera_surface_microfactor(eye_params,512,strength,fine=True))).save(out/'eye_surface_fine.png')
    if 'sclera_microtexture' in eye_mo:
        strength = float(eye_mo['sclera_microtexture'])
        if strength not in (.1, .2):raise ValueError('sclera_microtexture must be .1 or .2')
        name = 'eye_micro10.png' if strength == .1 else 'eye_micro20.png'
        Image.fromarray(assets.to_u8(assets.eye_sclera_microfactor(eye_params,512,strength))).save(out/name)
    ocular_reports={};runtime_eye_reports={}
    from .dense_landmarks import attachments
    lid_ids,lid_weights,_=attachments();skin_ids=np.flatnonzero(model.group('skin_exterior'))
    lid_points=(full[skin_ids[lid_ids]]*lid_weights[:,:,None]).sum(1)
    LID_MARGINS={'right':([33,7,163,144,145,153,154,155,133],[33,246,161,160,159,158,157,173,133]),
                 'left':([263,249,390,373,374,380,381,382,362],[263,466,388,387,386,385,384,398,362])}
    for side,joint in [('left',2),('right',3)]:
        rotation=np.eye(3);eye_scale=1.
        if fit_eyes:
            from .ocular_fit import fit_eye
            observation=next(e for e in fit_document['eyes'] if e['side']==side)
            report=fit_eye(camera,joints[joint],profile.iris_z(eye_params['optics']['chamber_depth']),
                           optics.iris_radius(eye_params,profile),observation)
            ocular_reports[side]=report
            if report['accepted']:rotation=np.asarray(report['rotation']);eye_scale=report['scale']
        def place_eye(positions):return positions@rotation.T*eye_scale+joints[joint]
        shell=geometry.shell(profile,rings=80,segments=96)
        idx=shell.indices.reshape(-1,3)
        cornea=(shell.positions[idx,2].mean(1)>profile.z_limbus)
        for name,mask,material in [('cornea',cornea,'cornea'),('sclera',~cornea,'sclera')]:
            part(side+'_'+name,place_eye(shell.positions),idx[mask],shell.uvs[idx[mask]],material,joint=joint,optical=True)
        disk=geometry.iris_disk(eye_params,profile,rings=96 if appearance else 32,segments=96);idx=disk.indices.reshape(-1,3)
        pupil_radius=optics.iris_radius(eye_params,profile)*params_module.pupil_ratio(eye_params)
        radius=np.linalg.norm(disk.positions[:,:2],axis=1)
        idx=idx[(radius[idx]>=pupil_radius).all(1)]
        part(side+'_iris',place_eye(disk.positions),idx,disk.uvs[idx],'iris',joint=joint,optical=True)
        angle=np.linspace(0,2*np.pi,96,endpoint=False)
        z=profile.iris_z(eye_params['optics']['chamber_depth'])
        ring=np.stack((np.cos(angle)*pupil_radius*1.4,np.sin(angle)*pupil_radius*1.4,np.full(96,z-.0002)),-1)
        cup=np.concatenate((np.array([[0,0,z-.004]]),ring))
        faces=np.stack((np.zeros(96,int),np.arange(96)+1,np.roll(np.arange(96),-1)+1),-1)
        part(side+'_pupil_cup',place_eye(cup),faces,np.zeros((96,3,2)),'pupil',joint=joint,optical=True)
        # Real-time optical parts (selected by the mobile export; Blender keeps the dense ones).
        lower,upper=LID_MARGINS[side]
        polygon=np.concatenate((lid_points[upper],lid_points[lower[1:-1]][::-1]))
        polygon_eye=((polygon-joints[joint])@rotation)/eye_scale
        runtime_eye_reports[side]=runtime_eye_parts(part,side,joint,eye_params,profile,place_eye,polygon_eye,
                                                    1. if side=='right' else -1.)
    h,w=image.shape[:2]
    obs=json.loads((candidate/'observations.json').read_text())['views'][0]['anchors']
    eye_pixels=[np.asarray(obs[k]['xy']) for k in ('eye_right','eye_left')]
    ipd=float(np.linalg.norm(eye_pixels[1]-eye_pixels[0]))
    yy,xx=np.mgrid[:h,:w]
    curves={};accessory_records=[]
    if accessories=='keep':
        for side,center in zip(('right','left'),eye_pixels):
            area=(labels==6)&(abs(xx-center[0])<ipd*.55)&(abs(yy-center[1])<ipd*.4)
            py,px=np.nonzero(area)
            if len(px)<20:continue
            lo=np.array([px.min(),py.min()]);hi=np.array([px.max(),py.max()]);c=(lo+hi)/2;r=(hi-lo)/2
            angle=np.linspace(0,2*np.pi,64,endpoint=False)
            # Superellipse gives rounded rectangular lenses.
            t=np.stack((np.sign(np.cos(angle))*abs(np.cos(angle))**.6,
                        np.sign(np.sin(angle))*abs(np.sin(angle))**.6),-1)
            boundary=projected_plane(camera,c+t*r,.026)
            curves[side+'_glasses_frame']=boundary
            lens=np.concatenate([projected_plane(camera,c[None],.026),boundary])
            faces=np.stack((np.zeros(64,int),np.arange(64)+1,np.roll(np.arange(64),-1)+1),-1)
            part(side+'_glasses_lens',lens,faces,np.zeros((64,3,2)),'glass')
            curves[side+'_glasses_temple']=glasses_temple(boundary,full[model.group('skin_exterior')])
            accessory_records.append(dict(name=side+'_glasses',source='parsing silhouette + planar lens; scalp-envelope temple and ear hook are priors',
                inferred_geometry=True,temple_clearance_m=.003,temple_depth_m=.12))
        if all(s+'_glasses_frame' in curves for s in ('right','left')):
            right=curves['right_glasses_frame'];left=curves['left_glasses_frame']
            a=right[np.argmax(right[:,0])];b=left[np.argmin(left[:,0])]
            bridge=np.stack((a,(a+b)/2+[0,.007,.004],b))
            curves['glasses_bridge']=bridge
        hat=(labels==18)&(yy<min(p[1] for p in eye_pixels)-ipd*.25)
        contours,_=cv2.findContours(hat.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour=max(contours,key=cv2.contourArea)
            if cv2.contourArea(contour)>100:
                forehead=full[model.group('forehead_region')]
                cap_z=float(forehead[:,2].max())+.006
                # Suppress segmentation notches before constructing a radial shell.
                for tolerance in (3.,5.,8.,12.,16.):
                    outline=cv2.approxPolyDP(contour,tolerance,True)[:,0].astype(float)
                    try:
                        v,faces,front_count=curved_cap(camera,outline,cap_z)
                        break
                    except ValueError:
                        if tolerance==16.:raise

                pixels,_=camera.project(v)
                texture=pixels/[w,h]
                part('hat_front',v,faces[:front_count],texture[faces[:front_count]],'hat')
                part('hat_back',v,faces[front_count:],texture[faces[front_count:]],'hat_cloth')
                accessory_records.append(dict(name='hat',source='parsed outline and ray-projected front; curved hidden cloth dome is an artist prior',
                    inferred_geometry=True,outline_simplification_px=tolerance,front_bulge_m=.018,rear_depth_m=.20))
    if accessories not in ('keep','omit'):raise ValueError('invalid accessories policy')
    # Visible scalp and side hair; hat pixels never seed hair.
    hair=(labels==17)&(confidence>.4)
    if not include_hair:hair[:]=False
    if (labels==18).sum()>=100:hair&=yy>min(v[1] for v in eye_pixels)-ipd*.25
    skin=model.group('skin_exterior');p=full[skin];skin_tri=model.data['triangles']
    remap=np.full(len(full),-1,int);remap[np.flatnonzero(skin)]=np.arange(skin.sum())
    allowed=skin[skin_tri].all(1);normals=vertex_normals(p,remap[skin_tri[allowed]])
    projected,_=camera.project(p)
    hy,hx=np.nonzero(hair);rng=np.random.default_rng(19)
    short_hair=include_hair and short_scalp_prior(labels,confidence,min(v[1] for v in eye_pixels))
    from .reference import srgb_to_linear
    # Dark quartile resists skin pixels mixed into a cropped short hairline.
    samples=image[hy,hx,:3] if len(hy) else np.array([[160,158,151]])
    if short_hair:
        samples=samples[samples.mean(1)<=np.percentile(samples.mean(1),25)]
    source_hair_color=srgb_to_linear(np.median(samples,axis=0)/255.)
    hair_color=source_hair_color*(.25 if short_hair else 1.)
    facing=(normals*((camera.origin-p)/np.maximum(np.linalg.norm(camera.origin-p,axis=1)[:,None],1e-9))).sum(1)>.1
    crown_cutoff=None
    if short_hair:
        from scipy.ndimage import gaussian_filter
        # Source silhouette anti-aliasing, separate from inferred metric coverage.
        coverage=gaussian_filter(hair.astype(float),sigma=1.)
        Image.fromarray(np.uint8(np.clip(coverage*255+.5,0,255))).save(out/'hair_coverage.png')
        pixel=np.floor(projected).astype(int)
        valid=(pixel[:,0]>=0)&(pixel[:,0]<w)&(pixel[:,1]>=0)&(pixel[:,1]<h)&facing&(abs(p[:,0])<.025)
        ids=np.flatnonzero(valid);ids=ids[hair[pixel[ids,1],pixel[ids,0]]]
        crown_cutoff=float(np.percentile(p[ids,1],5)*.95) if len(ids) else .08
        arrays['skin_hair_crown']=crown_coverage(arrays['skin_positions'],crown_cutoff).astype(np.float32)
        source_pixels,_=camera.project(arrays['skin_positions'])
        source_uv=source_pixels/[w,h]
        arrays['skin_source_uvs']=source_uv[arrays['skin_triangles']].astype(np.float32)
    hair_paths=[];hair_roots=[];hair_triangles=[];hair_weights=[]
    if len(hx) and facing.any():
        from .reference import rasterize
        scalp_tri=remap[skin_tri[allowed]]
        raster_ids,raster_bary,_=rasterize(p,scalp_tri,camera,(w,h))
        visible=raster_ids[hy,hx]>=0
        hx,hy=hx[visible],hy[visible]
        if len(hx):
            count=min(12000 if short_hair else 5000,len(hx)*20)
            chosen=rng.choice(len(hx),count,replace=True)
            root_tri=scalp_tri[raster_ids[hy[chosen],hx[chosen]]]
            weights=raster_bary[hy[chosen],hx[chosen]]
            # Rasterized barycentric roots avoid repeated vertex-centred tufts.
            roots=(p[root_tri]*weights[...,None]).sum(1)
            root_normals=(normals[root_tri]*weights[...,None]).sum(1)
            root_normals/=np.maximum(np.linalg.norm(root_normals,axis=1)[:,None],1e-9)
            for root,normal,triangle,bary in zip(roots,root_normals,root_tri,weights):
                tangent=rng.normal(size=3);tangent-=normal*np.dot(tangent,normal)
                tangent/=max(np.linalg.norm(tangent),1e-8)
                root=root+normal*.0008+tangent*rng.uniform(0,.0003)
                length=rng.uniform(.0015,.0035) if short_hair else rng.uniform(.012,.032)
                direction=normal*(.3 if short_hair else .2)+np.array([np.sign(root[0])*.2,-.7 if short_hair else -1,0])
                direction/=np.linalg.norm(direction)
                t=np.linspace(0,1,8)
                hair_paths.append(root+t[:,None]*length*direction+(t*t)[:,None]*np.array([0,0,-.0005 if short_hair else -.006]))
                hair_roots.append(np.flatnonzero(skin)[triangle[np.argmax(bary)]])
                hair_triangles.append(np.flatnonzero(skin)[triangle]);hair_weights.append(bary)
    # Lower-lid wet line and sparse lashes use fixed anatomical attachments.
    if not np.array_equal(skin_ids,np.flatnonzero(skin)):raise ValueError('skin component ids changed during preparation')
    lash_paths=[];lash_ids=[];lash_weights=[]
    def wet_radius(path, radius):
        if not appearance:
            return radius
        return radius*(.35+.65*np.sin(np.linspace(0,np.pi,len(path))))
    layered = bool(appearance and appearance.get('layered') and eye_mo.get('eye_model_layered2', 1.) >= .5)
    for side,(lower,upper) in LID_MARGINS.items():
        meniscus=eye_mo.get('peri_meniscus',0.) >= .5 or eye_mo.get('peri_contact_atlas',0.) >= .5
        for path, suffix, radius, shift in ((lower, '_tearline', .00012, .00015),
                                             (upper, '_tearline_upper', .0001, .0001)):
            if path is upper and not meniscus:
                continue
            ids = skin_ids[lid_ids[path]]
            weights = lid_weights[path]
            if layered:
                v,t,binding = bound_meniscus(ids, weights, full, radius, upper=path is upper)
            else:
                v,t,binding = bound_tubes([lid_points[path]+[0,0,shift]], [ids], [weights], full, wet_radius(path,radius))
            part(side+suffix,v,t,np.zeros((len(t),3,2)),'tear',surface=binding)
        if eye_mo.get('peri_margin',0.) >= .5:
            # lower-lid margin rim: rounded wet pink mucosa strip just inside the lower margin (UE shows the waterline)
            if layered:
                # Follow the same arc as the tear film, omitting the terminal span at each canthus.
                roots, anchors, bary = lid_spline(skin_ids[lid_ids[lower]], lid_weights[lower], full)
                inner, ids, weights = roots[4:-4], anchors[4:-4], bary[4:-4]
            else:
                inner, ids, weights = lid_points[lower[1:-1]], skin_ids[lid_ids[lower[1:-1]]], lid_weights[lower[1:-1]]
            inner = inner+[0, -.0002, -.00015]
            if layered:
                v,t,binding = punctum_margin(inner, ids, weights, full, wet_radius(inner,.0003))
            else:
                v,t,binding = bound_tubes([inner], [ids], [weights], full, wet_radius(inner,.0003))
            part(side+'_lid_margin',v,t,np.zeros((len(t),3,2)),'caruncle',surface=binding)
        if eye_mo.get('peri_caruncle',0.) >= .5:
            # caruncle: flattened wet pink mound recessed in the medial canthus (offline port of head/eyeedge.caruncle)
            corner=lid_points[upper[-1]];lateral=lid_points[upper[0]]-corner;lateral/=np.linalg.norm(lateral)
            up=np.array([0.,1.,0.]);up-=lateral*np.dot(up,lateral);up/=np.linalg.norm(up);fwd=np.cross(lateral,up)
            if fwd[2]<0:fwd=-fwd
            rings,segs=(32,64) if layered else (10,24)
            a_=np.linspace(0,np.pi,rings+1)[1:-1];f_=np.arange(segs)*(2*np.pi/segs)
            aa,ff=np.meshgrid(a_,f_,indexing='ij')
            unit=np.concatenate([[[0,0,1]],np.stack([np.sin(aa)*np.cos(ff),np.sin(aa)*np.sin(ff),np.cos(aa)],-1).reshape(-1,3),[[0,0,-1]]])
            radii=np.array([.0011,.0006,.00045])*float(eye_mo.get('peri_caruncle_scale',1.55))
            centre=corner+lateral*(.0013+float(eye_mo.get('peri_caruncle_lateral',0.)))-up*.00015-fwd*(.0012-float(eye_mo.get('peri_caruncle_forward',0.)))   # recessed: only its crest shows in the corner
            axes = np.stack([lateral, up, fwd])
            corner_binding = None
            if layered:
                landmarks = [upper[-1], lower[-2], upper[-2]]
                scale = np.clip(np.linalg.norm(lid_points[upper[0]]-corner)/.03, .85, 1.15)
                verts, corner_binding = corner_fold(unit, radii*scale*[1.14, 1.14, 1.], centre+.00035*fwd,
                                                    axes, skin_ids[lid_ids[landmarks]], lid_weights[landmarks], full)
            else:
                verts = centre+(unit*radii)@axes
            tri=[]
            for j in range(segs):
                n_=(j+1)%segs;tri.append((0,1+n_,1+j))
                for i in range(rings-2):
                    v0,w0=1+i*segs+j,1+i*segs+n_;tri.extend([(v0,w0,v0+segs),(w0,w0+segs,v0+segs)])
                v0,w0=1+(rings-2)*segs+j,1+(rings-2)*segs+n_;tri.append((v0,w0,len(unit)-1))
            tri=np.asarray(tri)
            if layered and np.linalg.det(axes) > 0:
                tri = tri[:, ::-1]
            part(side+'_caruncle',verts,tri,np.zeros((len(tri),3,2)),'caruncle',surface=corner_binding)
        p=lid_points[upper]
        for i in range(len(p)-1):
            for t in np.linspace(0,1,5,endpoint=False):
                root=p[i]*(1-t)+p[i+1]*t
                direction=np.array([np.sign(root[0])*.1,.4,1]);direction/=np.linalg.norm(direction)
                length=rng.uniform(.002,.004)
                lash_paths.append(root+np.linspace(0,1,5)[:,None]*length*direction)
                ids=np.concatenate((skin_ids[lid_ids[upper[i]]],skin_ids[lid_ids[upper[i+1]]]))
                weights=np.concatenate((lid_weights[upper[i]]*(1-t),lid_weights[upper[i+1]]*t))
                lash_ids.append(np.tile(ids,(5,1)));lash_weights.append(np.tile(weights,(5,1)))
    if lash_paths:
        v,t,binding=bound_tubes(lash_paths,lash_ids,lash_weights,full,.000025)
        part('eyelashes',v,t,np.zeros((len(t),3,2)),'lash',surface=binding)
    arrays['hair_curves']=np.asarray(hair_paths,np.float32).reshape(-1,8,3)
    arrays['hair_root_ids']=np.asarray(hair_roots,np.int32)
    arrays['hair_root_triangle_ids']=np.asarray(hair_triangles,np.int32).reshape(-1,3)
    arrays['hair_root_weights']=np.asarray(hair_weights,np.float32).reshape(-1,3)
    arrays['rest_joints']=joints
    for name,path in curves.items():arrays[name]=path.astype(np.float32)
    # Per-vertex shading attributes for the quality mouth materials (authored priors, not measurements):
    # enamel_tip = normalised crown height toward the incisal edge per connected tooth; tongue_axis = tip(0)..root(1).
    for name in [p['name'] for p in parts if p['material']=='teeth']:
        arrays[name+'_enamel_tip']=enamel_tip(arrays[name+'_positions'],arrays[name+'_triangles'],upper=name.startswith('upper'))
    for name in [p['name'] for p in parts if p['material']=='tongue']:
        v=arrays[name+'_positions'];z=v[:,2];arrays[name+'_tongue_axis']=((z.max()-z)/max(float(np.ptp(z)),1e-6)).astype(np.float32)
    from .profile_assets import skin_profile_weights
    excluded=model.group('ears')|model.group('upper_lip')|model.group('lower_lip')
    arrays['skin_profile_weight']=skin_profile_weights(arrays,excluded)
    np.savez_compressed(out/'scene_assets.npz',**arrays)
    detail=build(candidate,out,preset=detail_preset)
    if (candidate/'periocular_height.npy').is_file():
        import shutil
        shutil.copyfile(candidate/'periocular_height.npy',out/'periocular_height.npy')
    (out/'eye_params.json').write_text(json.dumps(eye_params,indent=1))
    if appearance and appearance.get('layered'):
        from ..eye2.portrait import stage as stage_eye
        for side in ('left', 'right'):
            stage_eye(out, side, eye_personalization['white_colour']['linear'], eyes.parent.parent/'scene')
    scene=dict(schema='vhuman.offline_scene.v1',candidate=str(candidate.resolve()),parts=parts,runtime_parts=runtime_parts,
        camera=camera.as_dict(),source_size=[w,h],curves=list(curves),accessories=accessory_records,
        hair=dict(enabled=include_hair,strands=len(hair_paths),lashes=len(lash_paths),short_hair=short_hair,color_linear=hair_color.tolist(),source_color_linear=source_hair_color.tolist(),color_gain_prior=.25 if short_hair else 1.,
            crown_gap_completion_prior=short_hair,crown_cutoff_y_m=crown_cutoff,crown_feather_width_m=.004,source_mask_sigma_px=1.,
            undercoat='opaque shader on native skin; no overlapping scalp meshes',root_attachment='source-camera visible triangle barycentrics',
            source='visible parsing + front-facing scalp attachment; short undercoat, density, strand shape and depth inferred'),
        optical_eyes=dict(source='analytic GNM-profile shell, iris annulus and recessed pupil cavity',
            runtime='welded runtime shell (analytic mesh material), coarse iris and pupil, head-bound occlusion cap',
            runtime_reports=runtime_eye_reports,eye_params='eye_params.json',
            fitting=ocular_reports,eye_socket_shift_m=eye_socket_shift,head_fit_source=str(fit_path.resolve()),head_fit_sha256=sha256(fit_path),
            personalization=None if eye_personalization is None else dict(source=str(eyes.resolve()),status=eye_personalization.get('status'),
                **(dict(appearance_v2=appearance) if appearance else {}),
                plate=eye_personalization.get('plate'),plate_sha256=sha256(eyes/eye_personalization['plate']) if eye_personalization.get('plate') else None,
                sclera=eye_personalization.get('sclera'),overrides=eye_personalization.get('eye_param_overrides')),
            pupil_ratio=params_module.pupil_ratio(eye_params),pupil_status=pupil_status,
            ior=eye_params['optics']['ior_cornea'] if 'ior_cornea' in eye_params['optics'] else 1.376),
        detail=detail,material=manifest['material'])
    (out/'scene.json').write_text(json.dumps(scene,indent=2))
    return scene
