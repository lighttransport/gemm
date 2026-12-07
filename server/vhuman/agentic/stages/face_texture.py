"""Stage 2: face texture compositing in GNM UV, gradient-free and closed-form.

All operators work on atlas texels with a 3D k-nearest-neighbour graph (points on the head surface). Texels that are
neighbours in 3D but sit on different UV islands are therefore linked, so island cuts are treated like any other
edge (no separate cross-cut pairing needed).

1. view_labels:   MRF view selection (data = facing/visibility weight, Potts smoothness), solved by ICM
                  from the max-weight labelling (mvs-texturing style, no autodiff).
2. level_seams:   global seam leveling: a smooth per-texel log-colour offset so that colours agree across label
                  boundaries (sparse linear least squares).
3. poisson:       screened Poisson: keep target gradients (photo gradients where the photo is, generated elsewhere),
                  colour pulled strongly to generated values and weakly to photo values, free low frequency in a
                  boundary band. 'byte_exact' restores the photo texels afterwards (old invariant, for A/B).
4. seam_energy:   Lab dE across 3D-adjacent texel pairs that cross a source boundary (label change or photo edge).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from ...reconstruction.view_acceptance import srgb_to_lab
from ...reconstruction.reference import linear_to_srgb


def knn_graph(points, k=6, radius=None):
    """Undirected edge list (i<j) of the k nearest neighbours; radius caps edge length (default 3x median)."""
    d, j = cKDTree(points).query(points, k=k + 1)
    d, j = d[:, 1:], j[:, 1:]
    r = radius or 3 * np.median(d[:, 0])
    i = np.repeat(np.arange(len(points)), k)
    j, d = j.ravel(), d.ravel()
    keep = d < r
    e = np.sort(np.stack([i[keep], j[keep]], 1), 1)
    return np.unique(e, axis=0)


def view_labels(colors, weights, edges, *, smooth=0.5, iters=8, min_weight=.01):
    """MRF labels [N] in {-1 (unseen), 0..V-1}. Cost: (1 - w/wmax) + smooth * Potts * (1 + colour jump)."""
    V, N = weights.shape
    seen = weights.max(0) > min_weight
    data = 1 - weights / np.maximum(weights.max(0, keepdims=True), 1e-9)
    data[weights <= min_weight] = np.inf
    lab = np.where(seen, weights.argmax(0), -1)
    nb = [[] for _ in range(N)]
    for a, b in edges:
        nb[a].append(b)
        nb[b].append(a)
    nb_idx = np.zeros(N + 1, int)
    nb_idx[1:] = np.cumsum([len(x) for x in nb])
    flat = np.fromiter((x for row in nb for x in row), int, nb_idx[-1])
    for _ in range(iters):
        changed = 0
        cost = data.T.copy()                                   # [N,V]
        # Potts term: for each label, number of neighbours with a different label, weighted by colour jump.
        src = np.repeat(np.arange(N), np.diff(nb_idx))
        nl = lab[flat]
        ok = nl >= 0
        for v in range(V):
            jump = np.abs(colors[v, src] - colors[np.maximum(nl, 0), flat]).mean(1)
            pen = np.where(ok & (nl != v), 1 + 4 * jump, 0)
            cost[:, v] += smooth * np.bincount(src, pen, minlength=N)
        new = np.where(seen, cost.argmin(1), -1)
        changed = int((new != lab).sum())
        lab = new
        if changed == 0:
            break
    return lab


def gather(colors, labels):
    out = np.zeros((colors.shape[1], 3))
    m = labels >= 0
    out[m] = colors[labels[m], np.nonzero(m)[0]]
    return out


def level_seams(colors, labels, edges, *, smooth=1.0, ridge=1e-3):
    """Per-texel additive log-colour offsets g (smooth inside each label) so that across label boundaries
    log c_i + g_i ~= log c_j + g_j. Returns leveled colours [N,3] (linear) and offsets."""
    N = len(labels)
    logc = np.log(np.maximum(gather(colors, labels), 1e-4))
    m = (labels[edges[:, 0]] >= 0) & (labels[edges[:, 1]] >= 0)
    e = edges[m]
    cross = labels[e[:, 0]] != labels[e[:, 1]]
    ec, es = e[cross], e[~cross]
    if not len(ec):
        return gather(colors, labels), np.zeros((N, 3))
    rows = lambda E, w: sp.csr_matrix((np.r_[np.full(len(E), w), np.full(len(E), -w)],
                                       (np.r_[np.arange(len(E)), np.arange(len(E))], np.r_[E[:, 0], E[:, 1]])),
                                      shape=(len(E), N))
    A = sp.vstack([rows(ec, 1.0), rows(es, np.sqrt(smooth)), sp.eye(N) * np.sqrt(ridge)]).tocsr()
    g = np.zeros((N, 3))
    for c in range(3):
        rhs = np.r_[-(logc[ec[:, 0], c] - logc[ec[:, 1], c]), np.zeros(len(es) + N)]
        g[:, c] = lsqr(A, rhs, atol=1e-10, btol=1e-10, iter_lim=3000)[0]
    g[labels < 0] = 0
    return np.exp(logc + g) * (labels >= 0)[:, None], g


def poisson(edges, target_grad, values, value_weight, *, edge_weight=None):
    """Screened Poisson on the texel graph: min sum_e w_e((x_i-x_j)-t_e)^2 + sum_i a_i (x_i - v_i)^2.
    target_grad [E,3] per-edge target differences; values [N,3], value_weight [N] the screening term."""
    N = len(values)
    w = np.ones(len(edges)) if edge_weight is None else edge_weight
    sw = np.sqrt(w)
    ar = np.arange(len(edges))
    D = sp.csr_matrix((np.r_[sw, -sw], (np.r_[ar, ar], np.r_[edges[:, 0], edges[:, 1]])), shape=(len(edges), N))
    A = sp.vstack([D, sp.diags(np.sqrt(value_weight))]).tocsr()
    out = np.zeros((N, 3))
    for c in range(3):
        rhs = np.r_[sw * target_grad[:, c], np.sqrt(value_weight) * values[:, c]]
        x0 = values[:, c]
        out[:, c] = x0 + lsqr(A, rhs - A @ x0, atol=1e-9, btol=1e-9, iter_lim=4000)[0]
    return out


def composite(photo, photo_mask, generated, gen_support, points, edges, *, band_mm=12., photo_band_mm=3.,
              photo_colour=.3, gen_colour=1., byte_exact=False, max_correction=.06):
    """Gradient-domain photo protection. photo/generated [N,3] linear; photo_mask bool [N]; gen_support [N] 0..1.
    Edge targets: photo differences where both ends are photo texels, generated differences elsewhere (including
    edges that cross the photo boundary, so the level jump between sources is not reproduced). Screening: photo
    texels moderately (photo_colour), generated texels by support (gen_colour); generated texels within band_mm of
    the photo and photo texels within photo_band_mm of generated ones are nearly free, so the low frequency there
    absorbs the level difference, mostly on the generated side.
    Returns colour [N,3], the per-texel correction relative to the photo (0 off-photo), and the band mask."""
    src = np.where(photo_mask[:, None], photo, generated)
    both_photo = photo_mask[edges[:, 0]] & photo_mask[edges[:, 1]]
    t = np.where(both_photo[:, None], photo[edges[:, 0]] - photo[edges[:, 1]],
                 generated[edges[:, 0]] - generated[edges[:, 1]])
    band = np.zeros(len(points), bool)
    if photo_mask.any() and (~photo_mask).any():
        # Mostly generated-side: the generated colour bends to meet the photo; the photo side moves only within
        # photo_band_mm (bounded by max_correction).
        near_gen = np.isfinite(cKDTree(points[~photo_mask]).query(points, distance_upper_bound=photo_band_mm * 1e-3)[0])
        near_photo = np.isfinite(cKDTree(points[photo_mask]).query(points, distance_upper_bound=band_mm * 1e-3)[0])
        band = (photo_mask & near_gen) | (~photo_mask & near_photo)
    a = np.where(photo_mask, photo_colour, gen_colour * np.clip(gen_support, 0, 1))
    a = np.maximum(np.where(band, 1e-4, a), 1e-6)
    out = np.clip(poisson(edges, t, src, a), 0, 1)
    # Bounded: photo texels move at most max_correction (linear RGB) per channel.
    # Outside the photo-side band (photo_band_mm) the clamp holds; inside it the photo edge (often background /
    # hair bleed) is free to meet the generated side, and the caller logs that maximum separately.
    clamp = photo_mask & ~band
    out[clamp] = photo[clamp] + np.clip(out[clamp] - photo[clamp], -max_correction, max_correction)
    if byte_exact:
        out[photo_mask] = photo[photo_mask]
    corr = np.abs(out - photo).max(1) * photo_mask
    return out, corr, band


def seam_energy(colour, edges, boundary_edges):
    """Mean and p95 Lab dE between 3D-adjacent texels across source boundaries."""
    if not boundary_edges.any():
        return {'mean': 0.0, 'p95': 0.0, 'n': 0}
    lab = srgb_to_lab(np.clip(linear_to_srgb(np.clip(colour, 0, 1)) * 255, 0, 255))
    e = edges[boundary_edges]
    d = np.linalg.norm(lab[e[:, 0]] - lab[e[:, 1]], axis=1)
    return {'mean': float(d.mean()), 'p95': float(np.percentile(d, 95)), 'n': int(len(d))}
