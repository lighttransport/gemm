"""Skin chart, atlas interpolation and surface-detail invariants."""
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from PIL import Image
import numpy as np

from .head import skin


class SkinTests(unittest.TestCase):
    def test_portrait_brows_follow_roll_and_relative_exposure(self):
        from .eye import optics
        root = Path(__file__).resolve().parents[2] / "tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / 'portrait.png'
            yy, xx = np.mgrid[:256, :256]
            for angle in (0., .35):
                rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                     [np.sin(angle), np.cos(angle)]])
                xy = (np.stack([xx, yy], -1)-[128, 120]) @ rotation / 80
                x, y = xy[..., 0], xy[..., 1]
                brow = (np.abs(np.abs(x)-.5) < .22) & (np.abs(y+.31) < .055)
                for exposure in (.25, 1.):
                    linear = np.full((256, 256, 3), [.32, .17, .10]) * exposure
                    linear[brow] *= .10
                    Image.fromarray(np.round(optics.linear_to_srgb(linear)*255).astype('u1')).save(path)
                    centers = np.array([[-40, 0], [40, 0]]) @ rotation.T + [128, 120]
                    eyes = [SimpleNamespace(cx=a, cy=b) for a, b in centers]
                    mask = skin.portrait_brow_exclusion(path, eyes)
                    probes = np.array([[-.5, -.31], [.5, -.31], [-.5, -.1], [0, -.65], [.6, .5]])
                    values = skin.sample_portrait_mask(mask, probes*80 @ rotation.T + [128, 120])
                    self.assertTrue((values[:2] > .95).all(), values)
                    self.assertTrue((values[2:] < .001).all(), values)
                    self.assertEqual(skin.sample_portrait_mask(mask, [[-1, 20]])[0], 0)
            Image.new('RGB', (256, 256), (100, 65, 40)).save(path)
            self.assertLess(skin.portrait_brow_exclusion(path, eyes).max(), 1e-10)

    def test_validation(self):
        p = skin.validate({"regions": {"cheeks": {"redness": .3}}, "freckles": {"density": .2}})
        self.assertEqual(p["regions"]["cheeks"]["redness"], .3)
        self.assertEqual(p["regions"]["nose"]["redness"], 0.)
        for params in ({"tone_u": float("nan")}, {"roughness": -1}, {"seed": 1.2},
                       {"delight_strength": 1.1}, {"delight_strength": True},
                       {"freckles": {"bad": 1}}, {"regions": {"bad": {}}}, {"enabled": 1}):
            with self.assertRaises(ValueError):
                skin.validate(params)

    def test_tone_chart(self):
        self.assertTrue((skin.tone_color(.5, 0) > skin.tone_color(.5, 1)).all())
        self.assertGreater(skin.tone_color(1, .5)[0], skin.tone_color(0, .5)[0])
        self.assertLess(skin.tone_color(1, .5)[2], skin.tone_color(0, .5)[2])

    def test_atlas_barycentrics(self):
        uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        tri = np.array([[0, 1, 2], [1, 3, 2]])
        covered = np.zeros((16, 32), bool)
        for y, x, ids, weights in skin.atlas_samples(uv, tri, covered.shape):
            interp = (uv[ids] * weights[..., None]).sum(1)
            np.testing.assert_allclose(interp, np.stack([(x + .5) / 32, (y + .5) / 16], 1), atol=1e-12)
            covered[y, x] = True
        self.assertTrue(covered.all())
        self.assertEqual(sum(len(y) for y, *_ in skin.atlas_samples(uv, np.array([[0, 0, 0]]), (16, 32))), 0)

    def test_detail_gradient_and_seams(self):
        rng = np.random.default_rng(21)
        xyz = rng.uniform(-.02, .02, (200, 3))
        value, gradient = skin.cellular(xyz, .003, 11)
        self.assertGreater(value.max(), .1)
        self.assertTrue((value >= 0).all())
        eps = 1e-8
        for axis in range(3):
            d = np.eye(3)[axis] * eps
            numerical = (skin.cellular(xyz + d, .003, 11)[0] - skin.cellular(xyz - d, .003, 11)[0]) / (2 * eps)
            np.testing.assert_allclose(gradient[:, axis], numerical, atol=1e-4)
        # Geometrically coincident points on independent UV charts agree.
        np.testing.assert_array_equal(value, skin.cellular(xyz.copy(), .003, 11)[0])
        self.assertTrue((skin.cellular(xyz, .003, 11, 0)[0] == 0).all())

    def test_bake_preserves_color_and_mirrored_normals(self):
        root = Path(__file__).resolve().parents[2] / "tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            out = Path(temp)
            image = Image.new("RGB", (64, 64), (180, 125, 100))
            image.save(out / "portrait.png")
            buf = io.BytesIO(); image.save(buf, format="PNG")
            # Same plane in two independent charts, second chart mirrored.
            pos = np.array([[0., 0., 0.], [.02, 0., 0.], [0., .02, 0.]])
            uv = np.array([[0., 0.], [.5, 0.], [0., 1.], [1., 0.], [.5, 0.], [1., 1.]])
            mesh = {"positions": np.tile(pos, (2, 1)), "normals": np.tile([0., 0., 1.], (6, 1)), "uvs": uv}
            tri = np.array([[0, 1, 2], [3, 4, 5]])
            cam = SimpleNamespace(origin=np.array([.01, .01, 1.]), project=lambda p: p[:, :2] * 1600 + 16)
            eyes = [SimpleNamespace(cx=20., cy=20.), SimpleNamespace(cx=44., cy=20.)]
            poses = [SimpleNamespace(units_per_m=1.)] * 2
            info, tangents = skin.bake(mesh, tri, buf.getvalue(), None, out / "portrait.png", eyes, poses, cam, {}, out)
            color = np.asarray(Image.open(out / "skin_basecolor.png"))
            mask = np.asarray(Image.open(out / "skin_mask.png")) > 127
            np.testing.assert_array_equal(color[mask], np.tile([180, 125, 100], (mask.sum(), 1)))
            normal = np.asarray(Image.open(out / "skin_normal.png"), float) / 255 * 2 - 1
            # Mirror charts carry opposite tangent handedness and X slopes.
            self.assertNotEqual(tangents[0, 3], tangents[3, 3])
            left, right = normal[:, :32], normal[:, 32:][:, ::-1]
            valid = mask[:, :32] & mask[:, 32:][:, ::-1]
            np.testing.assert_allclose(left[valid, 0], -right[valid, 0], atol=2/255 + 1e-6)
            np.testing.assert_allclose(left[valid, 1:], right[valid, 1:], atol=2/255 + 1e-6)
            self.assertGreater(np.std(normal[..., 0][mask]), .005)
            before = color.copy()
            unsupported, _ = skin.bake(mesh, tri, buf.getvalue(), None, out / "portrait.png", eyes, poses, cam,
                                       {"delight_strength": 1.}, out)
            self.assertNotEqual(unsupported["illumination"]["status"], "estimated")
            np.testing.assert_array_equal(np.asarray(Image.open(out / "skin_basecolor.png"))[mask], before[mask])
            # Project this same surface onto the mouth: pores and freckles
            # are suppressed even though its colour is confidently skin.
            mouth_cam = SimpleNamespace(origin=cam.origin,
                project=lambda p: np.tile([32., 45.2], (len(p), 1)))
            skin.bake(mesh, tri, buf.getvalue(), None, out / "portrait.png", eyes, poses, mouth_cam,
                      {"freckles": {"density": 1., "strength": 1., "mask": "full_face"}}, out)
            mouth_normal = np.asarray(Image.open(out / "skin_normal.png"), float)
            self.assertTrue((np.abs(mouth_normal[mask, :2] - 127.5) <= .5).all())
            np.testing.assert_array_equal(np.asarray(Image.open(out / "skin_basecolor.png"))[mask], before[mask])
            skin.bake(mesh, tri, buf.getvalue(), None, out / "portrait.png", eyes, poses, cam,
                      {"tone_strength": .7, "tone_v": .9, "roughness": 1.5}, out)
            after = np.asarray(Image.open(out / "skin_basecolor.png"))
            self.assertLess(after[mask].mean(), before[mask].mean())
            self.assertGreater(info["covered_texels"], 1000)
            # Non-skin pixels retain source PBR factors when scalar factors
            # are folded into the new material's maps.
            blue = Image.new("RGB", (64, 64), (20, 60, 200))
            buf2 = io.BytesIO(); blue.save(buf2, format="PNG")
            skin.bake(mesh, tri, buf2.getvalue(), None, out / "portrait.png", eyes, poses, cam, {}, out,
                      roughness_factor=.5, metallic_factor=.2)
            orm = np.asarray(Image.open(out / "skin_orm.png"))
            np.testing.assert_array_equal(orm[mask], np.tile([255, 128, 51], (mask.sum(), 1)))

    def test_regions_and_detail_follow_portrait_roll(self):
        eyes = [SimpleNamespace(cx=-50., cy=0., r=10.), SimpleNamespace(cx=50., cy=0., r=10.)]
        pix = np.array([[0., 105.], [-50., 0.], [50., 0.], [-65., 55.], [65., 55.], [0., -65.]])
        regions = skin.region_masks(pix, eyes)
        detail = skin.detail_mask(pix, eyes, regions)
        np.testing.assert_array_equal(detail[:3], 0)
        self.assertTrue((detail[3:] > .99).all())
        angle = .3
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        offset = np.array([210., 350.])
        transformed = pix @ rotation.T + offset
        eye_pos = np.array([[e.cx, e.cy] for e in eyes]) @ rotation.T + offset
        tilted = [SimpleNamespace(cx=x, cy=y, r=10.) for x, y in eye_pos]
        after = skin.region_masks(transformed, tilted)
        for key in regions:
            np.testing.assert_allclose(regions[key], after[key], atol=1e-14)
        np.testing.assert_allclose(detail, skin.detail_mask(transformed, tilted, after), atol=1e-14)
        # Eye ordering is not an anatomical change.
        for key, values in skin.region_masks(transformed, tilted[::-1]).items():
            np.testing.assert_array_equal(values, after[key])

    def test_skin_gate(self):
        reference = np.array([.4, .23, .16])
        colors = np.array([reference, reference * .7, [.005, .004, .003], [.8, .8, .8], [.05, .1, .4]])
        m = skin.skin_mask(colors, reference)
        self.assertGreater(m[0], .99)
        self.assertGreater(m[1], .99)
        self.assertLess(m[2], .01)
        self.assertLess(m[3], .2)
        self.assertLess(m[4], .01)

    def test_measured_lips_follow_location_roll_and_exposure(self):
        root = Path(__file__).resolve().parents[2] / "tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / "portrait.png"
            yy, xx = np.mgrid[:384, :384]
            delta = np.stack([xx, yy], -1) - [192, 105]
            for angle, exposure in ((0., 1.), (.35, .65), (-.25, .85)):
                right = np.array([np.cos(angle), np.sin(angle)])
                down = np.array([-right[1], right[0]])
                x, y = delta @ right / 100, delta @ down / 100
                lip = ((x-.04)/.4)**2 + ((y-1.28)/.105)**2 < 1
                rgb = np.full((384, 384, 3), [190., 145., 115.])
                rgb[lip] = [170, 82, 96]
                # Dark beard-like distractor has no lip chroma support.
                rgb[(np.abs(x)<.45) & (y>1.42)] = [12, 10, 9]
                Image.fromarray(np.rint(rgb*exposure).astype('u1')).save(path)
                eye_pos = np.array([192,105]) + np.array([[-50],[50]])*right
                eyes = [SimpleNamespace(cx=a, cy=b, r=10.) for a,b in eye_pos]
                features = skin.portrait_regions(path, eyes)
                self.assertEqual(features['method'], 'portrait lip chroma')
                np.testing.assert_allclose(features['lips'][:2], [.04,1.28], atol=.025)
                point = np.array([[192,105]]) + (right*.04+down*1.28)*100
                regions = skin.region_masks(point, eyes, features)
                self.assertGreater(regions['lips'][0], .97)
                self.assertEqual(skin.detail_mask(point, eyes, regions)[0], 0.)
                envelope = np.array([[-.31,1.28],[.39,1.28],[.04,1.19],[.04,1.37]])
                samples = [192,105] + (envelope[:, :1]*right+envelope[:, 1:]*down)*100
                measured = skin.region_masks(samples, eyes, features)
                np.testing.assert_array_equal(skin.detail_mask(samples, eyes, measured), 0.)
            Image.new('RGB', (384,384), (190,145,115)).save(path)
            fallback = skin.portrait_regions(path, eyes)
            self.assertEqual(fallback['method'], 'anatomical fallback')
            self.assertEqual(fallback['lips'], [0.,1.05,.4,.16])


class LipGateTest(unittest.TestCase):
    """The colour gate drops hair and cloth remnants, not the lips (materials.gate_skin protect)."""
    def test_lips_keep_shine_and_lose_only_the_line_between_them(self):
        from .reconstruction.materials import gate_skin
        yy, xx = [a.ravel() for a in np.mgrid[0:80, 0:80]]
        p = np.stack([xx*.0005, yy*.0005, np.zeros(len(xx))], 1)
        skin = np.tile([.45, .28, .2], (len(p), 1))
        lips = (yy >= 30) & (yy < 50) & (xx >= 15) & (xx < 65)                  # 10 mm high
        skin[lips] = [.35, .14, .13]
        line = lips & (yy >= 39) & (yy < 41); skin[line] = [.03, .012, .012]   # the shadow between them
        shine = lips & (yy == 34) & (xx > 30) & (xx < 40); skin[shine] = [.6, .56, .55]
        cloth = (yy < 6) & (xx < 20); skin[cloth] = [.02, .02, .02]
        w = np.ones(len(p)); m = np.ones(len(p), bool)
        out, _ = gate_skin(skin, w, m, p, edge_m=0, protect=lips)
        self.assertFalse(out[line].any()); self.assertFalse(out[cloth].any())
        self.assertTrue(out[shine].all())
        self.assertGreater(out[lips].mean(), .85)
        self.assertFalse(out[(yy == 7) & (xx < 20)].any())                        # cloth still takes its rim with it
        old, _ = gate_skin(skin, w, m, p, edge_m=0)
        self.assertLess(old[lips].mean(), .5)


    def test_border_between_closed_lips_follows_the_dark_line(self):
        from .reconstruction.materials import LIP_LOWER, LIP_UPPER, other_lip
        from .reconstruction.pipeline import lip_mask
        rgb = np.full((120, 160, 3), 150, np.uint8); lab = np.ones((120, 160), int); sure = np.ones((120, 160))
        lab[40:60, 30:130] = 12; lab[60:82, 30:130] = 13                        # the parser's border: row 60
        line = 63+np.round(1.5*np.sin(np.arange(160)/20)).astype(int)            # the photo's: about row 63
        for x in range(30, 130):
            rgb[line[x]-1:line[x]+1, x] = 40
        old, new = lip_mask(lab, sure), lip_mask(lab, sure, rgb, 180.)
        self.assertEqual(set(np.unique(new)), {0, LIP_UPPER, LIP_LOWER})
        np.testing.assert_array_equal(old > 0, new > 0)                          # only the border between them moves
        found = np.array([np.flatnonzero(new[:, x] == LIP_LOWER).min() for x in range(35, 125)])
        self.assertLessEqual(np.abs(found-line[35:125]).max(), 1)
        lab[56:66, 30:130] = 11                                                  # open mouth: the parser's borders stay
        np.testing.assert_array_equal(lip_mask(lab, sure, rgb, 180.), lip_mask(lab, sure))
        upper, lower = np.array([1., 1., 0., 0., 0.]), np.array([0., 0., 1., 1., 0.])
        seen = np.array([LIP_UPPER, LIP_LOWER, LIP_UPPER, LIP_LOWER, LIP_LOWER])
        np.testing.assert_array_equal(other_lip(seen, upper, lower), [False, True, True, False, False])


class BorderFillTests(unittest.TestCase):
    """reconstruction.skin_prior border LF match + per-region detail (mh-texsource.md "Border detail")."""
    def setUp(self):
        g = np.arange(0, .06, .0004)
        x, y = np.meshgrid(g, g)
        self.p = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
        self.n = np.tile([0., 0., 1.], (len(self.p), 1))
        self.m = self.p[:, 0] < .03
        rng = np.random.default_rng(1)
        self.c = np.where(self.m[:, None], .30*np.exp(rng.normal(0, .05, (len(self.p), 1))), .45)*np.ones((1, 3))

    def test_lf_match_removes_step_and_keeps_observed(self):
        from .reconstruction.skin_prior import match_border_lf
        out, rep = match_border_lf(self.p, self.n, self.c, self.m, ~self.m)
        self.assertEqual(rep['status'], 'applied')
        np.testing.assert_array_equal(out[self.m], self.c[self.m])
        edge = ~self.m & (self.p[:, 0] < .0306)
        self.assertLess(abs(np.log(out[edge, 0]).mean() - np.log(.30)), .1)
        far = self.p[:, 0] > .04
        np.testing.assert_allclose(out[far], self.c[far])

    def test_detail_matches_observed_std(self):
        from .reconstruction.skin_prior import synthesize_detail
        out, rep = synthesize_detail(self.p, self.n, self.c, self.m, np.ones(len(self.p)), ~self.m)
        self.assertEqual(rep['status'], 'applied')
        np.testing.assert_array_equal(out[self.m], self.c[self.m])
        added = np.log(out[~self.m, 0]) - np.log(.45)
        self.assertGreater(added.std(), .2*rep['obs_hf_std'])
        self.assertLess(added.std(), 1.5*rep['obs_hf_std'])

    def test_detail_has_no_streaks_on_turned_surfaces(self):
        """Pores for the side of an ear or the neck come from skin that faces another way; they must not smear along the turn."""
        from scipy.ndimage import gaussian_filter
        from .reconstruction.skin_prior import synthesize_detail
        n = 100; u, v = [a.ravel()*.0005 for a in np.mgrid[0:n, 0:n]]
        pores = gaussian_filter(np.random.default_rng(3).normal(size=(n, n)), 1.).ravel(); pores *= .03/pores.std()
        skin = np.c_[u, v, 0*u]; wall = np.c_[0*u - .004, v, -u]
        points = np.r_[skin, wall]; normals = np.r_[np.tile([0., 0., 1.], (n*n, 1)), np.tile([-1., 0., 0.], (n*n, 1))]
        colors = np.r_[.3*np.exp(pores)[:, None]*np.ones((1, 3)), np.full((n*n, 3), .3)]
        seen = np.arange(2*n*n) < n*n
        out, _ = synthesize_detail(points, normals, colors, seen, np.ones(2*n*n), ~seen)
        fine = np.log(out[~seen, 0]).reshape(n, n)
        self.assertGreater(fine.std(), .01)
        ratio = np.diff(fine, axis=0).std()/np.diff(fine, axis=1).std()                                  # 1: round pores
        self.assertGreater(ratio, .8); self.assertLess(ratio, 1.25)

    def test_detail_from_a_narrow_strip_has_no_flat_facets_and_full_contrast(self):
        """Copies that reach past the photographed skin repeated its last texel as flat, sharp-edged patches."""
        from .reconstruction.skin_prior import synthesize_detail
        n = 110; u, v = [a.ravel()*.0005 for a in np.mgrid[0:n, 0:n]]; points = np.c_[u, v, 0*u]; seen = u < .009
        rng = np.random.default_rng(6)
        colors = .3*np.exp(np.where(seen, .04*rng.standard_t(4, n*n), 0))[:, None]*np.ones((1, 3))        # a few strong pores, like skin
        out, rep = synthesize_detail(points, np.tile([0., 0., 1.], (n*n, 1)), colors, seen, np.ones(n*n), ~seen)
        fine = np.log(out[:, 0]).reshape(n, n)[20:]
        robust = 1.4826*np.median(np.abs(fine - np.median(fine)))
        flat = (np.abs(np.diff(fine, axis=0))[:, :-1] < .1*robust) & (np.abs(np.diff(fine, axis=1))[:-1] < .1*robust)
        self.assertLess(flat.mean(), .01)                                                                   # was .020
        self.assertGreater(robust, .95*rep['obs_hf_std']); self.assertLess(robust, 1.05*rep['obs_hf_std'])

    def test_mask_clean_closes_holes_drops_islands_keeps_regions(self):
        from .reconstruction.skin_prior import clean_observed_mask
        m = self.m.copy()
        hole = (np.abs(self.p[:, 0] - .015) < .0006) & (np.abs(self.p[:, 1] - .03) < .0006)   # ~1.4 mm^2 hole
        island = (np.abs(self.p[:, 0] - .045) < .0005) & (np.abs(self.p[:, 1] - .03) < .0005)  # ~1 mm^2 island
        m[hole] = False; m[island] = True
        out, closed, rep = clean_observed_mask(self.p, m, normals=self.n)
        self.assertTrue(closed[hole].all())
        self.assertFalse(out[island].any())
        self.assertFalse((closed & out).any())
        np.testing.assert_array_equal(out[self.p[:, 0] < .028], m[self.p[:, 0] < .028])            # large regions kept
        self.assertFalse(out[self.p[:, 0] > .032].any() or closed[self.p[:, 0] > .032].any())

    def test_mask_clean_keeps_stretched_skin(self):
        """The atlas is stretched on the lips and the nose: texels .9 mm apart instead of .5 are still one piece of skin."""
        from .reconstruction.skin_prior import clean_observed_mask
        res = 120
        yy, xx = [a.ravel() for a in np.mgrid[0:res, 0:res]]
        along = np.cumsum(np.where((np.arange(res) > 70) & (np.arange(res) < 95), .0009, .0005))
        p = np.stack([along[xx], along[yy], np.zeros(len(xx))], 1); n = np.tile([0., 0., 1.], (len(p), 1))
        lips = (yy > 72) & (yy < 93) & (xx > 72) & (xx < 93)
        m = np.ones(len(p), bool)
        spot = (abs(yy-83) < 2) & (abs(xx-83) < 2); m[spot] = False                          # a 3 x 3 hole, 7 mm^2 here
        speck = (yy//2 == 10) & (xx//2 == 10)                                                 # 1 mm^2 of cheek
        m[(abs(yy-20) < 9) & (abs(xx-20) < 9) & ~speck] = False
        out, closed, _ = clean_observed_mask(p, m, normals=n, uv=(yy, xx, res), majority_sigma=0)
        np.testing.assert_array_equal(out[lips], m[lips])
        self.assertFalse(closed[spot].any())                                                  # too big for a pinhole
        self.assertFalse(out[speck].any())
        old, _, _ = clean_observed_mask(p, m, normals=n, majority_sigma=0)
        self.assertLess(old[lips].mean(), .1)                                                 # what the plain radius did

    def test_prior_follows_the_skin_tone_beside_cells_without_data(self):
        from server.vhuman.reconstruction.skin_prior import SkinPrior
        res, lf = 64, 16; mask = np.ones((res, res), bool); mask[24:40, 24:40] = False; mask[30, 30] = True   # a hole with one texel of data in it
        cell = mask.reshape(lf, 4, lf, 4).any((1, 3)); mean = np.where(cell[..., None], -1.5, 0).repeat(3, -1).astype(np.float32)
        level = np.full((res, res, 3), -1.5, np.float32)                # every training head has this tone + c: the fit stores data - upsample(LF)
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(tmp+'/p.npz', res=res, lf_res=lf, mask=mask, lf_mean=mean, lf_basis=np.where(cell[..., None], 1, 0).repeat(3, -1).reshape(1, -1).astype(np.float32),
                     lf_sigma=np.ones(1, np.float32), hf_mean=np.where(mask[..., None], level - SkinPrior.upsample(mean, res), 0).astype(np.float32),
                     hf_basis=np.zeros((0, res*res*3), np.float16), hf_sigma=np.zeros(0, np.float32), cavity_mean=np.where(mask, .5, 1).astype(np.float32))
            prior = SkinPrior(tmp+'/p.npz')
            out = prior.reconstruct(dict(lf=np.array([-1.], np.float32), hf=None, res=res))
        self.assertTrue(prior.mask[:2].all())                           # the atlas edge is not a hole
        inner = np.s_[4:-4, 4:-4]
        np.testing.assert_allclose(out[inner], -2.5, atol=1e-3)         # one e-fold darker everywhere, also around and in the hole
        np.testing.assert_allclose(prior.cavity_mean, .5, atol=1e-3)

    def test_prior_has_no_white_gaps(self):
        """Texels the prior has no data for take the colour next to them, not log value 0 = white."""
        import tempfile
        from .reconstruction.skin_prior import SkinPrior
        res, lf = 64, 16
        mask = np.ones((res, res), bool); mask[30:33, 10:50] = False
        level = np.full((lf, lf, 3), np.log(.1), np.float32); level[7:9, 2:13] = np.log(.3)    # a coarse cell half without data
        hf = (np.log(.1)-SkinPrior.upsample(level, res))*mask[..., None]
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(tmp+'/p.npz', res=res, lf_res=lf, mask=mask, lf_mean=level, lf_basis=np.zeros((1, lf*lf*3), np.float32),
                     lf_sigma=np.ones(1, np.float32), hf_mean=hf, cavity_mean=.2*mask)
            prior = SkinPrior(tmp+'/p.npz')
        np.testing.assert_allclose(prior.cavity_mean, .2)
        for _ in range(2):
            image = np.exp(prior.reconstruct(dict(lf=np.zeros(1, np.float32), hf=None, res=res)))
            np.testing.assert_allclose(image, .1, rtol=1e-4)

    def test_rim_lift_removes_border_darkening_and_keeps_interior(self):
        from .reconstruction.materials import lift_rim

        class FlatPrior:                                        # constant prior LF: reference = observed interior
            lf_res = 16
            lf_mean = np.zeros(16*16*3, np.float32); lf_basis = np.zeros((1, 16*16*3), np.float32)
            def fit_coefficients(self, *a, **k): return dict(lf=np.zeros(1, np.float32))
            def upsample(self, lf, res): return np.repeat(np.repeat(lf, res//16, 0), res//16, 1)
        res = 64
        yy, xx = [a.ravel() for a in np.mgrid[0:res, 0:res]]
        p = np.stack([xx*.001, yy*.001, np.zeros(len(xx))], 1)
        m = xx < 40
        rim = np.clip((xx - 25)/15, 0, 1)                       # 0 inside, 1 at the border (x = 39 mm)
        rgb = np.array([.5, .35, .3])*np.exp(-.25*rim)[:, None]
        out, rep = lift_rim(rgb, np.ones(len(xx)), m, FlatPrior(), yy, xx, res, p, band=.015, threshold=.0, chroma=0.)
        L = lambda a: np.log(a).mean(1)
        inner = m & (xx < 20)
        np.testing.assert_array_equal(out[inner], rgb[inner])
        border = m & (xx >= 36)
        self.assertLess(abs(np.median(L(out[border])) - np.median(L(rgb[inner]))), .08)
        self.assertGreater(np.median(L(rgb[inner])) - np.median(L(rgb[border])), .2)
        np.testing.assert_allclose(np.log(out[m]/out[m][:, [1]]), np.log(rgb[m]/rgb[m][:, [1]]), atol=1e-6)   # chroma kept
        np.testing.assert_array_equal(out[~m], rgb[~m])

    def test_shade_chroma_neutralises_warm_shade_and_keeps_lit_skin(self):
        from .reconstruction.materials import shade_chroma

        class FlatPrior:
            lf_res = 16
            lf_mean = np.zeros(16*16*3, np.float32); lf_basis = np.zeros((1, 16*16*3), np.float32)
            def fit_coefficients(self, *a, **k): return dict(lf=np.zeros(1, np.float32))
            def upsample(self, lf, res): return np.repeat(np.repeat(lf, res//16, 0), res//16, 1)
        res = 64
        yy, xx = [a.ravel() for a in np.mgrid[0:res, 0:res]]
        p = np.stack([xx*.001, yy*.001, np.zeros(len(xx))], 1)
        m = np.ones(len(xx), bool)
        shade = (xx >= 40).astype(float)                         # photographed shade: 2x darker, R/G +.2
        skin = np.array([.5, .35, .3])
        rgb = skin*np.exp(np.outer(shade, [.2, 0, -.05]))         # after the luminance lifts: same luminance, warm hue
        raw = np.log(rgb.mean(1)) - .7*shade
        out, rep = shade_chroma(rgb, np.ones(len(xx)), m, FlatPrior(), yy, xx, res, p, raw, sigma_m=.002, deadband=0.)
        rg = lambda a: np.log(a[:, 0]/a[:, 1])
        lit = xx < 30; deep = xx >= 48
        np.testing.assert_allclose(out[lit], rgb[lit], atol=1e-6)
        self.assertLess(abs(np.median(rg(out[deep])) - rg(skin[None])[0]), .03)
        self.assertGreater(np.median(rg(rgb[deep])) - rg(skin[None])[0], .15)
        np.testing.assert_allclose(np.log(out[deep]).mean(1), np.log(rgb[deep]).mean(1), atol=1e-6)   # luminance kept

    def test_shade_chroma_cool_side_is_opt_in(self):
        from .reconstruction.materials import shade_chroma

        class FlatPrior:
            lf_res = 16
            lf_mean = np.zeros(16*16*3, np.float32); lf_basis = np.zeros((1, 16*16*3), np.float32)
            def fit_coefficients(self, *a, **k): return dict(lf=np.zeros(1, np.float32))
            def upsample(self, lf, res): return np.repeat(np.repeat(lf, res//16, 0), res//16, 1)
        res = 64
        yy, xx = [a.ravel() for a in np.mgrid[0:res, 0:res]]
        p = np.stack([xx*.001, yy*.001, np.zeros(len(xx))], 1)
        m = np.ones(len(xx), bool)
        shade = (xx >= 40).astype(float)
        skin = np.array([.5, .35, .3])
        rgb = skin*np.exp(np.outer(shade, [-.1, 0, .2]))          # cool (sky-lit) shade: B/G +.2
        raw = np.log(rgb.mean(1)) - .7*shade
        bg = lambda a: np.log(a[:, 2]/a[:, 1])
        deep = xx >= 48
        off, rep = shade_chroma(rgb, np.ones(len(xx)), m, FlatPrior(), yy, xx, res, p, raw, deadband=0.)
        np.testing.assert_allclose(off, rgb, atol=1e-6)
        self.assertEqual(rep['_shade'].shape, (len(xx),))
        on, _ = shade_chroma(rgb, np.ones(len(xx)), m, FlatPrior(), yy, xx, res, p, raw, deadband=0., cool=True)
        self.assertLess(abs(np.median(bg(on[deep])) - bg(skin[None])[0]), .04)
        np.testing.assert_allclose(on[xx < 30], rgb[xx < 30], atol=1e-6)

    def test_mirror_shade_fix_uses_lit_side_and_keeps_symmetric_face(self):
        from .reconstruction.materials import mirror_shade_fix
        res = 64
        yy, xx = [a.ravel() for a in np.mgrid[0:res, 0:res]]
        p = np.stack([xx*.001, yy*.001, np.zeros(len(xx))], 1)
        m = np.ones(len(xx), bool); w = np.ones(len(xx))
        rng = np.random.default_rng(3)
        hf = np.exp(rng.normal(0, .04, (len(xx), 1)))
        clean = np.array([.5, .35, .3])*hf
        out, rep = mirror_shade_fix(clean, w, m, yy, xx, res, p, np.zeros(len(xx)))    # lit everywhere: untouched
        np.testing.assert_array_equal(out, clean)
        shade = np.where(xx >= 40, .5, 0.)                      # one half was lifted shade and stayed dark + orange
        bad = clean*np.exp(np.outer(shade > 0, [-.1, -.3, -.4]))
        prot = (yy < 8).astype(float)
        out, rep = mirror_shade_fix(bad, w, m, yy, xx, res, p, shade, protect=prot)
        self.assertEqual(rep['status'], 'applied')
        core = (xx >= 50) & (yy > 20) & (yy < 56)
        before = np.abs(np.log(bad[core]/clean[core])).mean(); after = np.abs(np.log(out[core]/clean[core])).mean()
        self.assertLess(after, .25*before)
        hp = lambda x: np.log(x[core, 1]) - np.log(x[core, 1]).mean()
        self.assertGreater(np.corrcoef(hp(out), hp(bad))[0, 1], .9)
        np.testing.assert_array_equal(out[xx < 20], bad[xx < 20])                       # lit side unchanged
        np.testing.assert_array_equal(out[prot > 0], bad[prot > 0])
        unseen = m & ~((xx < 24) & (yy > 30))                   # mirror of part of the shade is not photographed
        out2, _ = mirror_shade_fix(bad, w, unseen, yy, xx, res, p, shade)
        orphan = (xx >= 46) & (yy > 38)
        np.testing.assert_allclose(out2[orphan], bad[orphan], rtol=2e-2)

    def test_two_sided_blend_keeps_far_observed_and_meets_at_border(self):
        from .reconstruction.skin_prior import blend_observed_fill
        out, rep = blend_observed_fill(self.p, self.n, self.c, self.m, np.zeros(len(self.p), bool), ~self.m)
        self.assertEqual(rep['status'], 'applied')
        far = self.p[:, 0] < .023
        np.testing.assert_array_equal(out[far], self.c[far])
        lo = np.log(out[(self.p[:, 0] > .0292) & self.m, 0]).mean(); lf = np.log(out[(self.p[:, 0] < .0308) & ~self.m, 0]).mean()
        self.assertLess(abs(lo - lf), .25*abs(np.log(.45/.30)))
        np.testing.assert_allclose(out[self.p[:, 0] > .037], self.c[self.p[:, 0] > .037])

    def test_observed_lf_fix_removes_blotch_keeps_clean_and_protected(self):
        from .reconstruction.skin_prior import fix_observed_lf
        p, n = self.p, self.n
        m = np.ones(len(p), bool)
        rng = np.random.default_rng(2)
        hf = np.exp(rng.normal(0, .05, (len(p), 1)))
        ref = np.tile([.42, .30, .22], (len(p), 1))                       # shadow-free reference: other exposure / tint
        clean = np.clip(np.array([.5, .33, .25])*hf, 0, 1)
        out, rep = fix_observed_lf(p, n, clean, m, ref, m)                  # no defect: byte-identical
        np.testing.assert_array_equal(out, clean)
        r2 = ((p[:, :2] - [.02, .03])**2).sum(1)
        f = np.exp(-r2/(2*.008**2))[:, None]
        blotch = np.exp(.35*f)*np.array([[1.25, 1., .8]])**f
        bad = np.clip(clean*blotch, 0, 1)
        prot = (np.abs(p[:, 0] - .045) < .006).astype(float)               # a "lip" strip
        bad[prot > 0] *= 1.4
        out, rep = fix_observed_lf(p, n, bad, m, ref, m, protect=prot)
        self.assertEqual(rep['status'], 'applied')
        core = r2 < .003**2
        before = np.abs(np.log(bad[core]/clean[core])).mean(); after = np.abs(np.log(out[core]/clean[core])).mean()
        self.assertLess(after, .6*before)
        hp = lambda x: np.log(x[core, 1]) - np.log(x[core, 1]).mean()
        self.assertGreater(np.corrcoef(hp(out), hp(bad))[0, 1], .9)          # photographed detail kept
        far = (r2 > .03**2) & (prot == 0) & (np.abs(p[:, 0] - .045) > .02)
        np.testing.assert_array_equal(out[far], bad[far])
        np.testing.assert_array_equal(out[prot > 0], bad[prot > 0])         # protected features untouched

    def test_robust_rim_keeps_gated_hole_fill_off_a_tinted_fringe(self):
        from .reconstruction.skin_prior import robust_rim, match_border_lf, blend_observed_fill
        from .reconstruction.texture_completion import harmonic
        p, n = self.p, self.n
        r = np.linalg.norm(p[:, :2] - [.03, .03], axis=1)
        hole = r < .005; m = ~hole                                         # a gated 10 mm hole in photographed skin
        skin = np.array([.5, .33, .25])
        clean = np.clip(skin*np.exp(np.random.default_rng(3).normal(0, .02, (len(p), 3))), 0, 1)
        tinted = clean.copy(); fringe = m & (r < .0075)
        tinted[fringe] *= [.55, .6, .7]                                    # dark grey fringe left around the gate
        core = r < .003
        def fill(c, robust, protect=None):
            gain = None; src = c
            if robust:
                v, rep = robust_rim(p, np.log(c), m, hole, protect=protect)
                gain = np.exp(v - np.log(c)); src = c*gain
            out = harmonic(p, n, src, m)[0]; out[m] = c[m]
            ref = None if gain is None else out*gain
            out = match_border_lf(p, n, out, m, ~m, obs_ref=ref)[0]
            ref = None if gain is None else out*gain
            out = blend_observed_fill(p, n, out, m, np.zeros(len(p), bool), ~m, obs_ref=ref)[0]
            return out, (rep if robust else None)
        err = lambda out: np.abs(np.log(out[core]).mean(0) - np.log(skin)).max()
        base, _ = fill(tinted, False)
        self.assertGreater(err(base), .3)                                  # the fill inherits the fringe
        out, rep = fill(tinted, True)
        self.assertEqual(rep['status'], 'applied')
        self.assertGreater(rep['replaced_texels'], .8*fringe.sum())
        self.assertLess(err(out), .25*err(base))                           # ... and lands near the clean skin with the fix
        self.assertLess(err(out), .1)
        far = r > .0075 + .0065
        np.testing.assert_array_equal(out[far], tinted[far])               # photographed skin away from the border kept
        prot, _ = fill(tinted, True, protect=np.ones(len(p)))              # a hole inside a protected feature: no-op
        np.testing.assert_allclose(prot, base)
        base, _ = fill(clean, False); out, rep = fill(clean, True)          # clean rim: nothing to correct
        self.assertLess(rep['changed_fraction'], .08)
        self.assertEqual(rep['replaced_texels'], 0)
        np.testing.assert_allclose(out, base, rtol=5e-3)
        v, rep = robust_rim(p, np.log(clean), np.ones(len(p), bool), np.zeros(len(p), bool))
        self.assertEqual(rep['status'], 'skipped')
        np.testing.assert_array_equal(v, np.log(clean))


class FacialHairNeckGateTests(unittest.TestCase):
    """materials.gate_beard / gate_neck on a 96 mm flat sheet (1 mm texels): region = lower half (y >= 48)."""
    def setUp(self):
        res = self.res = 96
        self.yy, self.xx = [a.ravel() for a in np.mgrid[0:res, 0:res]]
        self.p = np.stack([self.xx*.001, self.yy*.001, np.zeros(res*res)], 1)
        rng = np.random.default_rng(3)
        self.pores = np.exp(.03*rng.standard_normal(res*res))             # the face's own HF level
        self.hair = np.exp(.25*rng.standard_normal(res*res))
        self.skin = np.array([.5, .35, .28])*self.pores[:, None]
        self.region = (self.yy >= 48).astype(float)
        self.m = np.ones(res*res, bool)
        self.kw = dict(hp_sigma_m=.001, win_m=.003, dilate_m=.001)

    def box(self, y0, y1, x0, x1):
        return (self.yy >= y0) & (self.yy < y1) & (self.xx >= x0) & (self.xx < x1)

    def test_beard_gate_drops_dark_hairy_patch_in_region_only(self):
        from .reconstruction.materials import gate_beard
        stubble, outside = self.box(60, 84, 20, 44), self.box(10, 34, 20, 44)      # same patch in and out of the region
        shade, lips = self.box(60, 84, 56, 80), self.box(64, 72, 26, 38)           # smooth dark shade; protected lips
        rgb = self.skin.copy()
        for patch in (stubble, outside):
            rgb[patch] = np.array([.5, .35, .28])*.6*self.hair[patch, None]
        rgb[shade] *= .6
        out, rep = gate_beard(rgb, np.ones(len(rgb)), self.m, self.region, self.yy, self.xx, self.res, self.p,
                              protect=lips.astype(float), **self.kw)
        core = self.box(64, 80, 24, 40) & ~lips
        self.assertGreater((~out[core]).mean(), .95)                              # dark + hairy in region: dropped
        self.assertTrue(out[self.region < .5].all())                              # out-of-region texels untouched
        self.assertTrue(out[shade].all())                                         # dark but smooth: kept
        self.assertTrue(out[lips].all())                                          # protected
        clean = (self.region > .5) & ~self.box(54, 90, 14, 50)
        self.assertTrue(out[clean].all())                                         # clean skin in region kept
        self.assertEqual(rep['rejected'], int((~out).sum()))

    def test_beard_gate_keeps_clean_skin_freckles_and_saturated_shade(self):
        from .reconstruction.materials import gate_beard
        rgb = self.skin.copy()
        rng = np.random.default_rng(5)
        freckles = (self.region > .5) & (rng.random(len(rgb)) < .01)
        rgb[freckles] *= .6                                                       # sparse dark dots: not an area
        crease = self.box(70, 71, 10, 86)
        rgb[crease] *= .5                                                         # one dark line (nasolabial fold)
        fold = self.box(52, 66, 50, 90)                                           # dark, rough but warm/saturated shade
        rgb[fold] = np.array([.5, .25, .15])*.6*self.hair[fold, None]
        out, rep = gate_beard(rgb, np.ones(len(rgb)), self.m, self.region, self.yy, self.xx, self.res, self.p, **self.kw)
        np.testing.assert_array_equal(out, self.m)
        self.assertEqual(rep['rejected'], 0)

    def test_beard_gate_drops_fringe_of_hair_already_gated(self):
        from .reconstruction.materials import gate_beard
        core, face = self.box(62, 78, 30, 60), self.box(14, 30, 30, 60)            # moustache core / same hole on the face
        m = self.m & ~core & ~face
        out, rep = gate_beard(self.skin, np.ones(len(m)), m, self.region, self.yy, self.xx, self.res, self.p,
                              hair=core | face, fringe_m=.003, **self.kw)
        ring = self.box(60, 80, 28, 62) & ~core
        self.assertFalse(out[ring].any())                                         # 2 mm ring around the core: dropped
        self.assertTrue(out[m & ~self.box(57, 83, 25, 65)].all())                 # beyond 3 mm (+1 mm growth) and the face: kept
        self.assertGreater(rep['fringe'], 0); self.assertEqual(rep['rejected'], int((m & ~out).sum()))
        small = self.box(62, 66, 30, 34)                                          # 16 mm2 hole: not a beard
        out, rep = gate_beard(self.skin, np.ones(len(m)), self.m & ~small, self.region, self.yy, self.xx, self.res, self.p,
                              hair=small, fringe_m=.003, **self.kw)
        self.assertEqual(rep['rejected'], 0)

    def test_neck_gate_drops_chain_and_tinted_patch_keeps_crease_and_face(self):
        from .reconstruction.materials import gate_neck
        rgb = self.skin.copy()
        chain = self.box(60, 62, 10, 80)                                          # thin yellow line
        rgb[chain] = np.array([.6, .45, .12])*self.pores[chain, None]
        crease = self.box(72, 74, 10, 80)                                         # thin dark line, skin chroma
        rgb[crease] *= .6
        scarf = self.box(80, 92, 30, 50)                                          # blue spill patch
        rgb[scarf] = np.array([.25, .35, .5])*self.pores[scarf, None]
        face = self.box(20, 22, 10, 80)                                           # same line outside the region
        rgb[face] = np.array([.6, .45, .12])*self.pores[face, None]
        out, rep = gate_neck(rgb, np.ones(len(rgb)), self.m, self.region, self.yy, self.xx, self.res, self.p,
                             line_sigma_m=.002, dilate_m=.001)
        self.assertFalse(out[chain].any())
        self.assertFalse(out[self.box(82, 90, 32, 48)].any())
        self.assertTrue(out[crease].all())
        self.assertTrue(out[self.region < .5].all())
        self.assertTrue(out[self.box(67, 70, 0, 96)].all())                       # clean neck between the lines
        self.assertGreater(rep['line'], 0); self.assertGreater(rep['tint'], 0)
        # foreign mask: the tint test only fires where a clothing/necklace label is near
        out2, _ = gate_neck(rgb, np.ones(len(rgb)), self.m, self.region, self.yy, self.xx, self.res, self.p,
                            line_sigma_m=.002, dilate_m=.001, foreign=np.zeros(len(rgb), bool))
        self.assertTrue(out2[self.box(84, 88, 36, 44)].all())
        self.assertFalse(out2[chain].any())


class ToneAnchorTest(unittest.TestCase):
    def test_removes_blue_drift_only(self):
        from server.vhuman.reconstruction.materials import median_chroma, anchor_tone
        rng = np.random.default_rng(0)
        skin = np.array([.45, .25, .14])*np.exp(rng.normal(0, .03, (4000, 1)))
        measured = np.ones(4000, bool); measured[-500:] = False
        ref = median_chroma(skin, measured)
        drifted = skin*[.95, 1., 1.25]                                            # pinker and less red
        out, rep = anchor_tone(drifted, measured, ref, deadband=.02)
        got = median_chroma(out, measured)
        self.assertAlmostEqual((got[2]-got[1]) - (ref[2]-ref[1]), .02, places=6)
        ratio = np.log(out[measured]/drifted[measured])
        self.assertLess(np.ptp(ratio, axis=0).max(), 1e-9)                        # one uniform gain
        np.testing.assert_allclose(ratio.mean(1), 0, atol=1e-9)                   # brightness kept
        np.testing.assert_allclose(ratio[:, 0], ratio[:, 1], atol=1e-9)           # removed orange stays removed
        np.testing.assert_array_equal(out[~measured], drifted[~measured])
        for other in (skin*[.8, 1., 1.], skin*[1., 1., .8], skin*[1., 1., 1.01]): # less red, yellower, within deadband
            np.testing.assert_array_equal(anchor_tone(other, measured, ref)[0], other)


class FineContrastTest(unittest.TestCase):
    def setUp(self):
        self.res = 128; yy, xx = np.mgrid[0:self.res, 0:self.res]; self.yy, self.xx = yy.ravel(), xx.ravel()
        self.p = np.stack([self.xx*.0005, self.yy*.0005, 0*self.xx], 1)
        rng = np.random.default_rng(0)
        self.shade = self.xx >= 80
        self.grain = rng.normal(0, 1, len(self.p))*np.where(self.shade, .2, .06)
        self.rgb = np.array([.45, .28, .2])*np.exp(self.grain)[:, None]
        self.raw = np.where(self.shade, -2., 0.)
        self.m = np.ones(len(self.p), bool)

    def test_caps_only_rough_shade(self):
        from server.vhuman.reconstruction.materials import fine_contrast, cap_fine_contrast
        a = (self.rgb, np.ones(len(self.p)), self.m, self.yy, self.xx, self.res, self.p, self.raw)
        hf, e, ref = fine_contrast(*a)
        protect = (self.yy < 20).astype(float)
        out, rep = cap_fine_contrast(self.rgb, hf, e, ref, self.m, ratio=1.3, floor=.01, protect=protect)
        e2 = fine_contrast(out, *a[1:])[1]
        core = (self.xx > 90) & (self.yy > 30)
        self.assertLess(np.median(e2[core]), 1.45*ref)
        self.assertGreater(np.median(e[core]), 2.5*ref)
        np.testing.assert_array_equal(out[protect > 0], self.rgb[protect > 0])
        np.testing.assert_array_equal(out[self.xx < 60], self.rgb[self.xx < 60])                 # lit pores untouched
        self.assertLess(abs(np.log(out[core]/self.rgb[core]).mean()), .01)                       # low frequencies kept
        self.assertGreater(np.corrcoef(np.log(out[core, 1]), self.grain[core])[0, 1], .9)
        np.testing.assert_array_equal(cap_fine_contrast(self.rgb, hf, e, ref, self.m, floor=1.)[0], self.rgb)

    def test_fill_detail_source_mask(self):
        from server.vhuman.reconstruction.skin_prior import synthesize_detail
        measured = self.xx < 110; rgb = self.rgb.copy(); rgb[~measured] = [.45, .28, .2]
        n = np.tile([0., 0., 1.], (len(rgb), 1)); w = np.ones(len(rgb))
        rough, _ = synthesize_detail(self.p, n, rgb, measured, w, ~measured)
        calm, _ = synthesize_detail(self.p, n, rgb, measured, w, ~measured, source=~self.shade)
        std = lambda c: np.log(c[~measured, 1]).std()
        self.assertLess(std(calm), .6*std(rough))
        np.testing.assert_array_equal(calm[measured], rgb[measured])


if __name__ == "__main__":
    unittest.main()
