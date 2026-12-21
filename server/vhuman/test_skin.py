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


if __name__ == "__main__":
    unittest.main()
