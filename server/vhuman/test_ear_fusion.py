import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .agentic.ear_fusion import observe, project, sample, optimize, fuse_depth, align_colors, bake
from .agentic.stages.gen_angles import pose_prompt


class EarFusionTests(unittest.TestCase):
    def setUp(self):
        n = 32
        y, z = np.mgrid[-1:1:32j,-1:1:32j]
        self.points = np.column_stack([np.zeros(n*n),y.ravel()*.012,z.ravel()*.009])
        self.normal = np.tile([1.,0.,0.], (len(self.points),1))
        v = np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
        self.tri = np.vstack([np.stack((v,v+n,v+1),1),np.stack((v+1,v+n,v+n+1),1)])
        y, x = np.mgrid[:96,:96]
        self.view = dict(mask=np.ones((96,96),bool),yaw=90,pitch=0,synthetic=False,
                         rgb=np.stack([.5+.1*np.sin(x/8), .4+.1*np.sin(y/12), .3+.1*np.cos(x/12)],2).astype('f'))

    def test_pose(self):
        self.assertIn('back-right',pose_prompt(135,30))
        self.assertIn('low-angle',pose_prompt(-90,-30))

    def test_projection(self):
        uv, _, face, _, _ = project(self.points,self.normal,self.view)
        self.assertTrue((face > .99).all())
        rgb, valid = sample(self.view,np.tile(uv,(40,1)))
        self.assertEqual(len(rgb),40960)
        self.assertTrue(valid.reshape(-1,32,32)[:,1:-1,1:-1].all())
        self.assertFalse(valid.reshape(-1,32,32)[:,0].any())

    def test_tsdf(self):
        def row(yaw):
            view = dict(self.view,yaw=yaw)
            uv, _, face, _, _ = project(self.points,self.normal,view)
            return view, uv, face, None
        h = np.full(len(self.points),.45)
        for views in ([row(90)], [row(90),row(95)]):
            self.assertFalse(fuse_depth(self.points,self.normal,h,views)[1].any())
        actual, support = fuse_depth(self.points,self.normal,h,[row(70),row(110)])
        self.assertGreater(support[1*32:-32].mean(),.9)
        self.assertAlmostEqual(float(np.median(actual)),.45,delta=.04)

    def test_joint_fit_and_bake(self):
        inputs = [self.view,dict(self.view,yaw=65,synthetic=True)]
        state, maps, report = optimize(self.points,self.normal,self.tri,np.ones(len(self.points)),inputs,5,'splat')
        self.assertLess(report['end'],report['start'])
        self.assertTrue(np.isfinite(state['height_mm']).all())
        data = dict(skin_uvs=maps[0][1][self.tri],auricle_weight=np.ones(len(self.points)))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            n = bake(data,np.arange(len(self.points)),np.ones(len(self.tri),bool),self.tri,maps,state,
                     out,'left',256,np.full((64,64,3),128,np.uint8))
            self.assertGreater(n, 10000)
            with Image.open(out/'ear_left.png') as im:
                self.assertEqual(im.mode,'RGBA')
            with Image.open(out/'support_left.png') as im:
                self.assertTrue((np.asarray(im)==3).any())

    def test_bad_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            Image.new('RGB',(128,128)).save(path/'a.png')
            with self.assertRaisesRegex(ValueError,'no ear'):
                observe(dict(image='a.png',mask='a.png'),None,path)
