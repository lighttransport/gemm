import json
from pathlib import Path
import tempfile
import unittest

from server.vhuman.agentic.eye_cohort import report


class Cohort(unittest.TestCase):
    def test_locked_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = dict(device='cpu', samples=128, resolution=1024, quality='full',
                           explicit_camera={}, lighting='hdri', hdri={'sha256': 'abc'}, exposure=0.)
            for name in ('one', 'two'):
                for variant in ('baseline', 'combined'):
                    folder = root/name/variant/'bench'
                    (folder/'render').mkdir(parents=True)
                    (folder/'photo.png').write_bytes(b'same source')
                    path = folder/'render/request.json'
                    path.write_text(json.dumps(request))
                    row = dict(overlap=.8, opening_reference={'source': 'network'},
                               visible=dict(reflections=dict(extra=0, missed=1),
                                            photo=dict(white_gradient=.3), render=dict(white_gradient=.2)))
                    (folder/'eyes.json').write_text(json.dumps(dict(rings={}, eyes=dict(left=row, right=row))))
            result = report(root, ['one', 'two'], ['two'])
            self.assertEqual(result['groups']['held_out']['reflections_missed']['paired'], 2)
            self.assertAlmostEqual(result['groups']['development']['white_gradient_error']['mean'][0], .1)
            with self.assertRaises(ValueError):
                report(root, ['one'], ['two'])
            reverse = report(root, ['one', 'two'], ['two'], variant='baseline', reference='combined')
            self.assertEqual(reverse['reference'], 'combined')
            with self.assertRaisesRegex(ValueError, 'different reference'):
                report(root, ['one'], [], variant='combined', reference='combined')
            path.write_text(json.dumps(dict(request, samples=32)))
            with self.assertRaisesRegex(ValueError, 'samples'):
                report(root, ['one', 'two'], ['two'])
