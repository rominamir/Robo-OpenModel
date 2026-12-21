import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import rw_transfer as rw


class FrozenTransfer(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.arms = {'base': None, 'self': 'q.safetensors'}
        self.hashes = {}
        for name in ['q.safetensors', 'q.json']:
            p = self.root/name
            p.write_bytes(b'x')
            self.hashes[name] = rw.digest(p)

    def bind(self):
        rw.save(self.root/'freeze.json',dict(arms=self.arms,hashes=self.hashes))
        return rw.frozen(self.root)

    def test_bound(self):
        self.arms['duplicate'] = 'q.safetensors'
        self.assertEqual(self.bind(),self.arms)
        (self.root/'q.json').write_text('tamper')
        with self.assertRaises(ValueError):
            rw.frozen(self.root)

    def test_metadata_required(self):
        del self.hashes['q.json']
        with self.assertRaises(ValueError):
            self.bind()

    def test_reserved_control(self):
        self.arms['solver'] = None
        with self.assertRaises(ValueError):
            self.bind()

    def test_adapter_identity(self):
        folder = self.root/'self.adapter'
        folder.mkdir()
        model = folder/'adapter_model.safetensors'
        model.write_bytes(b'abc')
        config = folder/'adapter_config.json'
        config.write_text('{}')
        program = rw.op.CONTROL
        rw.save(folder/'wsp_edit.json',dict(params=program,sha256=rw.digest(model),
                compiler_sha256=rw.digest(rw.ROOT/'scripts/operator_panel.py')))
        baseline = rw.identity(self.root,'self',program)
        config.write_text('{"r":16}')
        self.assertNotEqual(baseline,rw.identity(self.root,'self',program))
        model.write_bytes(b'def')
        with self.assertRaises(ValueError):
            rw.identity(self.root,'self',program)
