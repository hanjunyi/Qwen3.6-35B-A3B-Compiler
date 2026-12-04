# Created by hanjunyi
"""Migration tests: clean-copy build with old project/model reads forbidden."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = 'script/only_hbm/qwen36_moe_gdn_scheme_a.py'


def digests(folder):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.iterdir() if path.is_file()}


class StandaloneTests(unittest.TestCase):
    def test_clean_migration(self):
        with tempfile.TemporaryDirectory(prefix='q36-compiler-migration-') as temporary:
            work = Path(temporary)
            migrated = work / 'compiler'
            shutil.copytree(ROOT, migrated, ignore=shutil.ignore_patterns(
                'build', 'generated', '__pycache__', '*.pyc', '*.so'))
            guarded = r'''
import os, pathlib, runpy, sys
project = pathlib.Path(sys.argv[1]).resolve()
blocked = ('/home/metachip/dlavm_simtool', '/home/metachip/models',
           '/home/metachip/MoE_Flow_Release',
           '/home/metachip/junyi/Qwen3.6-35B-A3B-Quant',
           '/home/metachip/junyi/Qwen3.6-35B-A3B-FPGA-Demo',
           '/home/metachip/junyi/qwen35_p023_native16_final_20261201')
def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = str(pathlib.Path(os.fsdecode(args[0])).resolve())
        if any(path == base or path.startswith(base + '/') for base in blocked):
            raise RuntimeError('External project/model access: ' + path)
    if event == 'subprocess.Popen':
        for arg in args[1]:
            if any(base in os.fsdecode(arg) for base in blocked):
                raise RuntimeError('External subprocess dependency: ' + os.fsdecode(arg))
sys.addaudithook(audit)
sys.argv = [str(project / 'script/only_hbm/qwen36_moe_gdn_scheme_a.py')]
runpy.run_path(sys.argv[0], run_name='__main__')
for name, module in sys.modules.items():
    if name == 'dlavm' or name.startswith('dlavm.'):
        filename = getattr(module, '__file__', None)
        if filename:
            assert pathlib.Path(filename).resolve().is_relative_to(project), (name, filename)
'''
            environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            result = subprocess.run([sys.executable, '-I', '-c', guarded, str(migrated)],
                                    cwd=work, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = migrated / 'generated'
            self.assertEqual(len(list(output.iterdir())), 44)
            self.assertTrue((migrated / 'build/dlavm_support.so').is_file())
            first = digests(output)
            # Normal project-root entry must work without -I too.
            result = subprocess.run([sys.executable, ENTRY], cwd=migrated, env=environment,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(first, digests(output))
            source_manifest = json.loads((output / 'mvm_kernels.json').read_text())
            self.assertTrue(all(not Path(name).is_absolute() for name in source_manifest['source_sha256']))
            generated_here = ROOT / 'generated'
            for header in output.glob('*.h'):
                self.assertEqual(header.read_bytes(), (generated_here / header.name).read_bytes())
            compiler = shutil.which(os.environ.get('CXX', 'g++'))
            self.assertIsNotNone(compiler)
            subprocess.run([compiler, '-std=c++17', '-O2', 'tests/header_check.cpp',
                            '-o', 'build/header_check'], cwd=migrated, check=True)
            subprocess.run(['build/header_check'], cwd=migrated, check=True)

    def test_legacy_output_rejected(self):
        with tempfile.TemporaryDirectory(prefix='q36-output-guard-') as temporary:
            forbidden = Path(temporary) / 'dlavm_simtool' / 'output'
            result = subprocess.run([sys.executable, '-I', str(ROOT / ENTRY),
                                     '--output', str(forbidden)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('read-only legacy project', result.stderr)
            self.assertFalse(forbidden.exists())


if __name__ == '__main__':
    unittest.main()
