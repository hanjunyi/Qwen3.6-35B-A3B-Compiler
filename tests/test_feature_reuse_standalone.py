# Created by hanjunyi
"""Standalone contract for the compiler-derived router feature binding."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FeatureReuseStandalone(unittest.TestCase):
    def test_script_output_matches_backend_manifest(self):
        subprocess.run([sys.executable, '-I', str(ROOT / 'script/only_hbm/qwen36_feature_reuse.py')],
                       check=True, capture_output=True, text=True)
        out = ROOT / 'output_feature_reuse'
        manifest = json.loads((out / 'manifest_feature_reuse.json').read_text())
        self.assertEqual(manifest['schema'], 'q36-feature-reuse-v1')
        self.assertEqual(manifest['pipeline'], 'adr -> infer_type -> backend.build -> get_source')
        graphs = json.loads((ROOT / 'output/model_manifest.json').read_text())['subgraphs']
        router = [g for g in graphs if g['name'] == 'qwen36_linear_2048_256'][0]
        self.assertEqual(manifest['feature'], router['inputs'][0])
        self.assertEqual(manifest['output'], router['outputs'][0])
        header = (out / 'q36_feature_reuse.h').read_text()
        self.assertTrue(header.startswith('// Created by hanjunyi'))
        self.assertIn(f'#define Q36_ROUTER_FEATURE_ADDR 0x{manifest["feature"]["address"]:09x}ull', header)
        self.assertIn('Q36_ROUTER_FEATURE_BYTES_PER_PORT 128', header)
        self.assertNotIn('CSB_Write(', header)

    def test_export_target_is_explicit(self):
        source = (ROOT / 'compiler/export_demo.py').read_text()
        self.assertIn("reuse=ROOT/'output_feature_reuse'", source)
        self.assertIn("demo/'generated_feature_reuse'", source)


if __name__ == '__main__':
    unittest.main()
