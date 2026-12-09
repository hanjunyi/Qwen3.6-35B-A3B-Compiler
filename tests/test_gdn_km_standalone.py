# Created by hanjunyi
"""Clean relocated build of the experimental multi-head GDN read graph."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class KMCompilerTests(unittest.TestCase):
    def test_clean_rebuild_and_cpp_header(self):
        with tempfile.TemporaryDirectory(prefix='q36-gdn-km-') as temporary:
            dest = Path(temporary) / 'compiler'
            shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
                '.git', 'archive', 'output*', 'build', 'evidence', '__pycache__', '*.so',
                'qwen3-8b.py', 'server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable, '-I', str(dest / 'script/only_hbm/qwen36_gdn_km_stage.py')],
                           cwd=temporary, check=True)
            manifest = json.loads((dest / 'output_gdn_km/manifest_gdn_km.json').read_text())
            self.assertEqual(len(manifest['graphs']), 3)
            self.assertEqual(manifest['expected_read_starts'], 33)
            for graph in manifest['graphs']:
                self.assertEqual((dest / 'output_gdn_km' / graph['header']).read_bytes(),
                                 (ROOT / 'output_gdn_km' / graph['header']).read_bytes())
            check = dest / 'build/km_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                             'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                             'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                             'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                             '#include "../output_gdn_km/bindings_gdn_km.h"\nint main(){return 0;}\n')
            subprocess.run(['g++', '-std=c++17', str(check), '-o', str(dest / 'build/km_check')], check=True)
            subprocess.run([str(dest / 'build/km_check')], check=True)


if __name__ == '__main__':
    unittest.main()
