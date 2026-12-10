# Created by hanjunyi
"""Clean relocated build of the Qwen3.6 full-attention NPU graph."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FACompilerTests(unittest.TestCase):
    def test_clean_rebuild_and_cpp_header(self):
        with tempfile.TemporaryDirectory(prefix='q36-fa-') as temporary:
            dest = Path(temporary) / 'compiler'
            shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
                '.git', 'archive', 'output*', 'build', 'evidence', '__pycache__', '*.so',
                'qwen3-8b.py', 'server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable, '-I',
                            str(dest / 'script/only_hbm/qwen36_full_attention.py')],
                           cwd=temporary, check=True)
            manifest = json.loads((dest / 'output_fa/manifest_fa.json').read_text())
            self.assertEqual(manifest['schema'], 'q36-fa-v2')
            self.assertEqual(manifest['symbolic_params'], ['token', 'last_token'])
            self.assertEqual(manifest['heads']['query_heads'], 16)
            self.assertEqual(manifest['heads']['kv_heads'], 2)
            self.assertEqual(manifest['heads']['head_dim'], 256)
            self.assertEqual(manifest['heads']['rotary_dim'], 64)
            for name in ('q36_fa_full.h', 'bindings_fa.h'):
                self.assertEqual((dest / 'output_fa' / name).read_bytes(),
                                 (ROOT / 'output_fa' / name).read_bytes())
            check = dest / 'build/fa_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n#include <cmath>\n'
                             'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                             'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                             'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                             '#include "../output_fa/bindings_fa.h"\n'
                             'int main(){int h=0;uint64_t a[10]={},p[8]={},c[4]={};\n'
                             'q36_fa_full_bind(h,1,0,a,p,c);return 0;}\n')
            subprocess.run(['g++', '-std=c++17', str(check), '-o', str(dest / 'build/fa_check')], check=True)
            subprocess.run([str(dest / 'build/fa_check')], check=True)


if __name__ == '__main__':
    unittest.main()
