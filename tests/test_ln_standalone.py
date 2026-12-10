# Created by hanjunyi
"""Clean relocated build of the Qwen3.6 NPU LN graphs."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LNCompilerTests(unittest.TestCase):
    def test_clean_rebuild_and_cpp_header(self):
        with tempfile.TemporaryDirectory(prefix='q36-ln-') as temporary:
            dest = Path(temporary) / 'compiler'
            shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
                '.git', 'archive', 'output*', 'build', 'evidence', '__pycache__', '*.so',
                'qwen3-8b.py', 'server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable, '-I', str(dest / 'script/only_hbm/qwen36_ln.py')],
                           cwd=temporary, check=True)
            manifest = json.loads((dest / 'output_ln/manifest_ln.json').read_text())
            self.assertEqual(manifest['schema'], 'q36-ln-v1')
            self.assertEqual(len(manifest['graphs']), 3)
            for name in ('q36_ln.h', 'q36_ln_head_q.h', 'q36_ln_head_k.h'):
                self.assertEqual((dest / 'output_ln' / name).read_bytes(),
                                 (ROOT / 'output_ln' / name).read_bytes())
            check = dest / 'build/ln_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n#include <cmath>\n'
                             'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                             'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                             'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                             '#include "../output_ln/bindings_ln.h"\n'
                             'int main(){int h=0;q36_ln_bind(h,0,0,0);q36_ln_head_q_bind(h,0,0,0);'
                             'q36_ln_head_k_bind(h,0,0,0);return 0;}\n')
            subprocess.run(['g++', '-std=c++17', str(check), '-o', str(dest / 'build/ln_check')], check=True)
            subprocess.run([str(dest / 'build/ln_check')], check=True)


if __name__ == '__main__':
    unittest.main()
