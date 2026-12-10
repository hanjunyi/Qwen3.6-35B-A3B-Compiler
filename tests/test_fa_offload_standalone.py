# Created by hanjunyi
"""Clean relocated build of the three NPU full-attention offload primitives."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADERS = ('q36_fa_qnorm.h', 'q36_fa_knorm.h', 'q36_fa_rope_q.h',
           'q36_fa_rope_k.h', 'q36_fa_gate_mul.h')


class FAOffloadCompilerTests(unittest.TestCase):
    def test_clean_rebuild_and_cpp_header(self):
        with tempfile.TemporaryDirectory(prefix='q36-fa-offload-') as temporary:
            dest = Path(temporary) / 'compiler'
            shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
                '.git', 'archive', 'output*', 'build', 'evidence', '__pycache__', '*.so',
                'qwen3-8b.py', 'server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable, '-I', str(dest / 'script/only_hbm/qwen36_fa_offload.py')],
                           cwd=temporary, check=True)
            manifest = json.loads((dest / 'output_fa_offload/manifest_fa_offload.json').read_text())
            self.assertEqual(manifest['schema'], 'q36-fa-offload-v1')
            self.assertEqual(len(manifest['graphs']), 5)
            self.assertEqual(manifest['heads']['logical_channels'], 256)
            for name in HEADERS + ('bindings_fa_offload.h',):
                self.assertEqual((dest / 'output_fa_offload' / name).read_bytes(),
                                 (ROOT / 'output_fa_offload' / name).read_bytes(), name)
            check = dest / 'build/fa_offload_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n#include <cmath>\n'
                             'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                             'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                             'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                             '#include "../output_fa_offload/bindings_fa_offload.h"\n'
                             'int main(){int h=0;uint64_t p[4]={0},in[2]={0},out[1]={0};\n'
                             'q36_fa_qnorm_bind(h,in,p,out);q36_fa_knorm_bind(h,in,p,out);\n'
                             'q36_fa_rope_q_bind(h,0,in,p,out);q36_fa_rope_k_bind(h,0,in,p,out);\n'
                             'q36_fa_gate_mul_bind(h,in,p,out);return 0;}\n')
            subprocess.run(['g++', '-std=c++17', str(check), '-o', str(dest / 'build/fa_offload_check')], check=True)
            subprocess.run([str(dest / 'build/fa_offload_check')], check=True)


if __name__ == '__main__':
    unittest.main()
