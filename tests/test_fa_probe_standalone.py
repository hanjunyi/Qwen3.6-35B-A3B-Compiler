# Created by hanjunyi
"""Clean relocated rebuild of the symbolic full-attention compile probe."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FAProbeTests(unittest.TestCase):
    def test_clean_rebuild_and_cpp_header(self):
        with tempfile.TemporaryDirectory(prefix='q36-fa-probe-') as temporary:
            dest = Path(temporary) / 'compiler'
            shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
                '.git', 'archive', 'output*', 'build', 'evidence', '__pycache__', '*.so',
                'qwen3-8b.py', 'server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable, '-I',
                            str(dest / 'script/only_hbm/qwen36_full_attention_probe.py')],
                           cwd=temporary, check=True)
            manifest = json.loads((dest / 'output_fa_probe/manifest_fa_probe.json').read_text())
            self.assertEqual(manifest['schema'], 'q36-fa-probe-v1')
            self.assertEqual(manifest['symbolic_params'], ['token', 'last_token'])
            self.assertEqual(manifest['graph']['symbolic'], ['token', 'last_token'])
            self.assertFalse(manifest['production_promoted'])
            header = (dest / 'output_fa_probe/q36_fa_symbolic.h').read_text()
            self.assertEqual(header, (ROOT / 'output_fa_probe/q36_fa_symbolic.h').read_text())
            self.assertIn('static void model_run(HANDLE& device, int token, int last_token) {', header)
            for step in ('rope_step_1', 'kvcache2hbm_step_2', 'mvm_f16xf16_step_3', 'softmax_step_4'):
                self.assertIn(step, header)
            check = dest / 'build/fa_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                             'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                             'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                             'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                             '#include "../output_fa_probe/bindings_fa_probe.h"\n'
                             'int main(){int h=0;q36_fa_symbolic_bind(h,1,0);return 0;}\n')
            subprocess.run(['g++', '-std=c++17', str(check), '-o', str(dest / 'build/fa_check')], check=True)
            subprocess.run([str(dest / 'build/fa_check')], check=True)


if __name__ == '__main__':
    unittest.main()
