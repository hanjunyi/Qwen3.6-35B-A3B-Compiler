# Created by hanjunyi
"""Clean relocated build of K-narrow GDN graph headers."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class KNCompilerTests(unittest.TestCase):
    def test_clean_rebuild_and_cpp_header(self):
        with tempfile.TemporaryDirectory(prefix='q36-gdn-kn-') as temporary:
            dest = Path(temporary) / 'compiler'
            shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
                '.git', 'archive', 'output*', 'build', 'evidence', '__pycache__', '*.so',
                'qwen3-8b.py', 'server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable, '-I', str(dest / 'script/only_hbm/qwen36_gdn_kn_stage.py')],
                           cwd=temporary, check=True)
            manifest = json.loads((dest / 'output_gdn_kn/manifest_gdn_kn.json').read_text())
            self.assertEqual(len(manifest['graphs']), 6)
            self.assertEqual(manifest['expected_launches']['recurrence'], 196)
            for graph in manifest['graphs']:
                self.assertEqual((dest / 'output_gdn_kn' / graph['header']).read_bytes(),
                                 (ROOT / 'output_gdn_kn' / graph['header']).read_bytes())
            burst = [g['name'] for g in manifest['graphs']
                     if 'CSB_Write_Burst_16(' in
                     (dest / 'output_gdn_kn' / g['header']).read_text()]
            self.assertEqual(set(burst), {'q36_kn_read', 'q36_kn_outer'})
            mvm_burst = [g['name'] for g in manifest['graphs']
                         if 'CSB_Write_Burst_33(' in
                         (dest / 'output_gdn_kn' / g['header']).read_text()]
            self.assertEqual(set(mvm_burst), {'q36_kn_read', 'q36_kn_outer'})
            for name in mvm_burst:
                header = (dest / 'output_gdn_kn' / (name + '.h')).read_text()
                self.assertIn('CSB_Write_Burst_33(2,', header)
                self.assertEqual(header.count('CSB_Write_Burst_33('), 1)
            for name in burst:
                header = (dest / 'output_gdn_kn' / (name + '.h')).read_text()
                self.assertIn('CSB_Write_Burst_16(130,', header)
                self.assertEqual(header.count('CSB_Write_Burst_16('), 1)
                self.assertIn('csb_burst: True',
                              (dest / 'output_gdn_kn' / (name + '.prototxt')).read_text())
            check = dest / 'build/kn_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                             'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                             'void CSB_Write_Burst_16(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,'
                             'uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,'
                             'uint32_t,uint32_t,uint32_t,uint32_t,uint32_t){}\n'
                             + 'void CSB_Write_Burst_33(' + ','.join(['uint32_t'] * 34) + '){}\n' +
                             'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                             'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                             '#include "../output_gdn_kn/bindings_gdn_kn.h"\nint main(){return 0;}\n')
            subprocess.run(['g++', '-std=c++17', str(check), '-o', str(dest / 'build/kn_check')], check=True)
            subprocess.run([str(dest / 'build/kn_check')], check=True)


if __name__ == '__main__':
    unittest.main()
