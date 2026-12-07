# Created by hanjunyi
"""Clean-copy scheme-C compiler regression: local sources only, no FPGA."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class CCompilerTests(unittest.TestCase):
    def test_clean_c_compile_and_header_syntax(self):
        with tempfile.TemporaryDirectory(prefix='q36-c-compiler-') as temporary:
            dest=Path(temporary)/'compiler'
            shutil.copytree(ROOT,dest,ignore=shutil.ignore_patterns(
                '.git','archive','output*','build','evidence','__pycache__','*.so'))
            subprocess.run([sys.executable,'-I',str(dest/'script/only_hbm/qwen36_gdn_scheme_c.py')],
                           cwd=temporary,check=True)
            manifest=json.loads((dest/'output_c/manifest_c.json').read_text())
            self.assertEqual(len(manifest['graphs']),6)
            self.assertIn('c-full',manifest['modes'])
            for graph in manifest['graphs']:
                original=ROOT/'output_c'/(graph['name']+'.h')
                self.assertEqual((dest/'output_c'/(graph['name']+'.h')).read_bytes(),original.read_bytes())
            check=dest/'build/c_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                '#include "../output_c/bindings_c.h"\nint main(){return 0;}\n')
            subprocess.run(['g++','-std=c++17',str(check),'-o',str(dest/'build/c_check')],check=True)
            subprocess.run([str(dest/'build/c_check')],check=True)

if __name__=='__main__':unittest.main()
