# Created by hanjunyi
"""Staged GDN clean relocation/compiler/header checks, no hardware."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]


class StageCompileTests(unittest.TestCase):
    def test_relocated_staged_graphs(self):
        with tempfile.TemporaryDirectory(prefix='q36-gdn-stage-') as temporary:
            dest=Path(temporary)/'compiler'
            shutil.copytree(ROOT,dest,ignore=shutil.ignore_patterns('.git','archive','output*','build','evidence','__pycache__','*.so'))
            subprocess.run([sys.executable,'-I',str(dest/'script/only_hbm/qwen36_gdn_stage_batch.py')],cwd=temporary,check=True)
            m=json.loads((dest/'output_gdn_fast/manifest_gdn_fast.json').read_text())
            self.assertEqual(len(m['graphs']),6)
            for graph in m['graphs']:
                self.assertEqual((dest/'output_gdn_fast'/graph['header']).read_bytes(),
                                 (ROOT/'output_gdn_fast'/graph['header']).read_bytes())
            check=dest/'build/stage_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                '#include "../output_gdn_fast/bindings_gdn_fast.h"\nint main(){return 0;}\n')
            subprocess.run(['g++','-std=c++17',str(check),'-o',str(dest/'build/stage_check')],check=True)
            subprocess.run([str(dest/'build/stage_check')],check=True)

if __name__=='__main__':unittest.main()
