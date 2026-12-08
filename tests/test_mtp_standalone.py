# Created by hanjunyi
"""Clean local multirow MTP graph compile; no legacy/model/Demo access."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]


class MTPCompilerTests(unittest.TestCase):
    def test_clean_multirow_compile(self):
        with tempfile.TemporaryDirectory(prefix='q36-mtp-compiler-') as directory:
            dest=Path(directory)/'compiler'
            shutil.copytree(ROOT,dest,ignore=shutil.ignore_patterns('.git','archive','output*','build','evidence','__pycache__','*.so',
                'qwen3-8b.py','server_last_token_2048_qwen3_8b-mtp.h'))
            subprocess.run([sys.executable,'-I',str(dest/'script/only_hbm/qwen36_mtp_verify.py')],cwd=directory,check=True)
            manifest=json.loads((dest/'output_mtp/manifest_mtp.json').read_text())
            self.assertEqual(len(manifest['graphs']),18)
            for graph in manifest['graphs']:
                self.assertEqual((dest/'output_mtp'/graph['header']).read_bytes(),(ROOT/'output_mtp'/graph['header']).read_bytes())
            check=dest/'build/mtp_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                '#include "../output_mtp/bindings_mtp.h"\nint main(){return 0;}\n')
            subprocess.run(['g++','-std=c++17',str(check),'-o',str(dest/'build/mtp_check')],check=True)
            subprocess.run([str(dest/'build/mtp_check')],check=True)

if __name__=='__main__':unittest.main()
