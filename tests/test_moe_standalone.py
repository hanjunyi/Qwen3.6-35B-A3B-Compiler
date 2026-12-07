# Created by hanjunyi
"""Compile optional MoE add from clean relocated local sources, no FPGA."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class MoECompilerTests(unittest.TestCase):
    def test_clean_compile(self):
        with tempfile.TemporaryDirectory(prefix='q36-moe-compiler-') as temporary:
            dest=Path(temporary)/'compiler'
            shutil.copytree(ROOT,dest,ignore=shutil.ignore_patterns(
                '.git','archive','output*','build','evidence','__pycache__','*.so'))
            code=r'''
from pathlib import Path
import runpy,sys
root=Path(sys.argv[1])
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=str(args[0])
  if 'dlavm_simtool' in path or 'FPGA-Demo' in path or '/home/metachip/models/' in path:
   raise RuntimeError('External dependency:'+path)
sys.addaudithook(guard)
runpy.run_path(str(root/'script/only_hbm/qwen36_moe_device_sum.py'),run_name='__main__')
'''
            subprocess.run([sys.executable,'-I','-c',code,str(dest)],cwd=temporary,check=True)
            graph=json.loads((dest/'output_moe/manifest_moe.json').read_text())['graphs'][0]
            source=dest/'output_moe/q36_moe_add.h'
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),graph['sha256'])
            self.assertEqual(source.read_bytes(),(ROOT/'output_moe/q36_moe_add.h').read_bytes())
            check=dest/'build/moe_check.cpp'
            check.write_text('// Created by hanjunyi\n#include <cstdint>\n#include <cstdio>\n'
                'using HANDLE=int;\nvoid CSB_Write(HANDLE&,uint32_t,uint32_t){}\n'
                'uint32_t CSB_Read(HANDLE&,uint32_t){return 1;}\n'
                'int DDR_Write_bin(HANDLE&,const char*,uint64_t,uint64_t){return 0;}\n'
                '#include "../output_moe/bindings_moe.h"\nint main(){return 0;}\n')
            subprocess.run(['g++','-std=c++17',str(check),'-o',str(dest/'build/moe_check')],check=True)
            subprocess.run([str(dest/'build/moe_check')],check=True)

if __name__=='__main__':unittest.main()
