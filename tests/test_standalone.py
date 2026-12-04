# Created by hanjunyi
"""Clean relocation test of actual graph/infer_type/backend.build compiler."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import json

ROOT=Path(__file__).resolve().parents[1]


class StandaloneTests(unittest.TestCase):
    def test_clean_copy_backend(self):
        with tempfile.TemporaryDirectory(prefix='q36-backend-compiler-') as temporary:
            destination=Path(temporary)/'compiler'
            shutil.copytree(ROOT,destination,ignore=shutil.ignore_patterns('archive','output','build','evidence','__pycache__','*.so'))
            code=r'''
import pathlib,runpy,sys
root=pathlib.Path(sys.argv[1]);sys.argv=[str(root/'script/only_hbm/qwen36_moe_gdn_scheme_a.py')]
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=str(args[0])
  if '/home/metachip/dlavm_simtool' in p or '/home/metachip/models' in p or 'FPGA-Demo' in p:raise RuntimeError('External dependency:'+p)
sys.addaudithook(guard);runpy.run_path(sys.argv[0],run_name='__main__')
for name,module in sys.modules.items():
 if name=='dlavm' or name.startswith('dlavm.'):
  path=getattr(module,'__file__',None)
  if path:assert pathlib.Path(path).resolve().is_relative_to(root.resolve())
'''
            subprocess.run([sys.executable,'-I','-c',code,str(destination)],cwd=temporary,check=True)
            manifest=json.loads((destination/'output/model_manifest.json').read_text())
            self.assertEqual(len(manifest['subgraphs']),13)
            for graph in manifest['subgraphs']:
                header=(destination/'output'/graph['header']).read_text()
                self.assertIn('model_run(',header);self.assertIn('CSB_Write(',header)
                self.assertIn('load_params(',header);self.assertIn('runtime0',header)
                self.assertNotIn('q36_schedule',header)
            subprocess.run(['g++','-std=c++17','tests/header_check.cpp','-o','build/check'],cwd=destination,check=True)
            subprocess.run(['build/check'],cwd=destination,check=True)

if __name__=='__main__':unittest.main()
