# Created by hanjunyi
"""Compatibility entry; the model graph lives in script/only_hbm."""
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True

if __name__ == '__main__':
    entry = (Path(__file__).resolve().parents[1] / 'script/only_hbm/qwen36_moe_gdn_scheme_a.py')
    runpy.run_path(str(entry), run_name='__main__')
