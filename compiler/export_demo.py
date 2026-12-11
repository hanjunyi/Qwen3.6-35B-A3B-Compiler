# Created by hanjunyi
"""Explicit build-machine export, not a Demo runtime dependency."""
import argparse
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--demo',required=True);args=p.parse_args()
    demo=Path(args.demo).resolve()
    if {'dlavm_simtool','MoE_Flow_Release','Qwen3.6-35B-A3B-Quant','qwen35_p023_native16_final_20261201',
        'vhk158_text24_release_20261208','vhk158_decode_last_hot_zero_20261208'}.intersection(demo.parts):
        raise ValueError('Refusing to overwrite legacy project')
    source=ROOT/'output';manifest=json.loads((source/'model_manifest.json').read_text())
    if manifest['schema']!='qwen36-dlavm-backend-v1':raise ValueError('Wrong compiler output')
    destination=demo/'generated';destination.mkdir(parents=True,exist_ok=True)
    for path in source.iterdir():
        if path.suffix in ('.h','.json'):shutil.copy2(path,destination/path.name)
    optimized=ROOT/'output_opt'
    if optimized.exists():
        target=demo/'generated_opt';target.mkdir(parents=True,exist_ok=True)
        for path in optimized.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    c1=ROOT/'output_c1'
    if c1.exists():
        target=demo/'generated_c1';target.mkdir(parents=True,exist_ok=True)
        for path in c1.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    device_c=ROOT/'output_c'
    if device_c.exists():
        target=demo/'generated_c';target.mkdir(parents=True,exist_ok=True)
        for path in device_c.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    moe=ROOT/'output_moe'
    if moe.exists():
        target=demo/'generated_moe';target.mkdir(parents=True,exist_ok=True)
        for path in moe.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    fast=ROOT/'output_gdn_fast'
    if fast.exists():
        target=demo/'generated_gdn_fast';target.mkdir(parents=True,exist_ok=True)
        for path in fast.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    kn=ROOT/'output_gdn_kn'
    if kn.exists():
        target=demo/'generated_gdn_kn';target.mkdir(parents=True,exist_ok=True)
        for path in kn.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    ln=ROOT/'output_ln'
    if ln.exists():
        target=demo/'generated_ln';target.mkdir(parents=True,exist_ok=True)
        for path in ln.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    fa=ROOT/'output_fa'
    if fa.exists():
        target=demo/'generated_fa';target.mkdir(parents=True,exist_ok=True)
        for path in fa.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    fa_gate=ROOT/'output_fa_gate'
    if fa_gate.exists():
        target=demo/'generated_fa_gate';target.mkdir(parents=True,exist_ok=True)
        for path in fa_gate.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    resident=ROOT/'output_moe_resident'
    if resident.exists():
        target=demo/'generated_moe_resident';target.mkdir(parents=True,exist_ok=True)
        for path in resident.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    reuse=ROOT/'output_feature_reuse'
    if reuse.exists():
        target=demo/'generated_feature_reuse';target.mkdir(parents=True,exist_ok=True)
        for path in reuse.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    act=ROOT/'output_moe_act'
    if act.exists():
        target=demo/'generated_moe_act';target.mkdir(parents=True,exist_ok=True)
        for path in act.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    slots=ROOT/'output_fa_slots'
    if slots.exists():
        target=demo/'generated_fa_slots';target.mkdir(parents=True,exist_ok=True)
        for path in slots.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    merge=ROOT/'output_moe_merge'
    if merge.exists():
        target=demo/'generated_moe_merge';target.mkdir(parents=True,exist_ok=True)
        for path in merge.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    cumulative=ROOT/'output_fa_cumulative'
    if cumulative.exists():
        target=demo/'generated_fa_cumulative';target.mkdir(parents=True,exist_ok=True)
        for path in cumulative.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    offload=ROOT/'output_fa_offload'
    if offload.exists():
        target=demo/'generated_fa_offload';target.mkdir(parents=True,exist_ok=True)
        for path in offload.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    km=ROOT/'output_gdn_km'
    if km.exists():
        target=demo/'generated_gdn_km';target.mkdir(parents=True,exist_ok=True)
        for path in km.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    mtp=ROOT/'output_mtp'
    if mtp.exists():
        target=demo/'generated_mtp';target.mkdir(parents=True,exist_ok=True)
        for path in mtp.iterdir():
            if path.suffix in ('.h','.json'):shutil.copy2(path,target/path.name)
    print('Copied backend headers/manifest to',destination,'; deployment no longer needs Compiler')

if __name__=='__main__':main()
