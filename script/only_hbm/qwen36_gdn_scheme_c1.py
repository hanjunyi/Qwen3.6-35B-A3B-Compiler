# Created by hanjunyi
"""Scheme C stage1: device RMSNorm(y)*SiLU(z), row-major head layout.

This is NOT complete scheme C: recurrent state still uses CPU FP32 in C1.
The graph uses local dlavm infer_type/backend.build. No custom CSR emulation.
"""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
import dlavm
from dlavm import adr
from dlavm.adr import DataEnum as de
from compiler.backend_build import Qwen36FPGA,compile_graph


def var(name):
    x=adr.var_hbm(name,[1,32,512],device=Qwen36FPGA)
    x.prefix='hbm'  # Boundary inputs must not alias one another/reusable output.
    return x


def main():
    output=ROOT/'output_c1';output.mkdir(exist_ok=True)
    y=var('y');z=var('z')
    norm=adr.const_hbm('gated_norm','norm_%02lu.bin',[1024],dtype=de.fp16,device=Qwen36FPGA)
    lut=adr.const_hbm('silu_lut','silu_%02lu.bin',[1536],dtype=de.fp16,ports_occupied=1,device=Qwen36FPGA)
    normalized=dlavm.nn.rms_norm(y,norm,head_num=1,logical_channels=128)
    gate=dlavm.nn.activate(z,lut)
    result=dlavm.nn.mul(normalized,gate)
    graph=compile_graph(result,'q36_c1_gated_norm',output,['y','z'],['output'])
    (output/'manifest_c1.json').write_text(json.dumps({'created_by':'hanjunyi','schema':'q36-gdn-c1-v1',
        'graph':graph,'state_backend':'CPU FP32; C1 is only gated-output stage',
        'layout':'32 rows x128 channels, each row zero-padded to512',
        'approximation':'PiecewiseSiLU and FP16 rounding; runtime row scaling plus explicit CPU modelepsilon correction required'},indent=2)+'\n')
    lines=['// Created by hanjunyi','#pragma once','#include "q36_c1_gated_norm.h"',
           'static void q36_c1_run(HANDLE& device,const uint64_t* inputs,const uint64_t* params,uint64_t output) {']
    for i,p in enumerate(graph['inputs']):lines.append(f'q36_c1_gated_norm::{p["symbol"]}=inputs[{i}];')
    for i,p in enumerate(graph['parameters']):lines.append(f'q36_c1_gated_norm::{p["symbol"]}=params[{i}];')
    lines.append(f'q36_c1_gated_norm::{graph["outputs"][0]["symbol"]}=output;')
    lines+=['q36_c1_gated_norm::model_run(device);','}']
    (output/'bindings_c1.h').write_text('\n'.join(lines)+'\n')
    # Experimental fused consumer: row-major padded heads [32,512] are physically
    # contiguous as one 16384-channel feature for token=1. Out weights embed each
    # original 128-wide head into the first128 of512; remaining channels are zero.
    yf=var('y');zf=var('z');cf=var('epsilon_correction')
    nw=adr.const_hbm('norm','norm_%02lu.bin',[1024],dtype=de.fp16,device=Qwen36FPGA)
    sw=adr.const_hbm('silu','silu_%02lu.bin',[1536],dtype=de.fp16,ports_occupied=1,device=Qwen36FPGA)
    u=dlavm.nn.mul(dlavm.nn.rms_norm(yf,nw,head_num=1,logical_channels=128),dlavm.nn.activate(zf,sw))
    corrected=dlavm.nn.mul(u,cf)
    flattened=dlavm.reshape(corrected,new_shape=[1,1,16384])
    ow=adr.const_hbm('out_weight','out_weight_%02lu.bin',[2048,16384],device=Qwen36FPGA)
    ob=adr.const_hbm('out_bn','out_bn_%02lu.bin',[4096],dtype=de.fp16,device=Qwen36FPGA)
    attention=dlavm.nn.mvm_f16xi4(flattened,ow,ob)
    fused=compile_graph(attention,'q36_c1_fused_out',output,['y','z','epsilon_correction'],['attention'])
    (output/'manifest_c1_fused.json').write_text(json.dumps({'created_by':'hanjunyi','graph':fused,
        'state_backend':'CPU FP32; fused output consumer only','expanded_out_chin':16384,
        'original_out_chin':4096,'weight_layout':'32 heads, original128 to first128 of512'},indent=2)+'\n')
    lines=['// Created by hanjunyi','#pragma once','#include "q36_c1_fused_out.h"',
           'static void q36_c1_fused_run(HANDLE& device,const uint64_t* inputs,const uint64_t* params,uint64_t output) {']
    for i,b in enumerate(fused['inputs']):lines.append(f'q36_c1_fused_out::{b["symbol"]}=inputs[{i}];')
    for i,b in enumerate(fused['parameters']):lines.append(f'q36_c1_fused_out::{b["symbol"]}=params[{i}];')
    lines.append(f'q36_c1_fused_out::{fused["outputs"][0]["symbol"]}=output;')
    lines+=['q36_c1_fused_out::model_run(device);','}']
    (output/'bindings_c1_fused.h').write_text('\n'.join(lines)+'\n')
    print('Compiled C1 output gate and fused consumer graphs (not full GDN):',output)

if __name__=='__main__':main()
