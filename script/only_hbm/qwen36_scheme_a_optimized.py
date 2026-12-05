# Created by hanjunyi
"""Scheme A optimized subgraphs; unchanged adr/infer_type/backend.build pipeline."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
import dlavm
from dlavm import adr
from dlavm.adr import DataEnum as de
from compiler.backend_build import compile_graph,Qwen36FPGA


def weight(name,shape,dtype=de.int4,ports=None):
    return adr.const_hbm(name,name+'_%02lu.bin',shape,dtype=dtype,ports_occupied=ports,device=Qwen36FPGA)


def main():
    output=ROOT/'output_opt';output.mkdir(exist_ok=True);graphs=[]
    hidden=adr.var_hbm('input',[1,1,2048],device=Qwen36FPGA)
    logits=dlavm.nn.mvm_f16xi4(hidden,weight('lm_weight',[248320,2048]),
                             weight('lm_bn',[2*248320],de.fp16),argmax=True)
    graphs.append(compile_graph(logits,'q36_lm_head_argmax',output,['input'],['logits','token']))

    hidden=adr.var_hbm('input',[1,1,2048],device=Qwen36FPGA)
    hidden.prefix='hbm'  # External input must not alias final reusable runtime output.
    gate=dlavm.nn.mvm_f16xi4(hidden,weight('gate_weight',[512,2048]),weight('gate_bn',[1024],de.fp16))
    up=dlavm.nn.mvm_f16xi4(hidden,weight('up_weight',[512,2048]),weight('up_bn',[1024],de.fp16))
    silu=dlavm.nn.activate(gate,weight('silu_lut',[3*512],de.fp16,1))
    product=dlavm.nn.mul(silu,up)
    down=dlavm.nn.mvm_f16xi4(product,weight('down_weight',[2048,512]),weight('down_bn',[4096],de.fp16))
    graphs.append(compile_graph(down,'q36_expert_fused',output,['input'],['output']))
    (output/'manifest_opt.json').write_text(json.dumps({'created_by':'hanjunyi','pipeline':'adr -> infer_type -> backend.build','graphs':graphs},indent=2)+'\n')
    (output/'optimized_subgraphs.h').write_text('// Created by hanjunyi\n#pragma once\n'+
        '\n'.join('#include "'+g['header']+'"' for g in graphs)+'\n')
    print('Compiled optimized scheme A LM head/FPGA expert graphs:',output)

if __name__=='__main__':main()
