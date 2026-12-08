# Created by hanjunyi
"""All-row final LN/LM head verification. No gather; per-row argmax host readback."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
import dlavm
from dlavm import adr
from dlavm.adr import DataEnum as de
from compiler.backend_build import compile_graph,Qwen36FPGA


def main():
    folder=ROOT/'output_mtp';folder.mkdir(exist_ok=True);graphs=[];lines=['// Created by hanjunyi','#pragma once']
    for tokens in range(1,10):
        for kind in ['norm','head']:
            x=adr.var_hbm('all_hidden',[1,tokens,2048],device=Qwen36FPGA);x.prefix='hbm'
            if kind=='norm':
                weight=adr.const_hbm('norm','norm_%02lu.bin',[4096],dtype=de.fp16,device=Qwen36FPGA)
                expr=dlavm.nn.rms_norm(x,weight)
            else:
                weight=adr.const_hbm('weight','lm_%02lu.bin',[248320,2048],dtype=de.int4,device=Qwen36FPGA)
                bn=adr.const_hbm('bn','bn_%02lu.bin',[496640],dtype=de.fp16,device=Qwen36FPGA)
                expr=dlavm.nn.mvm_f16xi4(x,weight,bn)  # Keep every logits row, not only R40.
            name=f'q36_mtp_{kind}_{tokens}'
            graph=compile_graph(expr,name,folder,['all_hidden'],['all_output']);graphs.append(graph)
            lines.append('#include "'+graph['header']+'"')
    lines += ['static int q36_mtp_bind(HANDLE& device,int kind,int tokens,const uint64_t* params,uint64_t input,uint64_t output) {',
              'switch(kind*10+tokens) {']
    for graph in graphs:
        name=graph['name'];kind=0 if '_norm_' in name else 1;tokens=int(name.rsplit('_',1)[1])
        lines.append(f'case {kind*10+tokens}: {{')
        for i,p in enumerate(graph['parameters']):lines.append(f'{name}::{p["symbol"]}=params[{i}];')
        lines += [f'{name}::{graph["inputs"][0]["symbol"]}=input;',
                  f'{name}::{graph["outputs"][0]["symbol"]}=output;',f'{name}::model_run(device);return 0;','}']
    lines += ['default:return -1;','}','}']
    (folder/'bindings_mtp.h').write_text('\n'.join(lines)+'\n')
    (folder/'manifest_mtp.json').write_text(json.dumps({'created_by':'hanjunyi','schema':'q36-mtp-verify-v1',
        'pipeline':'adr -> infer_type -> backend.build','graphs':graphs,'rows':list(range(1,10)),
        'layout':'[port,channel_block,token,16FP16lanes]','gather':False,'argmax':'host streaming per row; never single R40'},indent=2)+'\n')
    print('Compiled all-row MTP norm/head graphs:',folder)

if __name__=='__main__':main()
