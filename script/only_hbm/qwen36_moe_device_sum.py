# Created by hanjunyi
"""Old MoE device accumulation primitive; FP16 addition is approximate vs host.

Runtime chooses rank order and rebinds explicit external boundaries. Compiler
remains adr -> infer_type -> backend.build, no callback interpreter/custom CSR.
"""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
import dlavm
from dlavm import adr
from compiler.backend_build import compile_graph,Qwen36FPGA


def main():
    folder=ROOT/'output_moe';folder.mkdir(exist_ok=True)
    left=adr.var_hbm('left',[1,1,2048],device=Qwen36FPGA);left.prefix='hbm'
    right=adr.var_hbm('right',[1,1,2048],device=Qwen36FPGA);right.prefix='hbm'
    graph=compile_graph(dlavm.nn.add(left,right),'q36_moe_add',folder,['left','right'],['sum'])
    lines=['// Created by hanjunyi','#pragma once','#include "q36_moe_add.h"',
           'static void q36_moe_add_bind(HANDLE& device,uint64_t left,uint64_t right,uint64_t output) {']
    for x,value in zip(graph['inputs'],['left','right']):lines.append(f'q36_moe_add::{x["symbol"]}={value};')
    lines += [f'q36_moe_add::{graph["outputs"][0]["symbol"]}=output;',
              'q36_moe_add::model_run(device);','}']
    (folder/'bindings_moe.h').write_text('\n'.join(lines)+'\n')
    (folder/'manifest_moe.json').write_text(json.dumps({'created_by':'hanjunyi','schema':'q36-moe-device-v1',
        'pipeline':'adr -> infer_type -> backend.build','graphs':[graph],
        'arithmetic':'FP16 weighted down and rank-ordered FP16 sum, not host FP32 exact',
        'bn_table':{'base':0x0d200000,'record_bytes_per_port':256,'max_fp16_bits':0x3c00},
        'sum_buffers':[0x0ed00000,0x0ed01000]},indent=2)+'\n')
    print('Compiled optional MoE device sum:',folder)

if __name__=='__main__':main()
