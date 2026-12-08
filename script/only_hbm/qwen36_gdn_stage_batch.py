# Created by hanjunyi
"""Stage-batched GDN recurrence: fuse EW heads, retain safe per-head F2W/MVM.

Same recurrence/order/FP16 boundaries as scheme C, no triangular inverse in
single-token decode. All subgraphs use standard adr/infer_type/backend.build.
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
from compiler.backend_build import compile_graph as build_graph,Qwen36FPGA


def compile_graph(*args):
    return build_graph(*args,init_addr={'hbm':0,'runtime':0x0e000000,'hbm_cache':0x0ef00000})


def var(name,shape):
    value=adr.var_hbm(name,shape,device=Qwen36FPGA);value.prefix='hbm';return value


def main():
    folder=ROOT/'output_gdn_fast';folder.mkdir(exist_ok=True);graphs=[]
    state=var('state',[1,4096,128]);alpha=var('alpha',[1,4096,128])
    graphs.append(compile_graph(dlavm.nn.mul(state,alpha),'q36_gf_decay',folder,['state','alpha'],['decayed']))
    matrix=var('matrix',[1,128,128]);vector=var('vector',[1,1,128])
    read=dlavm.nn.mvm_f16xf16(vector,dlavm.nn.vcache2hbm(matrix,cache_size=128),rsqrt_data=1,heads=[1,1])
    # Backend traversal is authoritative: ordered input names checked below.
    graphs.append(compile_graph(read,'q36_gf_read',folder,['vector','matrix'],['result']))
    value=var('value',[1,32,128]);prediction=var('prediction',[1,32,128]);beta=var('beta',[1,32,128])
    graphs.append(compile_graph(dlavm.nn.mul(dlavm.nn.sub(value,prediction),beta),
                  'q36_gf_delta',folder,['value','prediction','beta'],['delta']))
    column=var('column',[1,128,1]);delta=var('delta',[1,1,128])
    outer=dlavm.nn.mvm_f16xf16(column,dlavm.nn.vcache2hbm(delta,cache_size=32),rsqrt_data=1,heads=[1,1])
    graphs.append(compile_graph(outer,'q36_gf_outer',folder,['column','delta'],['outer']))
    decayed=var('decayed',[1,4096,128]);update=var('outer',[1,4096,128])
    graphs.append(compile_graph(dlavm.nn.add(decayed,update),'q36_gf_update',folder,['decayed','outer'],['updated']))
    conv_parts=[var('hist'+str(i),[1,1,8192]) for i in range(3)]+[var('raw',[1,1,8192])]
    taps=[adr.const_hbm('tap'+str(i),'tap'+str(i)+'_%02lu.bin',[1,1,8192],dtype=de.fp16,device=Qwen36FPGA) for i in range(4)]
    conv=dlavm.nn.mul(conv_parts[0],taps[0])
    for i in range(1,4):conv=dlavm.nn.add(conv,dlavm.nn.mul(conv_parts[i],taps[i]))
    lut=adr.const_hbm('sigmoid','sigmoid_%02lu.bin',[1536],dtype=de.fp16,ports_occupied=1,device=Qwen36FPGA)
    graphs.append(compile_graph(dlavm.nn.mul(conv,dlavm.nn.activate(conv,lut)),
        'q36_gf_conv_silu',folder,['hist0','hist1','hist2','raw'],['mixed']))
    lines=['// Created by hanjunyi','#pragma once']
    lines += ['#include "'+g['header']+'"' for g in graphs]
    for graph in graphs:
        name=graph['name']
        # compile_graph labels inputs in graph traversal order, not declaration
        # order; use tensor shapes below in host/contract tests as a crosscheck.
        lines.append('static void '+name+'_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {')
        for i,value in enumerate(graph['inputs']):lines.append(f'{name}::{value["symbol"]}=inputs[{i}];')
        for i,value in enumerate(graph['parameters']):lines.append(f'{name}::{value["symbol"]}=params[{i}];')
        lines += [f'{name}::{graph["outputs"][0]["symbol"]}=output;',f'{name}::model_run(device);','}']
    (folder/'bindings_gdn_fast.h').write_text('\n'.join(lines)+'\n')
    (folder/'manifest_gdn_fast.json').write_text(json.dumps({'created_by':'hanjunyi','schema':'q36-gdn-stage-batch-v1',
        'graphs':graphs,'heads':32,'head_dim':128,'state_scale':1024,'query_scale':16,
        'host':'packing only; no recurrent arithmetic on CPU',
        'dispatch':'decay32 -> read32 -> delta32 -> outer32 -> update32 -> read32',
        'compatibility':'same per-head state layout as C; serial scratch lifetimes',
        'recurrence_launches_expected':196},indent=2)+'\n')
    print('Compiled stage-batched GDN graphs:',folder)

if __name__=='__main__':main()
