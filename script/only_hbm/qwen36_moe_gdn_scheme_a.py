# Created by hanjunyi
"""Qwen3.6 scheme A: ordinary dlavm graphs compiled by infer_type/backend.build.

CPU boundaries split the model into NPU subgraphs; they are NOT a second IR.
Run: python3 script/only_hbm/qwen36_moe_gdn_scheme_a.py
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import dlavm
from dlavm import adr
from dlavm.adr import DataEnum as de
from compiler.backend_build import Qwen36FPGA, compile_graph
from compiler.project import check_output_path
from compiler.runtime_bindings import emit_bindings


def projection(hidden, name, chin, chout):
    weight = adr.const_hbm(name + '_weight', name + '_weight_%02lu.bin',
                           [chout, chin], device=Qwen36FPGA)
    bn = adr.const_hbm(name + '_bn', name + '_bn_%02lu.bin',
                       [2 * chout], dtype=de.fp16, device=Qwen36FPGA)
    return dlavm.nn.mvm_f16xi4(hidden, weight, bn)


def qwen36_gdn_projection(hidden):
    # CPU boundary after these four projections: conv4, L2Norm, gates,
    # FP32 recurrent state, direct-weight gated RMSNorm. Out projection next.
    qkv = projection(hidden, 'qkv', 2048, 8192)
    z = projection(hidden, 'z', 2048, 4096)
    a = projection(hidden, 'a', 2048, 32)
    b = projection(hidden, 'b', 2048, 32)
    return adr.tuple([qkv, z, a, b])


def qwen36_full_attention_projection(hidden):
    # CPU boundary: per-head Q/gate split, Q/K norm, partial RoPE64,
    # true KV cache, softmax(QK^T/sqrt(256))V and sigmoid output gate.
    q = projection(hidden, 'q', 2048, 8192)
    k = projection(hidden, 'k', 2048, 512)
    v = projection(hidden, 'v', 2048, 512)
    return adr.tuple([q, k, v])


def qwen36_moe_gate_up(hidden):
    # Same subgraph for each actual routed expert and the shared expert.
    # CPU performs SiLU(gate)*up; down is compiled as the next subgraph.
    gate = projection(hidden, 'gate', 2048, 512)
    up = projection(hidden, 'up', 2048, 512)
    return adr.tuple([gate, up])


def qwen36_linear(hidden, chin, chout):
    return projection(hidden, 'linear', chin, chout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/qwen36_config.json'))
    parser.add_argument('--output', default=str(ROOT / 'output'))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())['text_config']
    required = dict(hidden_size=2048,num_hidden_layers=40,num_experts=256,num_experts_per_tok=8,
                    linear_num_key_heads=16,linear_num_value_heads=32,head_dim=256,
                    moe_intermediate_size=512,shared_expert_intermediate_size=512,vocab_size=248320)
    for key,value in required.items():
        if config.get(key) != value:
            raise ValueError(f'Unsupported model {key}={config.get(key)}')
    output = check_output_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    graphs = []
    def build(name, chin, function, outputs):
        hidden = adr.var_hbm('input', [1, 1, chin], device=Qwen36FPGA)
        graphs.append(compile_graph(function(hidden), name, output, ['input'], outputs))

    build('qwen36_gdn_projection', 2048, qwen36_gdn_projection, ['qkv','z','a','b'])
    build('qwen36_full_attention_projection',2048,qwen36_full_attention_projection,['q','k','v'])
    build('qwen36_moe_gate_up',2048,qwen36_moe_gate_up,['gate','up'])
    # Output projection, router, down projection, LM-head tiles and diagnostics.
    dimensions = [(128,512),(512,512),(2048,32),(2048,256),(2048,512),
                  (512,2048),(2048,8192),(2048,4096),(4096,2048),(2048,1024)]
    for chin,chout in dimensions:
        build(f'qwen36_linear_{chin}_{chout}',chin,
              lambda h,i=chin,o=chout:qwen36_linear(h,i,o),['output'])
    manifest = dict(created_by='hanjunyi',schema='qwen36-dlavm-backend-v1',scheme='A',config=config,
                    pipeline='adr graph -> transform.infer_type -> backend.build -> get_source',
                    ports=32,port_stride=1<<28,subgraphs=graphs,
                    cpu_boundaries=['ordinary RMSNorm','GDN conv/gates/FP32 state/gated norm',
                                    'full attention norm/RoPE/KV/softmax/output gate','MoE route/SiLU/merge'],
                    unsupported=['vision','MTP','batch>1','schemeB'],
                    weight_cache=dict(base=0x00100000,limit=0x0d000000))
    (output/'model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    includes='\n'.join('#include "'+g['header']+'"' for g in graphs)
    (output/'qwen36_scheme_a.h').write_text('// Created by hanjunyi\n#pragma once\n'+includes+'\n')
    emit_bindings(graphs, output)
    print(f'backend.build compiled {len(graphs)} real NPU subgraphs into {output}')


if __name__ == '__main__':
    main()
