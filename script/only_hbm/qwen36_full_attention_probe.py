# Created by hanjunyi
"""Compile probe for a symbolic-position NPU full-attention operator chain.

Uses the accepted adr -> infer_type -> backend.build -> get_source mainline.
This is a lowering feasibility probe only: it does not import frozen AUX/ELF/PDI,
does not touch qwen3-8b.py or old projects, and is not wired into the Demo HAL.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import dlavm
from dlavm import adr, ne
from dlavm.adr import DataEnum as de
from compiler.backend_build import compile_symbolic_graph, Qwen36FPGA

INIT_ADDR = {'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000}


def main():
    folder = ROOT / 'output_fa_probe'
    folder.mkdir(exist_ok=True)
    token = ne.Var('token', 2048)
    last_token = ne.Var('last_token', 2048)
    pew = adr.const_hbm('pew', 'pew_%02lu.bin', [4 * 128, 2048], dtype=de.fp16,
                        ports_occupied=8, device=Qwen36FPGA)
    q = adr.var_hbm('q', [16, token, 128], device=Qwen36FPGA)
    q.prefix = 'hbm'
    q_rope = dlavm.nn.rope_qwen(q, pew, last_token=last_token)
    k_cache = dlavm.nn.kcache2hbm(q_rope, cache_len=last_token)
    qk = dlavm.nn.mvm_f16xf16(q_rope, k_cache, w_trp=True)
    expression = dlavm.nn.softmax(qk)
    graph = compile_symbolic_graph(expression, 'q36_fa_symbolic', folder,
                                   ['q'], ['probs'], init_addr=INIT_ADDR,
                                   symbolic=(token, last_token))
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_fa_symbolic.h"',
             'static void q36_fa_symbolic_bind(HANDLE& device,int token,int last_token) {',
             'q36_fa_symbolic::model_run(device,token,last_token);', '}']
    (folder / 'bindings_fa_probe.h').write_text('\n'.join(lines) + '\n')
    manifest = {
        'created_by': 'hanjunyi',
        'schema': 'q36-fa-probe-v1',
        'pipeline': 'adr -> infer_type -> backend.build -> get_source',
        'status': 'PROBE_ONLY',
        'production_promoted': False,
        'symbolic_params': ['token', 'last_token'],
        'graph': graph,
        'operator_chain': ['rope_qwen', 'kcache2hbm', 'mvm_f16xf16(w_trp=True)', 'softmax'],
        'findings': [
            'backend.build accepts ne.Var for RoPE last_token and kvcache cache_len',
            'generated model_run takes (HANDLE&, int token, int last_token)',
            'storage is allocated at the symbolic upper bound (2048 tokens)',
            'compile_graph binding metadata needed symbolic shape descriptions',
        ],
        'limitations': [
            'probe shape [16, token, 128] is 8b-style head_dim128; Qwen3.6 uses head_dim256/partial RoPE64/output gate in q_proj',
            'runtime and hbm_cache addresses here collide with the current Demo layout; not exported or wired',
            'no V cache, no o_proj, no GQA repeat, no frozen AUX/ELF/PDI import',
        ],
    }
    (folder / 'manifest_fa_probe.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled symbolic full-attention probe:', folder)


if __name__ == '__main__':
    main()
