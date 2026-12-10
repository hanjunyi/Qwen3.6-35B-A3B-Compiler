# Created by hanjunyi
"""Host-managed cumulative KV cache attention graph (audit item 4 candidate).

Same accepted adr -> infer_type -> backend.build -> get_source mainline. Unlike
q36_fa_full, there are no generated kcache2hbm/vcache2hbm steps: the four
cumulative cache tensors are graph inputs (weights of the QK/AV MVMs) whose
addresses and contents are owned by the Demo host. This is the 30b-style
per-position address-plan analogue expressible inside a CSR-only graph:
cache_len = token + last_token is symbolic, the causal softmax still uses
last_token, and MVM weight strides come from the OHBM lowering.
"""
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import dlavm
from dlavm import adr, ne
from compiler.backend_build import compile_symbolic_graph, Qwen36FPGA

INIT_ADDR = {'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000}
MAX_TOKEN, HEADS, KV_HEADS = 2048, 16, 2


def var(name, shape):
    x = adr.var_hbm(name, shape, device=Qwen36FPGA)
    x.prefix = 'hbm'
    return x


def emit_bindings(source, folder):
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+|hbm_cache\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+|hbm_cache\d+);', source, re.M)
    hbm = [s for s in storage if s.startswith('hbm') and not s.startswith('hbm_cache')]
    runtime = [s for s in storage if s.startswith('runtime')]
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_fa_cumulative.h"',
             'static void q36_fa_cumulative_bind(HANDLE& device,int token,int last_token,',
             '  const uint64_t* hbm,const uint64_t* runtime) {']
    for i, name in enumerate(hbm):
        lines.append(f'q36_fa_cumulative::{name}=hbm[{i}];')
    for i, name in enumerate(runtime):
        lines.append(f'q36_fa_cumulative::{name}=runtime[{i}];')
    for alias, symbol in aliases:
        if symbol in hbm:
            lines.append(f'q36_fa_cumulative::{alias}=hbm[{hbm.index(symbol)}];')
        elif symbol in runtime:
            lines.append(f'q36_fa_cumulative::{alias}=runtime[{runtime.index(symbol)}];')
    lines += ['q36_fa_cumulative::model_run(device,token,last_token);', '}']
    (folder / 'bindings_fa_cumulative.h').write_text('\n'.join(lines) + '\n')
    return hbm, runtime


def main():
    folder = ROOT / 'output_fa_cumulative'
    folder.mkdir(exist_ok=True)
    token, last_token = ne.Var('token', MAX_TOKEN), ne.Var('last_token', MAX_TOKEN)
    q0, q1 = var('q0', [HEADS, token, 128]), var('q1', [HEADS, token, 128])
    caches = [var(name, [KV_HEADS, token + last_token, 128])
              for name in ('kc0', 'kc1', 'vc0', 'vc1')]
    s0 = dlavm.nn.mvm_f16xf16(q0, caches[0], w_trp=True, heads=[HEADS, KV_HEADS], rsqrt_data=256)
    s1 = dlavm.nn.mvm_f16xf16(q1, caches[1], w_trp=True, heads=[HEADS, KV_HEADS], rsqrt_data=256)
    probs = dlavm.nn.softmax(dlavm.nn.add(s0, s1), mask=True)
    o0 = dlavm.nn.mvm_f16xf16(probs, caches[2], heads=[HEADS, KV_HEADS], rsqrt_data=1)
    o1 = dlavm.nn.mvm_f16xf16(probs, caches[3], heads=[HEADS, KV_HEADS], rsqrt_data=1)
    graph = compile_symbolic_graph(adr.tuple([o0, o1]), 'q36_fa_cumulative', folder,
                                   ['q0', 'q1', 'kc0', 'kc1', 'vc0', 'vc1'],
                                   ['context0', 'context1'],
                                   init_addr=INIT_ADDR, symbolic=(token, last_token))
    hbm, runtime = emit_bindings((folder / graph['header']).read_text(), folder)
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-fa-cumulative-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'graph': graph, 'symbolic_params': ['token', 'last_token'],
                'operator_chain': ['mvm_f16xf16(w_trp=True)(x2)', 'add',
                                   'softmax(mask=True)', 'mvm_f16xf16(x2)'],
                'heads': {'query_heads': HEADS, 'kv_heads': KV_HEADS, 'head_dim': 256,
                          'subhead_dim': 128, 'max_token': MAX_TOKEN},
                'storage_symbols': {'hbm': hbm, 'runtime': runtime},
                'cache': {'host_managed': True, 'planes': 4, 'shape': [KV_HEADS, MAX_TOKEN, 128],
                          'layout': 'OHBM mvm_f16xf16 weight strides (WT_HEAD_STRIDE=16384, 128 B/port/dim)'},
                'limitations': ['no generated cache write steps; host owns cumulative cache planes',
                                'all storage addresses supplied by the Demo bridge',
                                'requires same-board bit-exactness before any default change']}
    (folder / 'manifest_fa_cumulative.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled host-managed cumulative attention graph:', folder)


if __name__ == '__main__':
    main()
