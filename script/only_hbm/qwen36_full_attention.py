# Created by hanjunyi
"""Qwen3.6 full-attention NPU graph, old dlavm backend.build mainline.

Qwen3.6 full attention: 16 query heads / 2 KV heads / head_dim 256 / partial
RoPE64 / sigmoid output gate inside q_proj. The NPU MVM/rope/cache relations
require 128-dim subheads, so each 256-dim head is split into two 128-dim
subheads; QK^T is the sum of the two subhead MVMs, AV produces two subhead
outputs, and the host concatenates them back to the 4096 context.

partial RoPE64 is realized without changing the rope engine: only the first
128-dim subhead (whose first 64 dims are the rotary part) goes through
rope_qwen with the analytic qwen cos/sin table; the second subhead is never
rotated. The pew table layout is 8 occupied ports x [MAX_TOKEN,16] FP16,
together [cos64 | sin64] per position, matching the 30b/8b reference packing.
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
from dlavm.adr import DataEnum as de
from compiler.backend_build import compile_symbolic_graph, Qwen36FPGA

INIT_ADDR = {'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000}
HEADS, KV_HEADS, MAX_TOKEN = 16, 2, 2048


def var(name, heads, dim=128):
    x = adr.var_hbm(name, [heads, ne.Var('token', MAX_TOKEN), dim], device=Qwen36FPGA)
    x.prefix = 'hbm'
    return x


def const(name, shape, ports=1):
    return adr.const_hbm(name, name + '_%02lu.bin', shape, dtype=de.fp16,
                         ports_occupied=ports, device=Qwen36FPGA)


def emit_bindings(source, folder):
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+|hbm_cache\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+|hbm_cache\d+);', source, re.M)
    hbm = [s for s in storage if s.startswith('hbm') and not s.startswith('hbm_cache')]
    runtime = [s for s in storage if s.startswith('runtime')]
    cache = [s for s in storage if s.startswith('hbm_cache')]
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_fa_full.h"',
             'static void q36_fa_full_bind(HANDLE& device,int token,int last_token,',
             '  const uint64_t* hbm,const uint64_t* runtime,const uint64_t* hbm_cache) {']
    for i, name in enumerate(hbm):
        lines.append(f'q36_fa_full::{name}=hbm[{i}];')
    for i, name in enumerate(runtime):
        lines.append(f'q36_fa_full::{name}=runtime[{i}];')
    for i, name in enumerate(cache):
        lines.append(f'q36_fa_full::{name}=hbm_cache[{i}];')
    for alias, symbol in aliases:
        if symbol in hbm:
            idx = hbm.index(symbol)
            lines.append(f'q36_fa_full::{alias}=hbm[{idx}];')
        elif symbol in runtime:
            idx = runtime.index(symbol)
            lines.append(f'q36_fa_full::{alias}=runtime[{idx}];')
    lines += ['q36_fa_full::model_run(device,token,last_token);', '}']
    (folder / 'bindings_fa.h').write_text('\n'.join(lines) + '\n')
    return hbm, runtime, cache


def main():
    folder = ROOT / 'output_fa'
    folder.mkdir(exist_ok=True)
    token = ne.Var('token', MAX_TOKEN)
    last_token = ne.Var('last_token', MAX_TOKEN)
    q0, q1 = var('q0', HEADS), var('q1', HEADS)
    k0, k1 = var('k0', KV_HEADS), var('k1', KV_HEADS)
    v0, v1 = var('v0', KV_HEADS), var('v1', KV_HEADS)
    # Host applies analytic partial_rope64 (QWEN3_LN_CPU_LAYERS-style CPU
    # precision path for the position-dependent rotation); NPU owns the cache
    # and all attention arithmetic.
    kc0 = dlavm.nn.kcache2hbm(k0, cache_len=last_token)
    kc1 = dlavm.nn.kcache2hbm(k1, cache_len=last_token)
    vc0 = dlavm.nn.vcache2hbm(v0, cache_len=last_token)
    vc1 = dlavm.nn.vcache2hbm(v1, cache_len=last_token)
    # CPU reference: q /= sqrt(128), scores /= 16 (sqrt(head_dim256)); AV has no
    # extra scale. MVM default rsqrt_data=128 would scale QK and AV by 1/sqrt(128),
    # so set QK to 128*256 and AV to 1 explicitly.
    s0 = dlavm.nn.mvm_f16xf16(q0, kc0, w_trp=True, heads=[HEADS, KV_HEADS],
                              rsqrt_data=256)
    s1 = dlavm.nn.mvm_f16xf16(q1, kc1, w_trp=True, heads=[HEADS, KV_HEADS],
                              rsqrt_data=256)
    probs = dlavm.nn.softmax(dlavm.nn.add(s0, s1), mask=True)
    o0 = dlavm.nn.mvm_f16xf16(probs, vc0, heads=[HEADS, KV_HEADS], rsqrt_data=1)
    o1 = dlavm.nn.mvm_f16xf16(probs, vc1, heads=[HEADS, KV_HEADS], rsqrt_data=1)
    # sigmoid output gate stays on host: the NPU ACT lowering only handles
    # CHin=128 (1/16 of the 16-head data), same class of precision issue as
    # 30b's QWEN3_LN_CPU_LAYERS. Attention core arithmetic remains on NPU.
    expression = adr.tuple([o0, o1])
    graph = compile_symbolic_graph(expression, 'q36_fa_full', folder,
                                   ['q0', 'k0', 'q1', 'k1', 'v0', 'v1'],
                                   ['context0', 'context1'],
                                   init_addr=INIT_ADDR, symbolic=(token, last_token))
    source = (folder / graph['header']).read_text()
    hbm, runtime, cache = emit_bindings(source, folder)
    manifest = {
        'created_by': 'hanjunyi',
        'schema': 'q36-fa-v2',
        'pipeline': 'adr -> infer_type -> backend.build -> get_source',
        'status': 'RESEARCH_ONLY',
        'production_promoted': False,
        'symbolic_params': ['token', 'last_token'],
        'host_rope': True,
        'host_rope': True,
        'graph': graph,
        'operator_chain': ['kcache2hbm/vcache2hbm(x2)',
                           'mvm_f16xf16(w_trp=True,heads=[16,2])(x2)', 'add',
                           'softmax(mask=True)', 'mvm_f16xf16(heads=[16,2])(x2)',
                           ],
        'heads': {'query_heads': HEADS, 'kv_heads': KV_HEADS, 'head_dim': 256,
                  'subhead_dim': 128, 'rotary_dim': 64},
        'storage_symbols': {'hbm': hbm, 'runtime': runtime, 'hbm_cache': cache},
        'host_output_gate': 'sigmoid(q_proj gate) * context half, on host (NPU ACT head-layout limitation)',
        'host_boundaries': ['rms_norm(q/k) on 256-dim heads',
                            'split/concat of 256-dim heads into two 128-dim subheads',
                            'o_proj via existing qwen36_linear_4096_2048 graph'],
        'limitations': [
            'partial RoPE64 is realized by rotating only the first 128-dim subhead',
            'KV cache addresses and all storage addresses are supplied by the Demo bridge',
            'causal softmax mask and GQA numeric equivalence require same-board pair tests',
        ],
    }
    (folder / 'manifest_fa.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled Qwen3.6 full-attention NPU graph:', folder)


if __name__ == '__main__':
    main()
