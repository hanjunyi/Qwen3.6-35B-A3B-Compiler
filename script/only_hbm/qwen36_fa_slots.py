# Created by hanjunyi
"""30b-style per-slot NPU attention graphs with static address plans (item 4).

30b's `QGM_BIND_g_*[slot]` / `g_s_*[slot]` arrays use one generated graph per
block/slot with static hbm_cache addresses, instead of rebinding one graph's
cache symbols at runtime. This script reproduces that architecture for our ten
full-attention layers on the accepted adr -> infer_type -> backend.build ->
get_source mainline, with cache_size=2048 and symbolic token/last_token.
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

HEADS, KV_HEADS, MAX_TOKEN = 16, 2, 2048
SLOTS = 10
CACHE_BASE = 0x0fc00000
CACHE_SLOT_STRIDE = 0x20000
RUNTIME_BASE = 0x0e000000


def var(name, heads, dim=128):
    x = adr.var_hbm(name, [heads, ne.Var('token', MAX_TOKEN), dim], device=Qwen36FPGA)
    x.prefix = 'hbm'
    return x


def graph_source(name, folder):
    expression = []
    token, last = ne.Var('token', MAX_TOKEN), ne.Var('last_token', MAX_TOKEN)
    q0, q1 = var('q0', HEADS), var('q1', HEADS)
    k0, k1 = var('k0', KV_HEADS), var('k1', KV_HEADS)
    v0, v1 = var('v0', KV_HEADS), var('v1', KV_HEADS)
    kc0 = dlavm.nn.kcache2hbm(k0, cache_len=last)
    kc1 = dlavm.nn.kcache2hbm(k1, cache_len=last)
    vc0 = dlavm.nn.vcache2hbm(v0, cache_len=last)
    vc1 = dlavm.nn.vcache2hbm(v1, cache_len=last)
    s0 = dlavm.nn.mvm_f16xf16(q0, kc0, w_trp=True, heads=[HEADS, KV_HEADS], rsqrt_data=256)
    s1 = dlavm.nn.mvm_f16xf16(q1, kc1, w_trp=True, heads=[HEADS, KV_HEADS], rsqrt_data=256)
    probs = dlavm.nn.softmax(dlavm.nn.add(s0, s1), mask=True)
    o0 = dlavm.nn.mvm_f16xf16(probs, vc0, heads=[HEADS, KV_HEADS], rsqrt_data=1)
    o1 = dlavm.nn.mvm_f16xf16(probs, vc1, heads=[HEADS, KV_HEADS], rsqrt_data=1)
    return compile_symbolic_graph(adr.tuple([o0, o1]), name, folder,
                                  ['q0', 'k0', 'q1', 'k1', 'v0', 'v1'],
                                  ['context0', 'context1'],
                                  init_addr={'hbm': 0, 'runtime': RUNTIME_BASE,
                                             'hbm_cache': CACHE_BASE},
                                  symbolic=(token, last))


def slot_bind_lines(name, source):
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+|hbm_cache\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+|hbm_cache\d+);', source, re.M)
    hbm = [s for s in storage if s.startswith('hbm') and not s.startswith('hbm_cache')]
    runtime = [s for s in storage if s.startswith('runtime')]
    cache = [s for s in storage if s.startswith('hbm_cache')]
    lines = []
    for i, symbol in enumerate(hbm):
        lines.append(f'{name}::{symbol}=hbm[{i}];')
    for i, symbol in enumerate(runtime):
        lines.append(f'{name}::{symbol}=runtime[{i}];')
    for i, symbol in enumerate(cache):
        lines.append(f'{name}::{symbol}={hex(CACHE_BASE)}+slot*{hex(CACHE_SLOT_STRIDE)}+{i}*0x8000;')
    for alias, symbol in aliases:
        if symbol in hbm:
            lines.append(f'{name}::{alias}=hbm[{hbm.index(symbol)}];')
        elif symbol in runtime:
            lines.append(f'{name}::{alias}=runtime[{runtime.index(symbol)}];')
    return lines


def main():
    folder = ROOT / 'output_fa_slots'
    folder.mkdir(exist_ok=True)
    graphs, cases = [], []
    for slot in range(SLOTS):
        name = f'q36_fa_slot{slot:02d}'
        graph = graph_source(name, folder)
        graphs.append(graph)
        source = (folder / graph['header']).read_text()
        cases.append((name, slot_bind_lines(name, source)))
    lines = ['// Created by hanjunyi', '#pragma once']
    lines += [f'#include "{g["name"]}.h"' for g in graphs]
    lines += ['static void q36_fa_slot_bind(HANDLE& device,int slot,int token,int last_token,',
              '  const uint64_t* hbm,const uint64_t* runtime) {', 'switch(slot) {']
    for name, body in cases:
        lines.append(f'case {int(name[-2:])}: {{')
        lines += ['  ' + line for line in body]
        lines += [f'  {name}::model_run(device,token,last_token);', '  break;', '}']
    lines += ['default: throw std::runtime_error("Unknown full-attention slot");', '}', '}']
    (folder / 'bindings_fa_slots.h').write_text('\n'.join(lines) + '\n')
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-fa-slots-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'architecture': '30b-style per-slot generated graphs with static cache address plans',
                'slots': SLOTS, 'cache_base': CACHE_BASE, 'cache_slot_stride': CACHE_SLOT_STRIDE,
                'cache_size': MAX_TOKEN, 'graphs': graphs}
    (folder / 'manifest_fa_slots.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled', SLOTS, 'per-slot full-attention graphs:', folder)


if __name__ == '__main__':
    main()
