# Created by hanjunyi
"""Multi-head dynamic FP16 read graph plus F2W layout probes.

One generated graph converts all32 head state matrices with one F2W start and
then runs the existing per-head MVM loop inside a single model_run. Outer
product remains per-head because its multi-head form would emit more starts.
All graphs use adr -> infer_type -> backend.build -> get_source.
"""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import dlavm
from dlavm import adr
from compiler.backend_build import compile_graph as build_graph, Qwen36FPGA


def compile_graph(*args):
    return build_graph(*args, init_addr={'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000})


def var(name, shape):
    value = adr.var_hbm(name, shape, device=Qwen36FPGA)
    value.prefix = 'hbm'
    return value


def main():
    folder = ROOT / 'output_gdn_km'
    folder.mkdir(exist_ok=True)
    vector = var('vector', [32, 1, 128])
    state = var('state', [32, 128, 128])
    expression = dlavm.nn.mvm_f16xf16(vector, dlavm.nn.vcache2hbm(state, cache_size=128),
                                      rsqrt_data=1, heads=[32, 1])
    read_graph = compile_graph(expression, 'q36_km_read', folder,
                              ['vector', 'state'], ['result'])
    probe_graphs = []
    for name, split in [('q36_kmf_unsplit', False), ('q36_kmf_split', True)]:
        probe_state = var('state', [32, 128, 128])
        probe_expr = dlavm.nn.vcache2hbm(probe_state, cache_size=128, split_heads=split)
        probe_graphs.append(compile_graph(probe_expr, name, folder, ['state'], ['weight']))
    graphs = [read_graph] + probe_graphs

    lines = ['// Created by hanjunyi', '#pragma once']
    lines += ['#include "' + g['header'] + '"' for g in graphs]
    lines.append('static void q36_km_read_bind(HANDLE& device,const uint64_t* inputs,'
                 'uint64_t output,const uint64_t* params=nullptr) {')
    for index, value in enumerate(read_graph['inputs']):
        lines.append(f'q36_km_read::{value["symbol"]}=inputs[{index}];')
    for index, value in enumerate(read_graph['parameters']):
        lines.append(f'q36_km_read::{value["symbol"]}=params[{index}];')
    lines += [f'q36_km_read::{read_graph["outputs"][0]["symbol"]}=output;',
              'q36_km_read::model_run(device);', '}']
    lines += ['static void q36_kmf_unsplit_bind(HANDLE& device,uint64_t input,uint64_t output) {',
              'q36_kmf_unsplit::hbm0=input;q36_kmf_unsplit::hbm_cache0=output;'
              'q36_kmf_unsplit::model_run(device);', '}',
              'static void q36_kmf_split_bind(HANDLE& device,uint64_t input,uint64_t output) {',
              'q36_kmf_split::hbm0=input;q36_kmf_split::hbm_cache0=output;'
              'q36_kmf_split::model_run(device);', '}']
    (folder / 'bindings_gdn_km.h').write_text('\n'.join(lines) + '\n')
    manifest = {
        'created_by': 'hanjunyi',
        'schema': 'q36-gdn-km-v2',
        'pipeline': 'adr -> infer_type -> backend.build -> get_source',
        'graphs': graphs,
        'heads': 32,
        'head_dim': 128,
        'dispatch': 'one F2W start for32 heads plus32 MVM starts per read graph',
        'expected_read_starts': 33,
        'f2w_probes': {'unsplit': 'q36_kmf_unsplit', 'split': 'q36_kmf_split'},
        'outer': 'kept per-head; multi-head outer would emit128 MVM starts',
        'compatibility': 'K-narrow control/state layout; experimental, no silent fallback',
        'production_promoted': False,
        'status': 'RESEARCH_ONLY'
    }
    (folder / 'manifest_gdn_km.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled multi-head GDN read graph and F2W probes:', folder)


if __name__ == '__main__':
    main()
