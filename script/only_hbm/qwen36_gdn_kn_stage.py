# Created by hanjunyi
"""K-narrow staged GDN graphs, aligned with engineering5's transport idea.

The arithmetic graphs are identical in shape to qwen36_gdn_stage_batch.py and
use the standard adr -> infer_type -> backend.build -> get_source pipeline.
The K-narrow optimization lives in the Demo's native DMA bridge, not in a
second model IR or handwritten CSR schedule.
"""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import dlavm
from dlavm import adr
from dlavm.adr import DataEnum as de
from compiler.backend_build import compile_graph as build_graph, Qwen36FPGA


def compile_graph(*args):
    return build_graph(*args, init_addr={'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000})


def var(name, shape):
    value = adr.var_hbm(name, shape, device=Qwen36FPGA)
    value.prefix = 'hbm'
    return value


def main():
    folder = ROOT / 'output_gdn_kn'
    folder.mkdir(exist_ok=True)
    graphs = []

    state = var('state', [1, 4096, 128])
    alpha = var('alpha', [1, 4096, 128])
    graphs.append(compile_graph(dlavm.nn.mul(state, alpha), 'q36_kn_decay', folder,
                               ['state', 'alpha'], ['decayed']))

    matrix = var('matrix', [1, 128, 128])
    vector = var('vector', [1, 1, 128])
    read = dlavm.nn.mvm_f16xf16(vector, dlavm.nn.vcache2hbm(matrix, cache_size=128,
                                                            csb_burst=True),
                                rsqrt_data=1, heads=[1, 1], csb_burst=True)
    graphs.append(compile_graph(read, 'q36_kn_read', folder,
                               ['vector', 'matrix'], ['result']))

    value = var('value', [1, 32, 128])
    prediction = var('prediction', [1, 32, 128])
    beta = var('beta', [1, 32, 128])
    graphs.append(compile_graph(dlavm.nn.mul(dlavm.nn.sub(value, prediction), beta),
                                'q36_kn_delta', folder,
                                ['value', 'prediction', 'beta'], ['delta']))

    column = var('column', [1, 128, 1])
    delta = var('delta', [1, 1, 128])
    outer = dlavm.nn.mvm_f16xf16(column, dlavm.nn.vcache2hbm(delta, cache_size=32,
                                                              csb_burst=True),
                                 rsqrt_data=1, heads=[1, 1], csb_burst=True)
    graphs.append(compile_graph(outer, 'q36_kn_outer', folder,
                               ['column', 'delta'], ['outer']))

    decayed = var('decayed', [1, 4096, 128])
    update = var('outer', [1, 4096, 128])
    graphs.append(compile_graph(dlavm.nn.add(decayed, update), 'q36_kn_update', folder,
                               ['decayed', 'outer'], ['updated']))

    conv_parts = [var('hist' + str(i), [1, 1, 8192]) for i in range(3)] + [var('raw', [1, 1, 8192])]
    taps = [adr.const_hbm('tap' + str(i), 'tap' + str(i) + '_%02lu.bin',
                          [1, 1, 8192], dtype=de.fp16, device=Qwen36FPGA) for i in range(4)]
    conv = dlavm.nn.mul(conv_parts[0], taps[0])
    for i in range(1, 4):
        conv = dlavm.nn.add(conv, dlavm.nn.mul(conv_parts[i], taps[i]))
    lut = adr.const_hbm('sigmoid', 'sigmoid_%02lu.bin', [1536], dtype=de.fp16,
                        ports_occupied=1, device=Qwen36FPGA)
    graphs.append(compile_graph(dlavm.nn.mul(conv, dlavm.nn.activate(conv, lut)),
                                'q36_kn_conv_silu', folder,
                                ['hist0', 'hist1', 'hist2', 'raw'], ['mixed']))

    lines = ['// Created by hanjunyi', '#pragma once']
    lines += ['#include "' + g['header'] + '"' for g in graphs]
    for graph in graphs:
        name = graph['name']
        lines.append('static void ' + name + '_bind(HANDLE& device,const uint64_t* inputs,'
                     'uint64_t output,const uint64_t* params=nullptr) {')
        for i, value in enumerate(graph['inputs']):
            lines.append(f'{name}::{value["symbol"]}=inputs[{i}];')
        for i, value in enumerate(graph['parameters']):
            lines.append(f'{name}::{value["symbol"]}=params[{i}];')
        lines += [f'{name}::{graph["outputs"][0]["symbol"]}=output;',
                  f'{name}::model_run(device);', '}']
    (folder / 'bindings_gdn_kn.h').write_text('\n'.join(lines) + '\n')
    manifest = {
        'created_by': 'hanjunyi',
        'schema': 'q36-gdn-kn-v1',
        'pipeline': 'adr -> infer_type -> backend.build -> get_source',
        'graphs': graphs,
        'compatibility': {'base_backend': 'c-full-stage', 'heads': 32, 'head_dim': 128,
                          'layers': 40, 'gdn_layers': 30, 'state_scale': 1024,
                          'query_scale': 16, 'state_layout': 'same as generated_c'},
        'transport': {'cold': 'full 32-port positive-zero padding and full 8 active-port control',
                      'warm_from': 1, 'active_ports': 8, 'warm_k_carrying_ports': 1,
                      'warm_skipped_range': [0x20000, 0x40000],
                      'no_aux_descriptors': True, 'no_imported_elf': True,
                      'bit_exact_engineering5_port': False},
        'memory': {'state_base': 0x0f000000, 'layer_stride': 0x42000,
                   'control': 0x0e800000, 'control_bytes_per_port': 0x44000,
                   'decay': 0x0e600000, 'outer': 0x0e620000,
                   'prediction': 0x0e640000, 'delta': 0x0e641000, 'y': 0x0e642000,
                   'dynamic_weight': 0x0ef00000, 'guard_us': 100},
        'expected_launches': {'recurrence': 196, 'full_gdn': 215},
        'production_promoted': False,
        'status': 'RESEARCH_ONLY'
    }
    (folder / 'manifest_gdn_kn.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled K-narrow staged GDN graphs:', folder)


if __name__ == '__main__':
    main()
