# Created by hanjunyi
"""NPU graph for the last MoE-side host arithmetic boundary (audit item 5).

hidden + routed + shared * sigmoid(scalar), including the 16-segment sigmoid
ACT and the residual adds, in one generated backend.build graph. Same accepted
adr -> infer_type -> backend.build -> get_source mainline; generated header owns
load_params, CSR steps and model_run. No old-project edits.
"""
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import dlavm
from dlavm import adr
from dlavm.adr import DataEnum as de
from compiler.backend_build import compile_graph, Qwen36FPGA

INIT_ADDR = {'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000}


def main():
    folder = ROOT / 'output_moe_merge'
    folder.mkdir(exist_ok=True)
    def var(name):
        x = adr.var_hbm(name, [1, 1, 2048], device=Qwen36FPGA)
        x.prefix = 'hbm'
        return x
    hidden, routed, shared, scalar = (var(n) for n in ('hidden', 'routed', 'shared', 'scalar'))
    sigmoid = adr.const_hbm('sigmoid', 'sigmoid_%02lu.bin', [1536], dtype=de.fp16,
                            ports_occupied=1, device=Qwen36FPGA)
    expression = dlavm.nn.add(dlavm.nn.add(hidden, routed),
                              dlavm.nn.mul(shared, dlavm.nn.activate(scalar, sigmoid)))
    graph = compile_graph(expression, 'q36_moe_merge', folder,
                          ['hidden', 'routed', 'shared', 'scalar'], ['output'],
                          init_addr=INIT_ADDR)
    source = (folder / graph['header']).read_text()
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+);', source, re.M)
    hbm = [s for s in storage if s.startswith('hbm')]
    runtime = [s for s in storage if s.startswith('runtime')]
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_moe_merge.h"',
             'static void q36_moe_merge_bind(HANDLE& device,const uint64_t* inputs,',
             '  const uint64_t* params,const uint64_t* outputs) {']
    for i, name in enumerate(hbm):
        lines.append(f'q36_moe_merge::{name}=' + (f'params[{i-len(graph["inputs"])}];' if i >= len(graph['inputs']) else f'inputs[{i}];'))
    scratch = len(graph['parameters'])
    for name in runtime:
        if name == graph['outputs'][0]['symbol']:
            lines.append(f'q36_moe_merge::{name}=outputs[0];')
        else:
            lines.append(f'q36_moe_merge::{name}=params[{scratch}];')
            scratch += 1
    for alias, symbol in aliases:
        if symbol in hbm:
            idx = hbm.index(symbol)
            lines.append(f'q36_moe_merge::{alias}=' + (f'params[{idx-len(graph["inputs"])}];' if idx >= len(graph['inputs']) else f'inputs[{idx}];'))
        elif symbol in runtime:
            lines.append(f'q36_moe_merge::{alias}=' + ('outputs[0];' if symbol == graph['outputs'][0]['symbol'] else f'params[{runtime.index(symbol)+len(graph["parameters"])}];'))
    lines += ['q36_moe_merge::model_run(device);', '}']
    (folder / 'bindings_moe_merge.h').write_text('\n'.join(lines) + '\n')
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-moe-merge-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'graph': graph,
                'operator_chain': ['elementwise add', 'activate(sigmoid)',
                                   'elementwise mul', 'elementwise add'],
                'heads': {'channels': 2048, 'sigmoid_table_bytes': 128},
                'storage_symbols': {'hbm': hbm, 'runtime': runtime},
                'limitations': ['sigmoid is the 16-segment ACT table, not FP32 sigmoid',
                                'scalar input is a host broadcast of one value to 2048 channels',
                                'all storage addresses supplied by the Demo bridge']}
    (folder / 'manifest_moe_merge.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled MoE merge NPU graph:', folder)


if __name__ == '__main__':
    main()
