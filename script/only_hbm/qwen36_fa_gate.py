# Created by hanjunyi
"""Generated gate/scale graph for the 30b-style resident full-attention chain.

The FA core graph (q36_fa_full, 10 CSR steps) writes two 2048-channel outputs;
this header owns the following sigmoid-ACT + elementwise gate mul + binary scale
EW (3 CSR steps), so all of it stays in HBM before the o_proj MVM. Together with
the existing generated headers it forms one continuous register-configuration
chain dispatched by a single Demo native entry.

Accepted mainline: adr -> infer_type -> backend.build -> get_source.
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
    folder = ROOT / 'output_fa_gate'
    folder.mkdir(exist_ok=True)
    def var(name):
        x = adr.var_hbm(name, [1, 1, 4096], device=Qwen36FPGA)
        x.prefix = 'hbm'
        return x
    def const(name, shape, ports=1):
        return adr.const_hbm(name, name + '_%02lu.bin', shape, dtype=de.fp16,
                             ports_occupied=ports, device=Qwen36FPGA)
    ctx, gate = var('ctx'), var('gate')
    lut = const('sigmoid_lut', [1536])
    scale = const('scale', [1, 1, 4096])
    expression = dlavm.nn.mul(dlavm.nn.mul(ctx, dlavm.nn.activate(gate, lut)), scale)
    graph = compile_graph(expression, 'q36_fa_gate', folder, ['ctx', 'gate'], ['out'],
                          init_addr=INIT_ADDR)
    source = (folder / graph['header']).read_text()
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+);', source, re.M)
    inputs = {item['symbol']: f'inputs[{i}]' for i, item in enumerate(graph['inputs'])}
    params = {item['symbol']: f'params[{i}]' for i, item in enumerate(graph['parameters'])}
    outputs = {item['symbol']: f'outputs[{i}]' for i, item in enumerate(graph['outputs'])}
    binding = {**inputs, **params, **outputs}
    extra = len(graph['parameters'])
    for symbol in storage:
        if symbol.startswith('runtime') and symbol not in binding:
            binding[symbol] = f'params[{extra}]'
            extra += 1
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_fa_gate.h"',
             'static void q36_fa_gate_bind(HANDLE& device,const uint64_t* inputs,',
             '  const uint64_t* params,const uint64_t* outputs) {']
    for symbol, expression in binding.items():
        lines.append(f'q36_fa_gate::{symbol}={expression};')
    for alias, symbol in aliases:
        if symbol in binding:
            lines.append(f'q36_fa_gate::{alias}={binding[symbol]};')
    lines += ['q36_fa_gate::model_run(device);', '}']
    (folder / 'bindings_fa_gate.h').write_text('\n'.join(lines) + '\n')
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-fa-gate-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'graph': graph, 'steps': 3,
                'operator_chain': ['activate(sigmoid)', 'elementwise mul(ctx, act)',
                                   'elementwise mul(binary scale)'],
                'parameter_layout': ['sigmoid_lut', 'scale'],
                'limitations': ['ctx must be two consecutive 2048-channel FA outputs (compact runtime3/4 binding)',
                                'sigmoid ACT uses the optimal 16-segment table for greedy output identity',
                                'all storage addresses supplied by the Demo bridge']}
    (folder / 'manifest_fa_gate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled FA gate/scale graph:', folder)


if __name__ == '__main__':
    main()
