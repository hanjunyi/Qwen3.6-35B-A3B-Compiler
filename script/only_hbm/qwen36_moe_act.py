# Created by hanjunyi
"""NPU ACT/MUL graph for the MoE gate/up boundary (30b default chain analogue).

30b's `ops->act`/`ops->elem_mul` generated steps compute SiLU(gate)*up on the
device; ACT_CPU/MUL_CPU are commented-out debug switches. This script generates
the equivalent real backend.build graph for our 512-wide expert intermediate:
activate(silu) -> mul(gate, act) -> mul(act_gate, up), 16 items of 512 channels
per invocation (8192 channels). Generated header owns load_params/CSR/model_run.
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
CHANNELS, ITEMS = 8192, 16


def main():
    folder = ROOT / 'output_moe_act'
    folder.mkdir(exist_ok=True)
    def var(name):
        x = adr.var_hbm(name, [1, 1, CHANNELS], device=Qwen36FPGA)
        x.prefix = 'hbm'
        return x
    gate, up = var('gate'), var('up')
    lut = adr.const_hbm('silu', 'silu_%02lu.bin', [1536], dtype=de.fp16,
                        ports_occupied=1, device=Qwen36FPGA)
    expression = dlavm.nn.mul(dlavm.nn.mul(gate, dlavm.nn.activate(gate, lut)), up)
    graph = compile_graph(expression, 'q36_moe_act_mul', folder, ['gate', 'up'],
                          ['product'], init_addr=INIT_ADDR)
    source = (folder / graph['header']).read_text()
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+);', source, re.M)
    hbm = [x for x in storage if x.startswith('hbm')]
    runtime = [x for x in storage if x.startswith('runtime')]
    inputs = {item['symbol']: f'inputs[{i}]' for i, item in enumerate(graph['inputs'])}
    params = {item['symbol']: f'params[{i}]' for i, item in enumerate(graph['parameters'])}
    outputs = {item['symbol']: f'outputs[{i}]' for i, item in enumerate(graph['outputs'])}
    binding = {**inputs, **params, **outputs}
    # Internal scratch storages follow the constants in the params array.
    extra = len(graph['parameters'])
    for symbol in runtime:
        if symbol not in binding:
            binding[symbol] = f'params[{extra}]'
            extra += 1
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_moe_act_mul.h"',
             'static void q36_moe_act_mul_bind(HANDLE& device,const uint64_t* inputs,',
             '  const uint64_t* params,const uint64_t* outputs) {']
    for symbol, expression in binding.items():
        lines.append(f'q36_moe_act_mul::{symbol}={expression};')
    for alias, symbol in aliases:
        if symbol in binding:
            lines.append(f'q36_moe_act_mul::{alias}={binding[symbol]};')
    lines += ['q36_moe_act_mul::model_run(device);', '}']
    (folder / 'bindings_moe_act.h').write_text('\n'.join(lines) + '\n')
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-moe-act-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'graph': graph, 'channels': CHANNELS, 'items_per_call': ITEMS,
                'operator_chain': ['activate(silu)', 'elementwise mul', 'elementwise mul'],
                'limitations': ['16-segment ACT table approximates FP32 SiLU (30b ops->act analogue)',
                                'all storage addresses supplied by the Demo bridge',
                                'not bit-exact with the CPU silu(gate)*up path']}
    (folder / 'manifest_moe_act.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled MoE NPU ACT/MUL graph:', folder)


if __name__ == '__main__':
    main()
