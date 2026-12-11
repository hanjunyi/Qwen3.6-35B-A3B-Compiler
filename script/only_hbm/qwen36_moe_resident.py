# Created by hanjunyi
"""30b-style resident MoE expert chain: one generated header, continuous CSR.

Unlike the current Demo path (one backend.build graph -> q36_receive_feature ->
Python norm/activation/residual -> upload next graph), this graph executes
gate/up MVM -> SiLU ACT -> elementwise mul -> binary-scale EW -> down MVM in a
single model_run; all intermediates stay in device HBM/runtime storage whose
addresses are declared inside the generated .h, exactly like the 30b headers'
mvm_f16xi4_step_* / activate_step_* / elementwise_step_* chains. The Demo
native bridge only uploads the input and reads back the final result once.

Binary input scaling (FPGALinear._scaled) is preserved with device BN gain /
scale planes carrying exact powers of two, so no FP32 host arithmetic is needed
between steps. Accepted mainline: adr -> infer_type -> backend.build -> get_source.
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
    folder = ROOT / 'output_moe_resident'
    folder.mkdir(exist_ok=True)
    def var(name, shape):
        x = adr.var_hbm(name, shape, device=Qwen36FPGA)
        x.prefix = 'hbm'
        return x
    def const(name, shape, dtype=de.int4, ports=None):
        return adr.const_hbm(name, name + '_%02lu.bin', shape, dtype=dtype,
                             ports_occupied=ports, device=Qwen36FPGA)
    x = var('x', [1, 1, 2048])
    gate_w = const('gate_w', [512, 2048])
    gate_bn = const('gate_bn', [512], de.fp16)
    lut = const('silu_lut', [1536], de.fp16, 1)
    up_w = const('up_w', [512, 2048])
    up_bn = const('up_bn', [512], de.fp16)
    scale = const('scale', [1, 1, 512], de.fp16)
    down_w = const('down_w', [2048, 512])
    down_bn = const('down_bn', [2048], de.fp16)
    gate = dlavm.nn.mvm_f16xi4(x, gate_w, gate_bn)
    up = dlavm.nn.mvm_f16xi4(x, up_w, up_bn)
    product = dlavm.nn.mul(dlavm.nn.mul(gate, dlavm.nn.activate(gate, lut)), up)
    expression = dlavm.nn.mvm_f16xi4(dlavm.nn.mul(product, scale), down_w, down_bn)
    graph = compile_graph(expression, 'q36_moe_resident', folder, ['x'], ['out'],
                          init_addr=INIT_ADDR)
    source = (folder / graph['header']).read_text()
    storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+) = 0x', source, re.M)
    aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+);', source, re.M)
    hbm = [s for s in storage if s.startswith('hbm')]
    runtime = [s for s in storage if s.startswith('runtime')]
    inputs = {item['symbol']: f'inputs[{i}]' for i, item in enumerate(graph['inputs'])}
    params = {item['symbol']: f'params[{i}]' for i, item in enumerate(graph['parameters'])}
    outputs = {item['symbol']: f'outputs[{i}]' for i, item in enumerate(graph['outputs'])}
    binding = {**inputs, **params, **outputs}
    # Internal runtime scratch storages follow the constants in the params array.
    extra = len(graph['parameters'])
    for symbol in runtime:
        if symbol not in binding:
            binding[symbol] = f'params[{extra}]'
            extra += 1
    lines = ['// Created by hanjunyi', '#pragma once', '#include "q36_moe_resident.h"',
             'static void q36_moe_resident_bind(HANDLE& device,const uint64_t* inputs,',
             '  const uint64_t* params,const uint64_t* outputs) {']
    for symbol, expression in binding.items():
        lines.append(f'q36_moe_resident::{symbol}={expression};')
    for alias, symbol in aliases:
        if symbol in binding:
            lines.append(f'q36_moe_resident::{alias}={binding[symbol]};')
    lines += ['q36_moe_resident::model_run(device);', '}']
    (folder / 'bindings_moe_resident.h').write_text('\n'.join(lines) + '\n')
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-moe-resident-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'graph': graph, 'steps': 7,
                'operator_chain': ['mvm_f16xi4(gate)', 'activate(silu)', 'elementwise mul',
                                   'mvm_f16xi4(up)', 'elementwise mul(act,up)',
                                   'elementwise mul(binary scale)', 'mvm_f16xi4(down)'],
                'parameter_layout': ['gate_w', 'gate_bn', 'silu_lut', 'up_w', 'up_bn',
                                    'scale', 'down_w', 'down_bn'],
                'scratch_params': extra - len(graph['parameters']),
                'limitations': ['16-segment ACT table approximates FP32 SiLU (30b ops->act analogue)',
                                'one expert chain per model_run; item loop is in the Demo native bridge',
                                'all storage addresses supplied by the Demo bridge']}
    (folder / 'manifest_moe_resident.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled resident MoE expert chain:', folder)


if __name__ == '__main__':
    main()
