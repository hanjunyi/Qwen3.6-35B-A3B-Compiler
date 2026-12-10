# Created by hanjunyi
"""NPU offload graphs for the three remaining host arithmetic boundaries of the
Qwen3.6 full-attention mixer (section 3 of GDN_NPU_OFFLOAD_AUDIT).

Uses the accepted old dlavm mainline adr -> infer_type -> backend.build ->
get_source; generated headers own load_params, CSR steps and model_run. No
LayerGraph/JSON callback, no handwritten CSR model graph, no old-project edits.

Graphs:
  q36_fa_qnorm  : nn.rms_norm([1,16,512], gain[1024], logical_channels=256)
  q36_fa_knorm  : nn.rms_norm([1,2,512],  gain[1024], logical_channels=256)
      The 256-dim Q/K heads are zero-padded to the 512-wide physical norm row;
      logical_channels=256 keeps the reduction coefficient exact. This is the
      same 512-wide padded norm primitive as q36_c_l2norm, which the C-family
      already runs on this board.
  q36_fa_rope_q / q36_fa_rope_k : nn.rope_qwen on the first 128-dim subhead.
      Host permutes [0..31] and [32..63] into qwen pairs (i,i+64); the analytic
      [cos64|sin64] pew table selects last_token. The second 128-dim subhead is
      never rotated (Qwen3.6 partial RoPE64).
  q36_fa_gate_mul : nn.mul(context[1,1,8192], nn.activate(gate[8192], sigmoid))
      Both 16x256 tensors are packed into 16x512 rows so the NPU ACT engine gets
      its validated 8192-channel layout; output is the gated 16x256 context.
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
from compiler.backend_build import compile_graph, Qwen36FPGA

INIT_ADDR = {'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000}
MAX_TOKEN = 2048
QUERY_HEADS, KV_HEADS = 16, 2
NORM_ROWS = {'q': QUERY_HEADS, 'k': KV_HEADS}


def var(name, shape):
    x = adr.var_hbm(name, shape, device=Qwen36FPGA)
    x.prefix = 'hbm'
    return x


def const(name, shape, ports=1):
    return adr.const_hbm(name, name + '_%02lu.bin', shape, dtype=de.fp16,
                         ports_occupied=ports, device=Qwen36FPGA)


def emit_bindings(folder, graphs):
    """Generated-symbol bindings in the same style as bindings_c.h."""
    lines = ['// Created by hanjunyi', '#pragma once']
    lines += [f'#include "{g["name"]}.h"' for g in graphs]
    for g in graphs:
        name = g['name']
        src = (folder / g['header']).read_text()
        aliases = re.findall(r'^uint64_t (\w+) = (hbm\d+|runtime\d+|hbm_cache\d+);', src, re.M)
        rope = 'last_token' in g['symbolic'] if 'symbolic' in g else False
        signature = (f'static void {name}_bind(HANDLE& device,'
                     + ('int last_token,' if rope else '')
                     + 'const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {')
        lines.append(signature)
        binding = {}
        for i, item in enumerate(g['inputs']):
            binding[item['symbol']] = f'inputs[{i}]'
        for i, item in enumerate(g['parameters']):
            binding[item['symbol']] = f'params[{i}]'
        for i, item in enumerate(g['outputs']):
            binding[item['symbol']] = f'outputs[{i}]'
        for alias, symbol in aliases:
            if symbol in binding:
                binding[alias] = binding[symbol]
        # Internal scratch storages (e.g. the ACT output in runtime0) are not
        # graph boundaries; bind them after the constants in the params array.
        storage = re.findall(r'^uint64_t (hbm\d+|runtime\d+|hbm_cache\d+) = 0x', src, re.M)
        extra = len(g['parameters'])
        for symbol in storage:
            if symbol not in binding:
                binding[symbol] = f'params[{extra}]'
                extra += 1
        for symbol, expression in binding.items():
            lines.append(f'{name}::{symbol}={expression};')
        lines.append(f'{name}::model_run(device' + (',last_token' if rope else '') + ');')
        lines.append('}')
    (folder / 'bindings_fa_offload.h').write_text('\n'.join(lines) + '\n')


def main():
    folder = ROOT / 'output_fa_offload'
    folder.mkdir(exist_ok=True)
    graphs = []
    for key, rows in NORM_ROWS.items():
        x = var('in', [1, rows, 512])
        w = const('norm_w', [1024])
        graphs.append(compile_graph(dlavm.nn.rms_norm(x, w, head_num=1, logical_channels=256),
                                    f'q36_fa_{key}norm', folder, ['in'], ['out'],
                                    init_addr=INIT_ADDR))
    last_token = ne.Var('last_token', MAX_TOKEN)
    for key, heads in [('q', QUERY_HEADS), ('k', KV_HEADS)]:
        x = var('in', [heads, 1, 128])
        pew = const('pew', [4 * 128, MAX_TOKEN], 8)
        graph = compile_graph(dlavm.nn.rope_qwen(x, pew, last_token=last_token),
                              f'q36_fa_rope_{key}', folder, ['in'], ['out'],
                              init_addr=INIT_ADDR)
        graph['symbolic'] = ['last_token']
        graphs.append(graph)
    context = var('context', [1, 1, 8192])
    gate = var('gate', [1, 1, 8192])
    sigmoid = const('sigmoid', [1536])
    graphs.append(compile_graph(dlavm.nn.mul(context, dlavm.nn.activate(gate, sigmoid)),
                                'q36_fa_gate_mul', folder, ['context', 'gate'], ['out'],
                                init_addr=INIT_ADDR))
    emit_bindings(folder, graphs)
    manifest = {
        'created_by': 'hanjunyi',
        'schema': 'q36-fa-offload-v1',
        'pipeline': 'adr -> infer_type -> backend.build -> get_source',
        'status': 'RESEARCH_ONLY',
        'production_promoted': False,
        'graphs': graphs,
        'operator_chain': ['rms_norm(logical_channels=256)(x2)', 'rope_qwen(x2)',
                           'activate(sigmoid) + elementwise mul'],
        'heads': {'query_heads': QUERY_HEADS, 'kv_heads': KV_HEADS, 'head_dim': 256,
                  'subhead_dim': 128, 'rotary_dim': 64, 'physical_norm_width': 512,
                  'logical_channels': 256, 'gate_pack_width': 8192},
        'norm_rows': NORM_ROWS,
        'pew': {'ports_occupied': 8, 'bytes_per_port': 65536, 'max_token': MAX_TOKEN,
                'layout': '[cos64|sin64] FP16 per position, 8 ports x 16 halves'},
        'limitations': [
            'all storage addresses are supplied by the Demo native bridge',
            '512-wide padded norm uses the same logical_channels lowering as q36_c_l2norm',
            'analytic pew table and Q/K head permutation are host format preparation only',
            'NPU ACT sigmoid is the existing 16-segment table, not FP32 sigmoid',
            'cumulative KV-cache exactness gap of q36_fa_full is unchanged',
        ],
    }
    (folder / 'manifest_fa_offload.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled Qwen3.6 full-attention NPU offload graphs:', folder)


if __name__ == '__main__':
    main()
