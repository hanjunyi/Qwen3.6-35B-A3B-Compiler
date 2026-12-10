# Created by hanjunyi
"""Qwen3.6 RMSNorm NPU graphs, old dlavm backend.build mainline.

Three real graphs:
  q36_ln       : [1,1,2048] ordinary RMSNorm (LN0/LN1/OutLayer)
  q36_ln_head_q: [16,1,256] per-head Q norm (LNQ)
  q36_ln_head_k: [2,1,256] per-head K norm (LNK)
Weight/bias are packed as int32 words (FP16 gain<<16 | FP16 bias).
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
from compiler.backend_build import compile_graph, Qwen36FPGA

INIT = {'hbm': 0, 'runtime': 0x0e000000, 'hbm_cache': 0x0ef00000}
GRAPHS = [('q36_ln', 1, 2048, 2048),
          ('q36_ln_head_q', 16, 256, 4096),
          ('q36_ln_head_k', 2, 256, 512)]


def main():
    folder = ROOT / 'output_ln'
    folder.mkdir(exist_ok=True)
    graphs = []
    for name, heads, chin, _channels in GRAPHS:
        x = adr.var_hbm('input', [heads, 1, chin], device=Qwen36FPGA)
        x.prefix = 'hbm'
        padded = ((chin + 511) // 512) * 512
        weight = adr.const_hbm('ln_weight', 'ln_weight_%02lu.bin',
                               [2 * heads * padded], dtype=de.fp16, device=Qwen36FPGA)
        expression = dlavm.nn.rms_norm(x, weight, head_num=heads)
        graphs.append(compile_graph(expression, name, folder, ['input'], ['output'], init_addr=INIT))
    lines = ['// Created by hanjunyi', '#pragma once']
    for graph in graphs:
        lines.append('#include "' + graph['header'] + '"')
    for graph in graphs:
        namespace = graph['name']
        lines += [f'static void {namespace}_bind(HANDLE& device,uint64_t input,'
                  'uint64_t weight,uint64_t output) {',
                  f'{namespace}::hbm0=input;', f'{namespace}::hbm1=weight;',
                  f'{namespace}::runtime0=output;',
                  f'{namespace}::input=input;',
                  f'{namespace}::output=output;',
                  f'{namespace}::output_0=output;',
                  f'{namespace}::model_run(device);', '}']
    (folder / 'bindings_ln.h').write_text('\n'.join(lines) + '\n')
    manifest = {'created_by': 'hanjunyi', 'schema': 'q36-ln-v1',
                'pipeline': 'adr -> infer_type -> backend.build -> get_source',
                'status': 'RESEARCH_ONLY', 'production_promoted': False,
                'graphs': graphs,
                'weight_format': 'int32 words: FP16 gain<<16 | FP16 bias(0); 256 words per group, 8 words per port per group'}
    (folder / 'manifest_ln.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Compiled Qwen3.6 LN graphs:', folder)


if __name__ == '__main__':
    main()
