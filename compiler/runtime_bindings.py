# Created by hanjunyi
"""Emit address-only ABI bindings for backend.build-generated subgraph functions."""
from pathlib import Path


def emit_bindings(graphs, output):
    lines = ['// Created by hanjunyi', '#pragma once', '#include "qwen36_scheme_a.h"',
             'static int q36_run_backend_graph(HANDLE& device, int graph, const uint64_t* params,',
             '                                 uint64_t input_address, const uint64_t* outputs) {',
             '  switch (graph) {']
    for index, graph in enumerate(graphs):
        namespace = graph['name']
        lines.append(f'    case {index}: {{')
        for i, parameter in enumerate(graph['parameters']):
            lines.append(f'      {namespace}::{parameter["symbol"]} = params[{i}];')
        for binding in graph['inputs']:
            lines.append(f'      {namespace}::{binding["symbol"]} = input_address;')
        for i, binding in enumerate(graph['outputs']):
            lines.append(f'      {namespace}::{binding["symbol"]} = outputs[{i}];')
        lines += [f'      {namespace}::model_run(device);', '      return 0;', '    }']
    lines += ['    default: return -1;', '  }', '}', '']
    (Path(output) / 'runtime_bindings.h').write_text('\n'.join(lines))
