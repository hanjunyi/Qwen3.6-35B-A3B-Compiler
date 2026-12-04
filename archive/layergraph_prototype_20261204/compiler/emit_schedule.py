# Created by hanjunyi
"""C++ emission for the explicit scheme-A CPU/NPU schedule.

This module contains output formatting only. Model equations and layer order
remain visible in script/only_hbm/qwen36_moe_gdn_scheme_a.py.
"""
import json


def emit_header(layers, path, suffix='model', tail=None):
    lines = ['// Created by hanjunyi', '#pragma once', '#include <cstdint>',
             '#include <stdexcept>', '#include "mvm_kernels.h"',
             '#ifndef Q36_SCHEDULE_NODE_ABI', '#define Q36_SCHEDULE_NODE_ABI',
             'namespace q36_schedule {',
             'struct Node { const char* op; const char* placement; const char* json; };',
             'using Execute = void(*)(void* ctx, int layer, const Node& node);',
             '}', '#endif', 'namespace q36_schedule {']
    for layer in layers:
        index = layer['layer']
        lines.append(f'inline const Node layer_{index:02d}_nodes[] = {{')
        for operation in layer['nodes']:
            payload = json.dumps(operation, separators=(',', ':'))
            lines.append('  {' + json.dumps(operation['op']) + ', '
                         + json.dumps(operation['placement']) + ', '
                         + json.dumps(payload) + '},')
        lines += ['};', f'inline void layer_{index:02d}(void* ctx, Execute execute) {{',
                  '  if (!execute) throw std::invalid_argument("missing heterogeneous runtime provider");',
                  f'  for (const auto& node : layer_{index:02d}_nodes) execute(ctx, {index}, node);', '}']
    lines += [f'inline void {suffix}(void* ctx, Execute execute) {{']
    for layer in layers:
        lines.append(f'  layer_{layer["layer"]:02d}(ctx, execute);')
    lines += ['}']
    if len(layers) == 40:
        lines += ['inline void dispatch_layer(int layer, void* ctx, Execute execute) {', '  switch (layer) {']
        for layer in layers:
            lines.append(f'    case {layer["layer"]}: layer_{layer["layer"]:02d}(ctx, execute); break;')
        lines += ['    default: throw std::out_of_range("invalid compiled layer");', '  }', '}']
    if tail:
        lines.append('inline const Node tail_nodes[] = {')
        for operation in tail:
            payload = json.dumps(operation, separators=(',', ':'))
            lines.append('  {' + json.dumps(operation['op']) + ', '
                         + json.dumps(operation['placement']) + ', ' + json.dumps(payload) + '},')
        lines += ['};', 'inline void lm_head(void* ctx, Execute execute) {',
                  '  if (!execute) throw std::invalid_argument("missing tail runtime provider");',
                  '  for (const auto& node : tail_nodes) execute(ctx, -1, node);', '}',
                  'inline void token_forward(void* ctx, Execute execute) { model(ctx, execute); lm_head(ctx, execute); }']
    lines += ['} // namespace q36_schedule', '']
    path.write_text('\n'.join(lines))
