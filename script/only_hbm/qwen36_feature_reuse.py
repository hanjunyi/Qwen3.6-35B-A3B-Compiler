# Created by hanjunyi
"""Export the router graph's device-resident feature address for Demo fusion.

The router MVM (qwen36_linear_2048_256) stages the post-attention-LN hidden
in runtime storage; the very next native entry (the 7-step resident expert
chain) uploads the identical scaled FP16 rows again. This script derives the
address from the standard backend.build output manifest (no new IR, no CSR
schedule) and emits a tiny header + manifest so the Demo can bind both graphs
to the same device-resident feature instead of round-tripping through host.
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def main():
    source = ROOT / 'output' / 'model_manifest.json'
    manifest = json.loads(source.read_text())
    if manifest.get('schema') != 'qwen36-dlavm-backend-v1':
        raise ValueError('Wrong compiler output manifest')
    graphs = {g['name']: g for g in manifest['subgraphs']}
    name = 'qwen36_linear_2048_256'
    if name not in graphs:
        raise ValueError('Router graph missing from compiler output')
    graph = graphs[name]
    if len(graph['inputs']) != 1 or len(graph['outputs']) != 1:
        raise ValueError('Unexpected router graph boundary')
    feature = graph['inputs'][0]
    output = graph['outputs'][0]
    if (list(feature['shape']) != [1, 1, 2048] or feature['bytes_per_port'] != 128
            or feature['offset'] != 0 or feature['address'] == output['address']):
        raise ValueError('Router feature geometry changed; refusing to fuse')
    folder = ROOT / 'output_feature_reuse'
    folder.mkdir(exist_ok=True)
    (folder / 'q36_feature_reuse.h').write_text(
        '// Created by hanjunyi\n#pragma once\n'
        f"// Derived from backend.build graph {name}: {feature['symbol']}\n"
        f'#define Q36_ROUTER_FEATURE_ADDR 0x{feature["address"]:09x}ull\n'
        f'#define Q36_ROUTER_FEATURE_BYTES_PER_PORT {feature["bytes_per_port"]}\n'
        f'#define Q36_ROUTER_FEATURE_GRAPH "{name}"\n')
    (folder / 'manifest_feature_reuse.json').write_text(json.dumps({
        'created_by': 'hanjunyi', 'schema': 'q36-feature-reuse-v1',
        'pipeline': 'adr -> infer_type -> backend.build -> get_source',
        'source_manifest': 'output/model_manifest.json',
        'router_graph': name, 'feature': feature, 'output': output,
        'layout': '2048 FP16 lanes = 4 groups x 16 lanes x 32 ports, 128 bytes/port',
        'consumer': 'generated_moe_resident/q36_moe_resident.h model_run',
        'production_promoted': False, 'status': 'RESEARCH_ONLY'}, indent=2) + '\n')
    print('Compiled router feature reuse binding:', folder)


if __name__ == '__main__':
    main()
