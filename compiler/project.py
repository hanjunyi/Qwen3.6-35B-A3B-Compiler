# Created by hanjunyi
"""Project-local configuration and output-path protection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_output_path(output, config_path=None):
    output = Path(output).resolve()
    protected_names = {'Qwen3.6-35B-A3B-Quant', 'MoE_Flow_Release', 'dlavm_simtool',
                       'qwen35_p023_native16_final_20261201',
                       'vhk158_text24_release_20261208',
                       'vhk158_decode_last_hot_zero_20261208'}
    if protected_names.intersection(output.parts):
        raise ValueError('Refusing to write compiler products into a read-only legacy project')
    for source in (ROOT / 'dlavm', ROOT / 'compiler', ROOT / 'script', ROOT / 'configs'):
        if output == source or source in output.parents:
            raise ValueError('Refusing to overwrite compiler source directories')
    if config_path is not None and (output == Path(config_path).resolve()):
        raise ValueError('Output cannot overwrite model configuration')
    return output
