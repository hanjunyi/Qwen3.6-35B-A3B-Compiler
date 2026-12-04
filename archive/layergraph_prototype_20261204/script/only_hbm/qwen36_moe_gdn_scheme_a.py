# Created by hanjunyi
"""Qwen3.6 text model: GDN / full attention + routed and shared MoE.

Run from this compiler project:
    python3 script/only_hbm/qwen36_moe_gdn_scheme_a.py

The functions below mirror the inference order. Linear projections lower to
NPU MVMs; scheme-A nonlinear/state operations are explicit CPU boundaries.
No FPGA, quantized weights, old compiler tree, or Demo is needed to compile.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from compiler.emit_schedule import emit_header
from compiler.generate_mvm import generate_kernels
from compiler.project import check_output_path


class LayerGraph:
    """Record an ordered, named tensor graph with explicit device placement."""
    def __init__(self, layer, kind):
        self.layer = layer
        self.kind = kind
        self.prefix = f'block{layer:02d}'
        self.nodes = []

    def operation(self, op, output, inputs, placement='cpu', **attributes):
        self.nodes.append(dict(op=op, output=output, inputs=list(inputs),
                               placement=placement, **attributes))
        return output

    def linear(self, x, projection, chin, chout, output):
        return self.operation('mvm', output, [x], placement='npu',
                              weight=self.prefix + '.' + projection, chin=chin, chout=chout)

    def norm(self, x, weight, output):
        # Ordinary Qwen3.6 norm multiplies by 1+weight, unlike GDN gated norm.
        return self.operation('norm', output, [x], weight=self.prefix + '.' + weight,
                              dim=2048, zero_centered=True)

    def add(self, *inputs, output):
        return self.operation('add_fp16', output, inputs)

    def silu_mul(self, gate, up, output):
        return self.operation('silu_mul', output, [gate, up])

    def export(self):
        return dict(layer=self.layer, kind=self.kind, nodes=self.nodes)


def qwen36_gdn_attention(graph, hidden):
    """Python counterpart: Qwen3_5MoeGatedDeltaNet.forward.

    CPU GDN boundary expands to:
      q,k,v = SiLU(causal_depthwise_conv4(raw_qkv))
      q,k = L2Norm(q), L2Norm(k); q /= sqrt(128)
      beta = sigmoid(b)
      alpha = exp(-exp(A_log) * softplus(a + dt_bias))
      S_decay = alpha * S_prev
      delta = beta * (v - k^T @ S_decay)
      S_new = S_decay + outer(k, delta)
      y = q^T @ S_new
      context = RMSNorm(y; direct_weight) * SiLU(z)
    Q/K 16 heads serve 32 value heads; state stays FP32 on CPU in scheme A.
    """
    qkv = graph.linear(hidden, 'linear_attn.in_proj_qkv', 2048, 8192, 'qkv')
    z = graph.linear(hidden, 'linear_attn.in_proj_z', 2048, 4096, 'z')
    a = graph.linear(hidden, 'linear_attn.in_proj_a', 2048, 32, 'a')
    b = graph.linear(hidden, 'linear_attn.in_proj_b', 2048, 32, 'b')
    context = graph.operation('gdn', 'context', [qkv, z, a, b],
                              state_dtype='float32', state_shape=[32, 128, 128], layer=graph.layer)
    return graph.linear(context, 'linear_attn.out_proj', 4096, 2048, 'attention')


def qwen36_full_attention(graph, hidden):
    """Python counterpart: Qwen3_5MoeAttention.forward.

    CPU boundary splits Q/gate per head, performs Q/K norm + partial RoPE64,
    appends real KV, computes softmax(QK^T/sqrt(256))V, then sigmoid output gate.
    It must NOT split 256-dimensional heads into independent softmax heads.
    """
    q_gate = graph.linear(hidden, 'self_attn.q_proj', 2048, 8192, 'q')
    key = graph.linear(hidden, 'self_attn.k_proj', 2048, 512, 'k')
    value = graph.linear(hidden, 'self_attn.v_proj', 2048, 512, 'v')
    context = graph.operation('full_attention', 'context', [q_gate, key, value],
                              head_dim=256, rotary_dim=64, q_heads=16, kv_heads=2, layer=graph.layer)
    return graph.linear(context, 'self_attn.o_proj', 4096, 2048, 'attention')


def qwen36_expert_body():
    """One selected expert: down_proj(SiLU(gate_proj(x)) * up_proj(x)).

    The outer router loop supplies actual expert IDs and per-token weights.
    Only 8 selected experts execute, not all 256.
    """
    return [
        dict(op='mvm', output='gate', inputs=['moe_input'], placement='npu',
             projection='gate_proj', chin=2048, chout=512),
        dict(op='mvm', output='up', inputs=['moe_input'], placement='npu',
             projection='up_proj', chin=2048, chout=512),
        dict(op='silu_mul', output='product', inputs=['gate', 'up'], placement='cpu'),
        dict(op='mvm', output='down', inputs=['product'], placement='npu',
             projection='down_proj', chin=512, chout=2048),
        dict(op='weighted_accumulate', output='routed', inputs=['down', 'route_weight'], placement='cpu'),
    ]


def qwen36_moe_sparse_block(graph, hidden):
    """Python counterpart: Qwen3_5MoeSparseMoeBlock.forward.

    logits -> FP32 softmax -> top8 -> normalized routing weights.
    output = sum(route_weight * expert(x)) + sigmoid(shared_gate(x)) * shared(x).
    """
    logits = graph.linear(hidden, 'mlp.gate', 2048, 256, 'router_logits')
    route = graph.operation('route', 'route', [logits], experts=256, topk=8, normalize_topk=True)
    routed = graph.operation('expert_loop', 'routed', [hidden, route], placement='heterogeneous',
                             weight_prefix=graph.prefix + '.mlp.experts', hidden_size=2048,
                             intermediate_size=512, body=qwen36_expert_body())

    gate = graph.linear(hidden, 'mlp.shared_expert.gate_proj', 2048, 512, 'shared_gate')
    up = graph.linear(hidden, 'mlp.shared_expert.up_proj', 2048, 512, 'shared_up')
    product = graph.silu_mul(gate, up, 'shared_product')
    shared = graph.linear(product, 'mlp.shared_expert.down_proj', 512, 2048, 'shared')
    gated_shared = graph.operation('shared_gate', 'gated_shared', [shared, hidden],
                                   weight=graph.prefix + '.mlp.shared_expert_gate', chin=2048, chout=1)
    return routed, gated_shared


def qwen36_decoder_block(layer, kind):
    """Mirror DecoderLayer.forward: pre-norm mixer + residual, pre-norm MoE + residual."""
    graph = LayerGraph(layer, kind)
    residual = 'hidden'
    hidden = graph.norm(residual, 'input_layernorm', 'normalized')
    if kind == 'linear_attention':
        attention = qwen36_gdn_attention(graph, hidden)
    elif kind == 'full_attention':
        attention = qwen36_full_attention(graph, hidden)
    else:
        raise ValueError('Unsupported layer type: ' + kind)
    hidden = graph.add(residual, attention, output='residual')
    moe_input = graph.norm(hidden, 'post_attention_layernorm', 'moe_input')
    routed, shared = qwen36_moe_sparse_block(graph, moe_input)
    graph.add(hidden, routed, shared, output='hidden')
    return graph.export()


def qwen36_text_model(config):
    layers = [qwen36_decoder_block(i, kind) for i, kind in enumerate(config['layer_types'])]
    tail = [
        dict(op='norm', output='normalized', inputs=['hidden'], placement='cpu', weight='model.norm', dim=2048),
        dict(op='lm_head', output='logits', inputs=['normalized'], placement='npu', weight='lm_head',
             chin=2048, chout=248320, output_tile=1024),
    ]
    return layers, tail


def validate_config(config):
    expected = dict(hidden_size=2048, num_hidden_layers=40, num_experts=256, num_experts_per_tok=8,
                    moe_intermediate_size=512, shared_expert_intermediate_size=512,
                    linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
                    linear_value_head_dim=128, linear_conv_kernel_dim=4, head_dim=256,
                    num_attention_heads=16, num_key_value_heads=2, vocab_size=248320)
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError(f'Unsupported configuration {name}={config.get(name)}; expected {value}')
    if len(config['layer_types']) != 40 or any(
            kind != ('full_attention' if (i + 1) % 4 == 0 else 'linear_attention')
            for i, kind in enumerate(config['layer_types'])):
        raise ValueError('Expected 30 GDN layers interleaved with 10 full attention layers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/qwen36_config.json'))
    parser.add_argument('--model', help='Optional model directory providing config.json; weights are not loaded')
    parser.add_argument('--output', default=str(ROOT / 'generated'))
    args = parser.parse_args()
    config_path = Path(args.model) / 'config.json' if args.model else Path(args.config)
    config = json.loads(config_path.read_text())['text_config']
    validate_config(config)
    output = check_output_path(args.output, config_path)
    output.mkdir(parents=True, exist_ok=True)

    layers, tail = qwen36_text_model(config)
    generate_kernels(output / 'mvm_kernels.h')
    schedule = dict(
        created_by='hanjunyi', schema='q36-heterogeneous-v1', scheme='A',
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(), config=config,
        layers=layers, tail=tail,
        address_plan=dict(ports=32, port_stride=1 << 28,
                          weight_cache=dict(base=0x00100000, limit=0x0d000000, dynamic=True),
                          input_addr=0x0e000000, output_addr=0x0e100000, bn_addr=0x0e200000,
                          state_backend='cpu-fp32', scratch_per_port_bytes=1 << 20),
        prefill='token-serial-initial; same persistent state as decode',
        unsupported=['vision', 'mtp', 'batch>1', 'schemeB', 'schemeC'])
    (output / 'model_schedule.json').write_text(json.dumps(schedule, indent=2) + '\n')
    emit_header(layers, output / 'qwen36_scheme_a.h', tail=tail)
    for layer in layers:
        emit_header([layer], output / f'qwen36_layer{layer["layer"]:02d}.h', suffix='single_layer')
    print('Compiled local-source 40-layer scheme-A model:', output)


if __name__ == '__main__':
    main()
