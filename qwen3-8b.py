import os
import sys
from tqdm import tqdm

# sys.path.append("../..")
sys.path.append("/mnt/d/workspace/dlavm-llm-public")
sys.setrecursionlimit(5000)

import dlavm
from dlavm import ne
from dlavm import adr
from dlavm import transform
from dlavm import backend
from dlavm.target import targets
from dlavm.device import ohbm_accel
from dlavm.runtime import AUXGen
from dlavm.adr import DataEnum as de
from dlavm import utils
from time import strftime, localtime

MAX_TOKEN = 2048  # modified by hanjunyi, mtp

CONST_HBM_BUFFER = {}

def get_const_hbm(prefix, name, data, shape, dtype=None, **kwargs):
    name = '_' + name
    name = prefix + name
    if name not in CONST_HBM_BUFFER.keys():
        if dtype is None:
            buffer = adr.const_hbm(name, prefix + data, shape, **kwargs)
        else:
            buffer = adr.const_hbm(name, prefix + data, shape, dtype, **kwargs)
        CONST_HBM_BUFFER[name] = buffer
    return CONST_HBM_BUFFER[name]

def qwen3_attention_block(input, last_token, index, pew):
    prefix = "BLOCK%02d" % index
    q_head = 32
    k_and_v_head = 8
    lnw0        = get_const_hbm(prefix, "lnweight0", "/LN_HBM_bin/LN0_ln_wt_and_bias_HBM_%02llu.bin", [2*4096], dtype=de.fp16)
    lnw1        = get_const_hbm(prefix, "lnweight1", "/LN_HBM_bin/LNQ_ln_wt_and_bias_HBM_%02llu.bin", [2*q_head*128*4], dtype=de.fp16) # chout padding with L_Tout
    lnw2        = get_const_hbm(prefix, "lnweight2", "/LN_HBM_bin/LNK_ln_wt_and_bias_HBM_%02llu.bin", [2*k_and_v_head*128*4], dtype=de.fp16) # chout padding with L_Tout
    qw          = get_const_hbm(prefix, "qweight", "/MVM_BN_HBM_bin/MVMBN0_Q_wt_and_scale_HBM_%02llu.bin", [q_head*128, 4096])
    qb          = get_const_hbm(prefix, "qbias", "/MVM_BN_HBM_bin/MVMBN0_Q_bn_wt_and_bias_in_HBM_%02llu.bin", [2*q_head*128], dtype=de.fp16)
    kw          = get_const_hbm(prefix, "kweight", "/MVM_BN_HBM_bin/MVMBN0_K_wt_and_scale_HBM_%02llu.bin", [k_and_v_head*128, 4096])
    kb          = get_const_hbm(prefix, "kbias", "/MVM_BN_HBM_bin/MVMBN0_K_bn_wt_and_bias_in_HBM_%02llu.bin", [2*k_and_v_head*128], dtype=de.fp16)
    vw          = get_const_hbm(prefix, "vweight", "/MVM_BN_HBM_bin/MVMBN0_V_wt_and_scale_HBM_%02llu.bin", [k_and_v_head*128, 4096])
    vb          = get_const_hbm(prefix, "vbias", "/MVM_BN_HBM_bin/MVMBN0_V_bn_wt_and_bias_in_HBM_%02llu.bin", [2*k_and_v_head*128], dtype=de.fp16)
    ow          = get_const_hbm(prefix, "oweight", "/MVM_BN_HBM_bin/MVMBN1_wt_and_scale_HBM_%02llu.bin", [4096, 4096])
    ob          = get_const_hbm(prefix, "obias", "/MVM_BN_HBM_bin/MVMBN1_bn_wt_and_bias_in_HBM_%02llu.bin", [2*4096], dtype=de.fp16)

    ln_out = dlavm.nn.rms_norm(input, lnw0)
    q_data = dlavm.nn.mvm_f16xi4(ln_out, qw, qb, out_heads=[q_head,  k_and_v_head])
    q_ln_out = dlavm.nn.rms_norm(q_data, lnw1, head_num=q_head)
    k_data = dlavm.nn.mvm_f16xi4(ln_out, kw, kb, out_heads=[k_and_v_head,       1])
    k_ln_out = dlavm.nn.rms_norm(k_data, lnw2, head_num=k_and_v_head)
    v_data = dlavm.nn.mvm_f16xi4(ln_out, vw, vb, out_heads=[k_and_v_head,       1])
    q_rope = dlavm.nn.rope_qwen(q_ln_out, pew, last_token=last_token)
    k_rope = dlavm.nn.rope_qwen(k_ln_out, pew, last_token=last_token)
    k_data = dlavm.nn.kcache2hbm(k_rope, cache_len=last_token)
    v_data = dlavm.nn.vcache2hbm(v_data, cache_len=last_token)
    qk_data = dlavm.nn.mvm_f16xf16(q_rope, k_data, w_trp=True)
    qk_data = dlavm.nn.softmax(qk_data)
    o_data  = dlavm.nn.mvm_f16xf16(qk_data, v_data)
    atten_data = dlavm.nn.mvm_f16xi4(o_data, ow, ob)

    return atten_data

def qwen3_mlp_language(input, index, silu):
    prefix = "BLOCK%02d" % index
    lnw3 = get_const_hbm(prefix, "lnweight3", "/LN_HBM_bin/LN1_ln_wt_and_bias_HBM_%02llu.bin", [2*4096], dtype=de.fp16)
    hw1  = get_const_hbm(prefix, "hweight1", "/MVM_BN_HBM_bin/MVMBN2_wt_and_scale_HBM_%02llu.bin", [12288, 4096])
    hb1  = get_const_hbm(prefix, "hbias1", "/MVM_BN_HBM_bin/MVMBN2_bn_wt_and_bias_in_HBM_%02llu.bin", [2*12288], dtype=de.fp16)
    hw2  = get_const_hbm(prefix, "hweight2", "/MVM_BN_HBM_bin/MVMBN3_wt_and_scale_HBM_%02llu.bin", [12288, 4096])
    hb2  = get_const_hbm(prefix, "hbias2", "/MVM_BN_HBM_bin/MVMBN3_bn_wt_and_bias_in_HBM_%02llu.bin", [2*12288], dtype=de.fp16)
    hw3  = get_const_hbm(prefix, "hweight3", "/MVM_BN_HBM_bin/MVMBN4_wt_and_scale_HBM_%02llu.bin", [4096, 12288])
    hb3  = get_const_hbm(prefix, "hbias3", "/MVM_BN_HBM_bin/MVMBN4_bn_wt_and_bias_in_HBM_%02llu.bin", [2*4096], dtype=de.fp16)

    ln_out    = dlavm.nn.rms_norm(input, lnw3)
    h1_data   = dlavm.nn.mvm_f16xi4(ln_out, hw1, hb1)
    h1_data   = dlavm.nn.activate(h1_data, silu)
    h2_data   = dlavm.nn.mvm_f16xi4(ln_out, hw2, hb2)
    data      = dlavm.nn.mul(h1_data, h2_data)
    h3_data   = dlavm.nn.mvm_f16xi4(data, hw3, hb3)

    return h3_data

def qwen3_block(input, last_token, index, silu, pew, test_attn_or_mlp):
    if test_attn_or_mlp == 1:
        output = qwen3_attention_block(input, last_token, 0, pew)
    elif test_attn_or_mlp == 2:
        output = qwen3_mlp_language(input, 0, silu)
    else :
        attn_output = qwen3_attention_block(input, last_token, index, pew)
        ele_add_output = dlavm.nn.add(attn_output, input)
        mlp_output = qwen3_mlp_language(ele_add_output, index, silu)
        output = dlavm.nn.add(mlp_output, ele_add_output)
    return output

def qwen3_model(input, last_token, test_attn_or_mlp):
    prefix_other = "BLOCK_other"
    prefix_outlayer = "BLOCK_OutLayer"
    pew  = get_const_hbm(prefix_other, "pos_emb_weight", "/EMB_HBM_bin/EMBQ_pos_in_HBM_%02llu.bin", [4*128, MAX_TOKEN], dtype=de.fp16, ports_occupied=8) # modified by hanjunyi, mtp
    silu = get_const_hbm(prefix_other, "silu_weight", "/ACT_HBM_bin/ACT_parameter_in_HBM_%02llu.bin", [3*512], dtype=de.fp16, ports_occupied=1)
    lnw_outlayer = get_const_hbm(prefix_outlayer, "lnweight_outlayer", "/LN_HBM_bin/LN_Outlayer_ln_wt_and_bias_HBM_%02llu.bin", [2*4096], dtype=de.fp16)
    hw_outlayer  = get_const_hbm(prefix_outlayer, "llm_hweight_outlayer", "/MVM_BN_HBM_bin/MVMBN_Argmax_wt_and_scale_HBM_%02llu.bin", [151936, 4096])
    hb_outlayer  = get_const_hbm(prefix_outlayer, "llm_hbias_outlayer", "/MVM_BN_HBM_bin/MVMBN_Argmax_bn_wt_and_bias_in_HBM_%02llu.bin", [2*151936], dtype=de.fp16)
    data = input
    for i in range(36):
        data = qwen3_block(data, last_token, i, silu, pew, test_attn_or_mlp)
    # output_last_token = dlavm.gather(data)
    # modified by hanjunyi, mtp: keep every input token's logits for host-side Argmax.
    ln_outlayer_out = dlavm.nn.rms_norm(data, lnw_outlayer)
    output  = dlavm.nn.mvm_f16xi4(ln_outlayer_out, hw_outlayer, hb_outlayer, argmax=True)
    return output


if __name__ == "__main__":
    token = ne.Var("token", MAX_TOKEN)
    last_token = ne.Var("last_token", MAX_TOKEN)
    device = ohbm_accel.OHBM0807
    test_attn_or_mlp = 3
    input = adr.var_hbm("input", [1, token, 4096])
    output = qwen3_model(input, last_token, test_attn_or_mlp)

    output = transform.infer_type(output, device)
    print(output)
    from dlavm.driver import config
    config.tb_sim_path = device.tb_sim_path
    config.sim_tool = "modelsim"
    name = f"qwen3_block_ohbm_test"
    name += "_" + strftime('%m%d_%H%M', localtime())
    cout = utils.StdCout()

    cout += f"device: {device.name}, version: {device.version}"

    init_addr = {"hbm": 0x0, "hbm_cache": "hbm", "runtime": "hbm_cache", "insts": "runtime", "onchip": 0x0}
    config = {"wt2hbm":False, "hbm_base": 0x0, "ddr_base": 0x0, "addr_dtype": "uint64_t"}

    cout += f"start build"
    # mod = backend.build_tb(output, init_addr, "test", targets.hpp, config)
    mod = backend.build(output, init_addr, "test", False, targets.hpp, config)
    cout += f"finish build"

    '''
    aux = AUXGen(mod, device)
    aux.main("test", token=19, last_token=0)
    # for i in tqdm(range(19, 30)):
    #     aux.main("test", token=1, last_token=i)
    mod, bins = aux.export(init_addr)
    ins = os.path.join("output", name+".bin")
    with open(ins, "wb") as f:
        f.write(b"".join(bins))
    '''
    
    src = os.path.join("output", name+".h")
    ptx = os.path.join("output", name+".prototxt")
    log = os.path.join("output", name+".log")

    with open(src, "w") as f:
        print(mod.get_source(), file=f)
    cout += f"save in {src}"
    with open(ptx, "w") as f:
        print(mod.get_prototxt(), file=f)
    cout += f"save in {ptx}"

    utils.LOG_WITH_PREFIX("expression", str(output))
    utils.LOG_WITH_PREFIX("storage", str(mod.storage))
    utils.LOG_EXPORT(log)
    cout += f"save in {log}"
    cout += f"MAX_TOKEN={MAX_TOKEN}"  # add by hanjunyi, mtp
