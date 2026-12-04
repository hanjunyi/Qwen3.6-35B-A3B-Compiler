# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""nn.kvcache2hbm task。

收编 op：ohbm.nn.kvcache2hbm（基线/0323/0326 三版）。
"""
import math
from dlavm import ne
from dlavm.adr import Op, Attrs
from dlavm.device import ohbm_accel
from dlavm.clib import FP32_to_FP20
from .... import ir
from ....ir import CSB_Write, CSB_Read, While
from ....basic import Tasks, Ceil, Ceil_Padding

# =============================================================================
# 基线交付版 2025-02-19（version 20250312，原 tasks_0219）
# =============================================================================

@Tasks.Register("ohbm.nn.kvcache2hbm", ohbm_accel.OHBM)
def Kvcache2hbm(func, args, outputs, attrs):
    device = args[0].device
    data = args[0]

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Weight_Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    last_token = attrs.get("cache_len")
    feature_in_base_addr = data.get_address()
    feature_out_base_addr = outputs[0].get_address()
    MAX_TOKEN = attrs.get("cache_size")
    MAX_CH_per_HEAD = Width_in

    # pre process
    WT_CHout = Width_in
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHin_Padding_with_LTout = CHin_Padding
    LTout_div_CHin          = device.L_Tout//MAX_CH_per_HEAD
    Head_x_CHin             = (Weight_Head*MAX_CH_per_HEAD)
    Head_x_CHin_div_LTout   = ((Head_x_CHin+device.L_Tout-1)//device.L_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = ((device.MAX_DAT_DW*device.Tout//8)*MAX_TOKEN//device.HBM_Port)
    feature_out_head_stride = ((device.MAX_DAT_DW*WT_CHout//8)*MAX_TOKEN//device.HBM_Port)
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    mode = 1 if attrs.get("k_mode") else 2
    kvcache2hbm_reg_bias=128
    reg_15 = (Head_x_CHin_div_LTout << 8) + LTout_div_CHin

    func += CSB_Write(kvcache2hbm_reg_bias+2 , 0                         )
    func += CSB_Write(kvcache2hbm_reg_bias+3 , feature_in_base_addr      )
    func += CSB_Write(kvcache2hbm_reg_bias+4 , feature_in_head_stride    )
    func += CSB_Write(kvcache2hbm_reg_bias+5 , feature_in_line_stride    )
    func += CSB_Write(kvcache2hbm_reg_bias+6 , feature_out_base_addr     )
    func += CSB_Write(kvcache2hbm_reg_bias+7 , feature_out_head_stride   )
    func += CSB_Write(kvcache2hbm_reg_bias+8 , feature_out_line_stride   )
    func += CSB_Write(kvcache2hbm_reg_bias+9 , CHin                      )
    func += CSB_Write(kvcache2hbm_reg_bias+10, Hin                       )
    func += CSB_Write(kvcache2hbm_reg_bias+11, Win                       )
    func += CSB_Write(kvcache2hbm_reg_bias+12, Weight_Head               )
    func += CSB_Write(kvcache2hbm_reg_bias+13, last_token                )
    func += CSB_Write(kvcache2hbm_reg_bias+14, mode                      )
    func += CSB_Write(kvcache2hbm_reg_bias+15, reg_15                    )
    func += CSB_Write(kvcache2hbm_reg_bias+16, 0                         )
    func += CSB_Write(kvcache2hbm_reg_bias+17, 0b1000000                 )

    func += While(CSB_Read(kvcache2hbm_reg_bias+1)!=1)

# =============================================================================
# 2025-03-23 交付版（version 20250323，原 tasks_0323）
# =============================================================================

@Tasks.Register("ohbm.nn.kvcache2hbm", ohbm_accel.OHBM0323) # TODO: high addr bits version not update
def Kvcache2hbm_v0323(func, args, outputs, attrs):
    device = args[0].device
    data = args[0]

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Weight_Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    last_token = attrs.get("cache_len")
    feature_in_base_addr = data.get_address()
    feature_out_base_addr = outputs[0].get_address()
    MAX_TOKEN = attrs.get("cache_size")
    MAX_CH_per_HEAD = Width_in

    # pre process
    WT_CHout = Width_in
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHin_Padding_with_LTout = CHin_Padding
    LTout_div_CHin          = device.L_Tout//MAX_CH_per_HEAD
    Head_x_CHin             = (Weight_Head*MAX_CH_per_HEAD)
    Head_x_CHin_div_LTout   = ((Head_x_CHin+device.L_Tout-1)//device.L_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = ((device.MAX_DAT_DW*device.Tout//8)*MAX_TOKEN//device.HBM_Port)
    feature_out_head_stride = ((device.MAX_DAT_DW*WT_CHout//8)*MAX_TOKEN//device.HBM_Port)
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    mode = 1 if attrs.get("k_mode") else 2
    kvcache2hbm_reg_bias=128
    reg_15 = (Head_x_CHin_div_LTout << 8) + LTout_div_CHin

    func += CSB_Write(kvcache2hbm_reg_bias+2 , 0                         )
    func += CSB_Write(kvcache2hbm_reg_bias+3 , feature_in_base_addr      )
    func += CSB_Write(kvcache2hbm_reg_bias+4 , feature_in_head_stride    )
    func += CSB_Write(kvcache2hbm_reg_bias+5 , feature_in_line_stride    )
    func += CSB_Write(kvcache2hbm_reg_bias+6 , feature_out_base_addr     )
    func += CSB_Write(kvcache2hbm_reg_bias+7 , feature_out_head_stride   )
    func += CSB_Write(kvcache2hbm_reg_bias+8 , feature_out_line_stride   )
    func += CSB_Write(kvcache2hbm_reg_bias+9 , CHin                      )
    func += CSB_Write(kvcache2hbm_reg_bias+10, Hin                       )
    func += CSB_Write(kvcache2hbm_reg_bias+11, Win                       )
    func += CSB_Write(kvcache2hbm_reg_bias+12, Weight_Head               )
    func += CSB_Write(kvcache2hbm_reg_bias+13, last_token                )
    func += CSB_Write(kvcache2hbm_reg_bias+14, mode                      )
    func += CSB_Write(kvcache2hbm_reg_bias+15, reg_15                    )
    func += CSB_Write(kvcache2hbm_reg_bias+16, 0                         )
    func += CSB_Write(kvcache2hbm_reg_bias+17, 0b1000000                 )

    func += While(CSB_Read(kvcache2hbm_reg_bias+1)!=1)

# =============================================================================
# 2025-03-26 交付版（version 20250326，原 tasks_0326）
# =============================================================================

@Tasks.Register("ohbm.nn.kvcache2hbm", ohbm_accel.OHBM0326)
def Kvcache2hbm_v0326(func, args, outputs, attrs):
    device = args[0].device
    data = args[0]

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Weight_Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    last_token = attrs.get("cache_len")
    feature_in_base_addr = data.get_address()
    feature_out_base_addr = outputs[0].get_address()
    MAX_TOKEN = attrs.get("cache_size")
    MAX_CH_per_HEAD = Width_in

    # pre process
    WT_CHout = Width_in
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHin_Padding_with_LTout = CHin_Padding
    LTout_div_CHin          = device.L_Tout//MAX_CH_per_HEAD
    # ⚠⚠ 2026-07-23 板级实测: in_head_pack=1 会让 kvcache2hbm 引擎【死锁】——
    # step 的 `while (CSB_Read(129) != 1) {}` 永不退出, done 位始终不置起。
    # 硬件不接受 reg_15=260(Head_x_CHin_div_LTout=1) 与 Weight_Head=16 的组合。
    # 【不要再用这个属性】。保留代码仅作记录, 详见 GDN_编译Bug合集.md Bug 6 §6.12。
    # ---- 以下为原说明 ----
    # 2026-07-22 GDN: in_head_pack=1 时输入按"每头独立"读(A 式), 使 Head_x_CHin_div_LTout=1、
    # reg_15=(1<<8)+LTout_div_CHin, 匹配 mvm_f16xf16 的每头式输出布局; 输出侧不受影响
    # (仍由 Weight_Head 决定头数)。默认 None 保持原行为, 对 qwen3/sala 零影响。
    # 详见 doc_qwen3.5_2b/GDN_编译Bug合集.md Bug 6。
    if attrs.get("in_head_pack") == 1:
        Head_x_CHin         = MAX_CH_per_HEAD
    else:
        Head_x_CHin         = (Weight_Head*MAX_CH_per_HEAD)
    Head_x_CHin_div_LTout   = ((Head_x_CHin+device.L_Tout-1)//device.L_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = ((device.MAX_DAT_DW*device.Tout//8)*MAX_TOKEN//device.HBM_Port)
    feature_out_head_stride = ((device.MAX_DAT_DW*WT_CHout//8)*MAX_TOKEN//device.HBM_Port)
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    mode = 1 if attrs.get("k_mode") else 2
    kvcache2hbm_reg_bias=128
    reg_15 = (Head_x_CHin_div_LTout << 8) + LTout_div_CHin

    en_log2addr = 0xff00000000

    # ================================================================================
    # 2026-07-23 GDN: split_heads=True —— 绕过"拍首头取错索引"的硬件 bug。
    #
    # 现象(板级实测, 16/16 头逐头验证; 见 doc_qwen3.5_2b/BUG_REPORT_kvcache2hbm_拍首头索引.md):
    #   当本算子的输入【由片上算子产出】(每头独立布局, 头步长 = feature_in_head_stride)时,
    #   每个 L_Tout 拍的第一个头(h % LTout_div_CHin == 0 且 h > 0)会取到头 h/LTout_div_CHin 的数据。
    #   16 头 / head_dim=128 / L_Tout=512: head 4->1, 8->2, 12->3, 其余 13 头正确。
    #   推测: 拍首头的地址生成用了【拍号】而非【头号】—— 这在打包布局下正确(拍 g 起点即头 4g),
    #   在每头独立布局下则落到头 g, 差 LTout_div_CHin 倍。
    #   主机写入的输入本身就是打包布局, 所以【逐算子隔离测试永远测不出来】。
    #
    # 绕过原理: 拆成 Weight_Head 次单头调用。每次 Weight_Head=1 => 只有 h=0, 而 0/x == 0,
    #   两条地址公式重合, 拍首 bug 消失。且 Head_x_CHin = 1*MAX_CH_per_HEAD => div_LTout=1
    #   是【自然值】而非强行设定(区别于 in_head_pack 那种不自洽组合, 那个会让引擎死锁)。
    #   每个子调用自带 in/out 基址偏移, 下游 mvm 的 h*WT_HEAD_STRIDE 读法完全不变。
    #
    # 代价: Weight_Head 次 CSB 序列 + Weight_Head 次完成轮询(延迟↑), 换取正确性。
    # 默认 None 保持原行为(单次发射), 对 qwen3/sala 逐字节零影响。
    # ================================================================================
    if attrs.get("split_heads"):
        _jobs = [(feature_in_base_addr  + _g*feature_in_head_stride,
                  feature_out_base_addr + _g*feature_out_head_stride,
                  1, (1 << 8) + LTout_div_CHin, "_h%d" % _g) for _g in range(Weight_Head)]
    else:
        _jobs = [(feature_in_base_addr, feature_out_base_addr, Weight_Head, reg_15, "")]

    for _in_base, _out_base, _wh, _r15, _tag in _jobs:
        feature_in_addr = func.assign("feature_in_addr"+_tag, _in_base, "uint64_t")
        feature_out_addr = func.assign("feature_out_addr"+_tag, _out_base, "uint64_t")
        in_addr_low32bits = ir.Cast(feature_in_addr, "uint32_t")
        out_addr_low32bits = ir.Cast(feature_out_addr, "uint32_t")
        addr_high32bits = ((feature_in_addr & en_log2addr) >> 32) +                             ((feature_out_addr & en_log2addr) >> 24)

        # ---- CSB 发射: csb_burst=True 时合成一次 64 字节突发写(reg 130~145 地址连续) ----
        _regs = [addr_high32bits, in_addr_low32bits, feature_in_head_stride, feature_in_line_stride,
                 out_addr_low32bits, feature_out_head_stride, feature_out_line_stride, CHin,
                 Hin, Win, _wh, last_token, mode, _r15, 0, 0b1000000]
        if attrs.get("csb_burst"):
            _a = [_v.simplify() if isinstance(_v, ne.Expr) else _v for _v in _regs]
            func += ir.ExternCall("CSB_Write_Burst_16", [kvcache2hbm_reg_bias+2] + _a)
        else:
            for _i, _v in enumerate(_regs):
                func += CSB_Write(kvcache2hbm_reg_bias+2+_i, _v)

        func += While(CSB_Read(kvcache2hbm_reg_bias+1)!=1)
