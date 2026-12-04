# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom.hbm.layer_norm compute task（2026-11-11 由 tasks_hbm_base 重组）。"""

import math
import numpy as np
from dlavm import ne
from ...clib import FP32_to_FP20
from ...device import hbm_accel
from ..basic import Tasks
from .. import ir
from ..ir import CSB_Write, CSB_Read, While


# =============================================================================
# EdgeLLMv2（version 20240824）
# =============================================================================

@Tasks.Register("atom.hbm.layer_norm", hbm_accel.EdgeLLMv2)
def LayerNorm_v2(block, args, outputs, device, kvcache=0, rms=0, **attrs):
    Token = args[0].shape[-2]
    DAT_IN_BASE_ADDR = args[0].get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()

    DAT_IN_BASE_ADDR = args[0].get_address()
    LN_WT_BASE_ADDR = args[1].get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    DAT_IN_ONCHIP = attrs.get("DAT_IN_ONCHIP")
    DAT_OUT_ONCHIP = attrs.get("DAT_OUT_ONCHIP")

    Tin = device.base_Tin
    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    MAX_BN_DW = device.MAX_BN_DW
    AXI_DAT_WIDTH = device.AXI_DAT_WIDTH
    log2_AXI_BURST_LEN = device.log2_AXI_BURST_LEN

    Win = Token
    Hin = 1
    CHin = args[0].shape[-1]
    CHout = CHin
    Wout = Win
    Hout = Hin
    Layer_Norm = 1 - rms
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    LN_num_per_AXI_DW = AXI_DAT_WIDTH // (2*MAX_BN_DW)
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout
    if hasattr(args[0], "strides"):
        DAT_IN_LINE_STRIDE = args[0].strides[-2]
        DAT_IN_SURFACE_STRIDE = args[0].strides[-3]
    if hasattr(outputs[0], "strides"):
        DAT_OUT_LINE_STRIDE = outputs[0].strides[-2]
        DAT_OUT_SURFACE_STRIDE = outputs[0].strides[-3]

    ## Hardware Testbench
    CHin = CHin_Padding_with_Tout
    recip_ch = 1 / CHin
    FP20_recip_CH_r = FP32_to_FP20(recip_ch)
    LN_CH_burst_times_minus1=(CHin//LN_num_per_AXI_DW)>>log2_AXI_BURST_LEN
    pixel_in = Win
    Ln_reg_bias = 192
    
    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        DAT_IN_BASE_ADDR = ne.If(kvcache, DAT_IN_ONCHIP, DAT_IN_BASE_ADDR)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        DAT_OUT_BASE_ADDR = ne.If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_BASE_ADDR)

    if onchip:
        onchip = ne.If(kvcache, onchip, 0)
    block += CSB_Write(Ln_reg_bias+2 , LN_WT_BASE_ADDR         )
    block += CSB_Write(Ln_reg_bias+3 , DAT_IN_BASE_ADDR        )
    block += CSB_Write(Ln_reg_bias+4 , DAT_IN_SURFACE_STRIDE   )
    block += CSB_Write(Ln_reg_bias+5 , DAT_IN_LINE_STRIDE      )
    block += CSB_Write(Ln_reg_bias+6 , DAT_OUT_BASE_ADDR       )
    block += CSB_Write(Ln_reg_bias+7 , DAT_OUT_SURFACE_STRIDE  )
    block += CSB_Write(Ln_reg_bias+8 , DAT_OUT_LINE_STRIDE     )
    block += CSB_Write(Ln_reg_bias+9 , (CHin+Tout-1)//Tout     )
    block += CSB_Write(Ln_reg_bias+10, Hin                     )
    block += CSB_Write(Ln_reg_bias+11, Win                     )
    block += CSB_Write(Ln_reg_bias+12, pixel_in                )
    block += CSB_Write(Ln_reg_bias+13, FP20_recip_CH_r         )
    block += CSB_Write(Ln_reg_bias+14, LN_CH_burst_times_minus1)
    block += CSB_Write(Ln_reg_bias+15,               Layer_Norm)
    block += CSB_Write(Ln_reg_bias+16,                   onchip)
    block += CSB_Write(Ln_reg_bias+17,                0b10_0000)
    block += While(CSB_Read(Ln_reg_bias+1) != 1)
