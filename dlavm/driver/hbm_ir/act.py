# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom.hbm.act compute task（2026-11-11 由 tasks_hbm_base 重组）。"""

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

@Tasks.Register("atom.hbm.act", hbm_accel.EdgeLLMv2)
def ACT_v2(block, args, outputs, device, kvcache=0, last_token=0, **attrs):
    Token = args[0].shape[-2]
    DAT_IN_BASE_ADDR = args[0].get_address()
    WT_BASE_ADDR = args[1].get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    DAT_IN_ONCHIP = attrs.get("DAT_IN_ONCHIP")
    DAT_OUT_ONCHIP = attrs.get("DAT_OUT_ONCHIP")

    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes

    Win = Token
    Hin = 1
    CHin = args[0].shape[-1]
    CHout = CHin
    Wout = Win
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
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
    parameters_base = WT_BASE_ADDR
    pixel_in = Win
    act_reg_bias = 192

    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        DAT_IN_BASE_ADDR = ne.If(kvcache, DAT_IN_ONCHIP, DAT_IN_BASE_ADDR)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        DAT_OUT_BASE_ADDR = ne.If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_BASE_ADDR)

    if onchip:
        onchip = ne.If(kvcache, onchip, 0)
    
    block += CSB_Write(act_reg_bias+2 , parameters_base         )
    block += CSB_Write(act_reg_bias+3 , DAT_IN_BASE_ADDR        )
    block += CSB_Write(act_reg_bias+4 , DAT_IN_SURFACE_STRIDE   )
    block += CSB_Write(act_reg_bias+5 , DAT_IN_LINE_STRIDE      )
    block += CSB_Write(act_reg_bias+6 , DAT_OUT_BASE_ADDR       )
    block += CSB_Write(act_reg_bias+7 , DAT_OUT_SURFACE_STRIDE  )
    block += CSB_Write(act_reg_bias+8 , DAT_OUT_LINE_STRIDE     )
    block += CSB_Write(act_reg_bias+9 , CHout_div_Tout          )
    block += CSB_Write(act_reg_bias+10, Hin                     )
    block += CSB_Write(act_reg_bias+11, Win                     )
    block += CSB_Write(act_reg_bias+12, pixel_in                )
    block += CSB_Write(act_reg_bias+13, CHout_div_Tout          )
    block += CSB_Write(act_reg_bias+14, CHout                   )
    block += CSB_Write(act_reg_bias+15, 0                       )
    block += CSB_Write(act_reg_bias+16, onchip                  )
    block += CSB_Write(act_reg_bias+17,                0b01_0000)
    block += While(CSB_Read(act_reg_bias+1) != 1)
