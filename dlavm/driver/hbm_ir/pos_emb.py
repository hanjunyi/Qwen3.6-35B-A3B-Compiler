# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom.hbm.pos_emb compute task（2026-11-11 由 tasks_hbm_base 重组）。"""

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

@Tasks.Register("atom.hbm.pos_emb", hbm_accel.EdgeLLMv2)
def PosEmb_v2(block, args, outputs, device, kvcache=0, last_token=0, **attrs):
    Token = args[0].shape[-2]
    Feature_Head = args[0].shape[0]
    DAT_IN_BASE_ADDR = args[0].get_address()
    POS_IN_BASE_ADDR = args[1].get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    DAT_IN_ONCHIP = attrs.get("DAT_IN_ONCHIP")
    DAT_OUT_ONCHIP = attrs.get("DAT_OUT_ONCHIP")

    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    MAX_TOKEN = device.MAX_TOKEN
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD

    Dynamic_Token = Token
    Win = Dynamic_Token
    Hin = 1
    CHin = MAX_CH_per_HEAD
    CHout = CHin
    Wout = Win
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout
    POS_HEAD_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*CHin_div_Tout//2
    POS_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
    if hasattr(args[0], "strides"):
        DAT_IN_LINE_STRIDE = args[0].strides[-2]
        DAT_IN_HEAD_STRIDE = args[0].strides[-4]
    if hasattr(outputs[0], "strides"):
        DAT_OUT_LINE_STRIDE = outputs[0].strides[-2]
        DAT_OUT_HEAD_STRIDE = outputs[0].strides[-4]

    ## Hardware Testbench
    PosEmb_reg_bias=192
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base = DAT_OUT_BASE_ADDR
    PosEmb_in_base=POS_IN_BASE_ADDR+last_token*Pixel_Data_Bytes

    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        feature_in_base = ne.If(kvcache, DAT_IN_ONCHIP, feature_in_base)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        feature_out_base = ne.If(kvcache, DAT_OUT_ONCHIP, feature_out_base)

    if onchip:
        onchip = ne.If(kvcache, onchip, 0)

    block += CSB_Write(PosEmb_reg_bias+2 ,PosEmb_in_base         )
    block += CSB_Write(PosEmb_reg_bias+3 ,feature_in_base        )
    block += CSB_Write(PosEmb_reg_bias+4 ,DAT_IN_HEAD_STRIDE     )
    block += CSB_Write(PosEmb_reg_bias+5 ,DAT_IN_LINE_STRIDE     )
    block += CSB_Write(PosEmb_reg_bias+6 ,feature_out_base       )
    block += CSB_Write(PosEmb_reg_bias+7 ,DAT_OUT_HEAD_STRIDE    )
    block += CSB_Write(PosEmb_reg_bias+8 ,DAT_OUT_LINE_STRIDE    )
    block += CSB_Write(PosEmb_reg_bias+9 ,CHin_div_Tout          )
    block += CSB_Write(PosEmb_reg_bias+10,Dynamic_Token          )
    block += CSB_Write(PosEmb_reg_bias+11,last_token             )
    block += CSB_Write(PosEmb_reg_bias+12,Feature_Head           )
    block += CSB_Write(PosEmb_reg_bias+13,POS_HEAD_STRIDE        )
    block += CSB_Write(PosEmb_reg_bias+14,POS_LINE_STRIDE        )
    block += CSB_Write(PosEmb_reg_bias+15,0                      )
    block += CSB_Write(PosEmb_reg_bias+16,onchip                 )
    block += CSB_Write(PosEmb_reg_bias+17,0b00_0100              )
    block += While(CSB_Read(PosEmb_reg_bias+1) != 1)
