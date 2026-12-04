# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""accel.hbm.pos_emb driver task（按算子分类，2026-11-11 由 mvm_task_lib 重组）。"""

import numpy as np
import math
from ..basic import CSB_Read, CSB_Write, CSB_For, CSB_End, Ceil, Ceil_Padding, Tasks
from ...ne import Var, If, For, Numb, expr_for_hook
from ...clib import FP32_to_FP20
from ... import device


# =============================================================================
# HBM0603（version 20240603）
# =============================================================================

@Tasks.Register("accel.hbm.pos_emb", device.HBM0603)
def PosEmb(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Head = kwargs.get("Head", 1)
    Feature_Head = kwargs["Feature_Head"]
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    POS_IN_BASE_ADDR = kwargs.get("POS_IN_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)
    padding = kwargs.get("padding", 0)
    DAT_IN_ONCHIP = None
    DAT_OUT_ONCHIP = None

    Tin = device.base_Tin
    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    WT_DW = device.MAX_WT_DW
    HBM_AXI_DATA_WIDTH = device.HBM_AXI_DATA_WIDTH
    WT_CH_Tgroup = device.WT_CH_Tgroup
    MAX_WT_DW = device.MAX_WT_DW
    MAX_BN_DW = device.MAX_BN_DW
    HBM_Port = device.HBM_Port
    WT_BRAM_DEPTH = device.WT_BRAM_DEPTH
    AXI_BN_WIDTH = device.AXI_BN_WIDTH
    BN_FIFO_DEP = device.BN_FIFO_DEP
    BN_FIFO_NUM = device.BN_FIFO_NUM
    AXI_DAT_WIDTH = device.AXI_DAT_WIDTH
    log2_AXI_BURST_LEN = device.log2_AXI_BURST_LEN
    MAX_TOKEN = device.MAX_TOKEN
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD

    Dynamic_Token = If(kvcache, 1, Token - last_token)
    Win = Dynamic_Token
    Hin = Head
    CHin = MAX_CH_per_HEAD
    CHout = CHin
    if padding:
        Wout = MAX_TOKEN
    else:
        Wout = Win
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    LN_num_per_AXI_DW = AXI_DAT_WIDTH // (2*MAX_BN_DW)
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout
    POS_HEAD_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*CHin_div_Tout//2
    POS_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN

    ## Hardware Testbench
    PosEmb_reg_bias=192
    feature_in_base=DAT_IN_BASE_ADDR
    if padding:
        feature_out_base=If(kvcache, DAT_OUT_BASE_ADDR+(Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR+last_token*Pixel_Data_Bytes)
    else:
        feature_out_base = DAT_OUT_BASE_ADDR
    PosEmb_in_base=If(kvcache, POS_IN_BASE_ADDR+(Token-1)*Pixel_Data_Bytes, POS_IN_BASE_ADDR+last_token*Pixel_Data_Bytes)

    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        feature_in_base = If(kvcache, DAT_IN_ONCHIP, feature_in_base)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        feature_out_base = If(kvcache, DAT_OUT_ONCHIP, feature_out_base)
    regs = [] 
    CSB_Write(regs, PosEmb_reg_bias+2 ,PosEmb_in_base         )
    CSB_Write(regs, PosEmb_reg_bias+3 ,feature_in_base        )
    CSB_Write(regs, PosEmb_reg_bias+4 ,DAT_IN_HEAD_STRIDE     )
    CSB_Write(regs, PosEmb_reg_bias+5 ,DAT_IN_LINE_STRIDE     )
    CSB_Write(regs, PosEmb_reg_bias+6 ,feature_out_base       )
    CSB_Write(regs, PosEmb_reg_bias+7 ,DAT_OUT_HEAD_STRIDE    )
    CSB_Write(regs, PosEmb_reg_bias+8 ,DAT_OUT_LINE_STRIDE    )
    CSB_Write(regs, PosEmb_reg_bias+9 ,CHin_div_Tout          )
    CSB_Write(regs, PosEmb_reg_bias+10,Dynamic_Token          )
    CSB_Write(regs, PosEmb_reg_bias+11,last_token             )
    CSB_Write(regs, PosEmb_reg_bias+12,Feature_Head           )
    CSB_Write(regs, PosEmb_reg_bias+13,POS_HEAD_STRIDE        )
    CSB_Write(regs, PosEmb_reg_bias+14,POS_LINE_STRIDE        )
    CSB_Write(regs, PosEmb_reg_bias+15,0                      )
    CSB_Write(regs, PosEmb_reg_bias+16,0                      )
    CSB_Write(regs, PosEmb_reg_bias+17,0b00_0100              )
    CSB_Read(regs, PosEmb_reg_bias+1,1)
    return regs


# =============================================================================
# EdgeLLMv2（version 20240824）
# =============================================================================

@Tasks.Register("accel.hbm.pos_emb", device.EdgeLLMv2)
def PosEmb_v2(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Head = kwargs.get("Head", 1)
    Feature_Head = kwargs["Feature_Head"]
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    POS_IN_BASE_ADDR = kwargs.get("POS_IN_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)
    padding = kwargs.get("padding", 0)
    DAT_IN_ONCHIP = kwargs.get("DAT_IN_ONCHIP")
    DAT_OUT_ONCHIP = kwargs.get("DAT_OUT_ONCHIP")

    Tin = device.base_Tin
    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    WT_DW = device.MAX_WT_DW
    HBM_AXI_DATA_WIDTH = device.HBM_AXI_DATA_WIDTH
    WT_CH_Tgroup = device.WT_CH_Tgroup
    MAX_WT_DW = device.MAX_WT_DW
    MAX_BN_DW = device.MAX_BN_DW
    HBM_Port = device.HBM_Port
    WT_BRAM_DEPTH = device.WT_BRAM_DEPTH
    AXI_BN_WIDTH = device.AXI_BN_WIDTH
    BN_FIFO_DEP = device.BN_FIFO_DEP
    BN_FIFO_NUM = device.BN_FIFO_NUM
    AXI_DAT_WIDTH = device.AXI_DAT_WIDTH
    log2_AXI_BURST_LEN = device.log2_AXI_BURST_LEN
    MAX_TOKEN = device.MAX_TOKEN
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD

    Dynamic_Token = If(kvcache, 1, Token - last_token)
    Win = Dynamic_Token
    Hin = Head
    CHin = MAX_CH_per_HEAD
    CHout = CHin
    if padding:
        Wout = MAX_TOKEN
    else:
        Wout = Win
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    LN_num_per_AXI_DW = AXI_DAT_WIDTH // (2*MAX_BN_DW)
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout
    POS_HEAD_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*CHin_div_Tout//2
    POS_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN

    ## Hardware Testbench
    PosEmb_reg_bias=192
    feature_in_base=DAT_IN_BASE_ADDR
    if padding:
        feature_out_base=If(kvcache, DAT_OUT_BASE_ADDR+(Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR+last_token*Pixel_Data_Bytes)
    else:
        feature_out_base = DAT_OUT_BASE_ADDR
    PosEmb_in_base=If(kvcache, POS_IN_BASE_ADDR+(Token-1)*Pixel_Data_Bytes, POS_IN_BASE_ADDR+last_token*Pixel_Data_Bytes)

    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        feature_in_base = If(kvcache, DAT_IN_ONCHIP, feature_in_base)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        feature_out_base = If(kvcache, DAT_OUT_ONCHIP, feature_out_base)

    if onchip:
        onchip = If(kvcache, onchip, 0)
    regs = [] 
    CSB_Write(regs, PosEmb_reg_bias+2 ,PosEmb_in_base         )
    CSB_Write(regs, PosEmb_reg_bias+3 ,feature_in_base        )
    CSB_Write(regs, PosEmb_reg_bias+4 ,DAT_IN_HEAD_STRIDE     )
    CSB_Write(regs, PosEmb_reg_bias+5 ,DAT_IN_LINE_STRIDE     )
    CSB_Write(regs, PosEmb_reg_bias+6 ,feature_out_base       )
    CSB_Write(regs, PosEmb_reg_bias+7 ,DAT_OUT_HEAD_STRIDE    )
    CSB_Write(regs, PosEmb_reg_bias+8 ,DAT_OUT_LINE_STRIDE    )
    CSB_Write(regs, PosEmb_reg_bias+9 ,CHin_div_Tout          )
    CSB_Write(regs, PosEmb_reg_bias+10,Dynamic_Token          )
    CSB_Write(regs, PosEmb_reg_bias+11,last_token             )
    CSB_Write(regs, PosEmb_reg_bias+12,Feature_Head           )
    CSB_Write(regs, PosEmb_reg_bias+13,POS_HEAD_STRIDE        )
    CSB_Write(regs, PosEmb_reg_bias+14,POS_LINE_STRIDE        )
    CSB_Write(regs, PosEmb_reg_bias+15,0                      )
    CSB_Write(regs, PosEmb_reg_bias+16,onchip                 )
    CSB_Write(regs, PosEmb_reg_bias+17,0b00_0100              )
    CSB_Read(regs, PosEmb_reg_bias+1,1)
    return regs
