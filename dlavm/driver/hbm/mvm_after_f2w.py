# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""accel.hbm.mvm_afterF2W driver task（按算子分类，2026-11-11 由 mvm_task_lib 重组）。分节 = 交付版本升序。"""

import numpy as np
import math
from ..basic import CSB_Read, CSB_Write, CSB_For, CSB_End, Ceil, Ceil_Padding, Tasks
from ...ne import Var, If, For, Numb, expr_for_hook
from ...clib import FP32_to_FP20
from ... import device


# =============================================================================
# HBM0603（version 20240603）
# =============================================================================

@Tasks.Register("accel.hbm.mvm_afterF2W", device.HBM0603)
def MVM_afterF2W(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Head = kwargs.get("Head", 1)
    Feature_Head = kwargs["Feature_Head"]
    Weight_Head = kwargs["Weight_Head"]
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    WT_BASE_ADDR = kwargs.get("WT_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)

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
    MIN_WT_HEAD = device.MIN_WT_HEAD

    Win = If(kvcache, 1, Token - last_token)
    Hin = Head
    CHin = Token
    CHout = MAX_CH_per_HEAD
    Wout = If(kvcache, 1, Token - last_token)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    WET_IN_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WET_IN_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    Dynamic_Token = If(kvcache, 1, Token - last_token)
    Feature_Repeat_times_minus1=Feature_Head//MIN_WT_HEAD-1
    Head_Cfg = (Feature_Head // Weight_Head - 1) * 256 * 256 + Feature_Head * 256 + Weight_Head
    reg_bias = 192

    regs = []
    CSB_Write(regs, reg_bias+2 , WT_BASE_ADDR               )
    CSB_Write(regs, reg_bias+3 , feature_in_base            )
    CSB_Write(regs, reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+5 , DAT_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+6 , feature_out_base           )
    CSB_Write(regs, reg_bias+7 , DAT_OUT_HEAD_STRIDE        )
    CSB_Write(regs, reg_bias+8 , DAT_OUT_LINE_STRIDE        )
    CSB_Write(regs, reg_bias+9 , WET_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+10, WET_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+11, (Token+Tout-1)//Tout       )
    CSB_Write(regs, reg_bias+12, Token                      )
    CSB_Write(regs, reg_bias+13, Dynamic_Token              )
    CSB_Write(regs, reg_bias+14, (CHout+Tout-1)//Tout       ) # CHout_div_Tout
    CSB_Write(regs, reg_bias+15, Head_Cfg                   )
    CSB_Write(regs, reg_bias+16, 0                          )
    CSB_Write(regs, reg_bias+17, 0b00_0001                  )
    CSB_Read(regs, reg_bias+1,1)
    return regs


# =============================================================================
# HBM0720（version 20240720；def 加 _v0720）
# =============================================================================

@Tasks.Register("accel.hbm.mvm_afterF2W", device.HBM0720)
def MVM_afterF2W_v0720(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Head = kwargs.get("Head", 1)
    Feature_Head = kwargs["Feature_Head"]
    Weight_Head = kwargs["Weight_Head"]
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    WT_BASE_ADDR = kwargs.get("WT_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)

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
    MIN_WT_HEAD = device.MIN_WT_HEAD

    Win = If(kvcache, 1, Token - last_token)
    Hin = Head
    CHin = Token
    CHout = MAX_CH_per_HEAD
    Wout = If(kvcache, 1, Token - last_token)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    WET_IN_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WET_IN_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    Dynamic_Token = If(kvcache, 1, Token - last_token)
    Feature_Repeat_times_minus1=Feature_Head//MIN_WT_HEAD-1
    Head_Cfg = (Feature_Head // Weight_Head - 1) * 256 * 256 + Feature_Head * 256 + Weight_Head
    reg_bias = 192

    regs = []
    CSB_Write(regs, reg_bias+2 , WT_BASE_ADDR               )
    CSB_Write(regs, reg_bias+3 , feature_in_base            )
    CSB_Write(regs, reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+5 , DAT_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+6 , feature_out_base           )
    CSB_Write(regs, reg_bias+7 , DAT_OUT_HEAD_STRIDE        )
    CSB_Write(regs, reg_bias+8 , DAT_OUT_LINE_STRIDE        )
    CSB_Write(regs, reg_bias+9 , WET_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+10, WET_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+11, Token                      )
    CSB_Write(regs, reg_bias+12, Token                      )
    CSB_Write(regs, reg_bias+13, Dynamic_Token              )
    CSB_Write(regs, reg_bias+14, (CHout+Tout-1)//Tout       ) # CHout_div_Tout
    CSB_Write(regs, reg_bias+15, Head_Cfg                   )
    CSB_Write(regs, reg_bias+16, 0                          )
    CSB_Write(regs, reg_bias+17, 0b00_0001                  )
    CSB_Read(regs, reg_bias+1,1)
    return regs


# =============================================================================
# EdgeLLMv1（version 20240725；def 加 _v0725）
# =============================================================================

@Tasks.Register("accel.hbm.mvm_afterF2W", device.EdgeLLMv1)
def MVM_afterF2W_v0725(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Head = kwargs.get("Head", 1)
    Feature_Head = kwargs["Feature_Head"]
    Weight_Head = kwargs["Weight_Head"]
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    WT_BASE_ADDR = kwargs.get("WT_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)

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
    MIN_WT_HEAD = device.MIN_WT_HEAD

    Win = If(kvcache, 1, Token - last_token)
    Hin = Head
    CHin = Token
    CHout = MAX_CH_per_HEAD
    Wout = If(kvcache, 1, Token - last_token)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    WET_IN_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WET_IN_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    Dynamic_Token = If(kvcache, 1, Token - last_token)
    Feature_Repeat_times_minus1=Feature_Head//MIN_WT_HEAD-1
    Head_Cfg = (Feature_Head // Weight_Head - 1) * 256 * 256 + Feature_Head * 256 + Weight_Head
    reg_bias = 192

    regs = []
    CSB_Write(regs, reg_bias+2 , WT_BASE_ADDR               )
    CSB_Write(regs, reg_bias+3 , feature_in_base            )
    CSB_Write(regs, reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+5 , DAT_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+6 , feature_out_base           )
    CSB_Write(regs, reg_bias+7 , DAT_OUT_HEAD_STRIDE        )
    CSB_Write(regs, reg_bias+8 , DAT_OUT_LINE_STRIDE        )
    CSB_Write(regs, reg_bias+9 , WET_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+10, WET_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+11, CHout                      )
    CSB_Write(regs, reg_bias+12, Token                      )
    CSB_Write(regs, reg_bias+13, Dynamic_Token              )
    CSB_Write(regs, reg_bias+14, 0x3c00                     )
    CSB_Write(regs, reg_bias+15, Head_Cfg                   )
    CSB_Write(regs, reg_bias+16, 0                          )
    CSB_Write(regs, reg_bias+17, 0b00_0001                  )
    CSB_Read(regs, reg_bias+1,1)
    return regs


# =============================================================================
# EdgeLLMv2（version 20240824；def 加 _v0824）
# =============================================================================

@Tasks.Register("accel.hbm.mvm_afterF2W", device.EdgeLLMv2)
def MVM_afterF2W_v0824(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Head = kwargs.get("Head", 1)
    Feature_Head = kwargs["Feature_Head"]
    Weight_Head = kwargs["Weight_Head"]
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    WT_BASE_ADDR = kwargs.get("WT_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)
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
    MIN_WT_HEAD = device.MIN_WT_HEAD

    Win = If(kvcache, 1, Token - last_token)
    Hin = Head
    CHin = Token
    CHout = MAX_CH_per_HEAD
    Wout = If(kvcache, 1, Token - last_token)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    WET_IN_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WET_IN_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    Dynamic_Token = If(kvcache, 1, Token - last_token)
    Feature_Repeat_times_minus1=Feature_Head//MIN_WT_HEAD-1
    Head_Cfg = (Feature_Head // Weight_Head - 1) * 256 * 256 + Feature_Head * 256 + Weight_Head
    reg_bias = 192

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
    CSB_Write(regs, reg_bias+2 , WT_BASE_ADDR               )
    CSB_Write(regs, reg_bias+3 , feature_in_base            )
    CSB_Write(regs, reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+5 , DAT_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+6 , feature_out_base           )
    CSB_Write(regs, reg_bias+7 , DAT_OUT_HEAD_STRIDE        )
    CSB_Write(regs, reg_bias+8 , DAT_OUT_LINE_STRIDE        )
    CSB_Write(regs, reg_bias+9 , WET_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+10, WET_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+11, CHout                      )
    CSB_Write(regs, reg_bias+12, Token                      )
    CSB_Write(regs, reg_bias+13, Dynamic_Token              )
    CSB_Write(regs, reg_bias+14, 0x3c00                     )
    CSB_Write(regs, reg_bias+15, Head_Cfg                   )
    CSB_Write(regs, reg_bias+16, 0                          )
    CSB_Write(regs, reg_bias+17, 0b00_0001                  )
    CSB_Read(regs, reg_bias+1,1)
    return regs
