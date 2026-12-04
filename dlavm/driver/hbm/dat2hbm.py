# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""accel.hbm.dat2hbm driver task（2026-11-11 由 tasks_hbm0912 重组；def 去 _Task_0912 日期后缀）。"""

import numpy as np
import math
from ..basic import CSB_Read, CSB_Write, CSB_For, CSB_End, Ceil, Ceil_Padding, Tasks
from ...ne import Var, If, For, Numb, expr_for_hook
from ...clib import FP32_to_FP20
from ... import device


# =============================================================================
# HBM0912（version 20240912）
# =============================================================================

@Tasks.Register("accel.hbm.dat2hbm", device.HBM0912)
def Dat2HBM(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    trp = kwargs["trp"]
    last_token = kwargs.get("last_token", 0)
    kvcache = kwargs.get("kvcache", 0)
    Feature_Head = kwargs.get("Feature_Head", 1)
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    log2_WT_base_addr_Bank_Step = kwargs.get("log2_WT_base_addr_Bank_Step", 28)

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
    Hin = Feature_Head
    CHin = MAX_CH_per_HEAD
    CHout = MAX_CH_per_HEAD
    Wout = If(kvcache, 1, Token - last_token)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * CHin_div_Tout
    WT_OUT_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    Dynamic_Token = If(kvcache, 1, Token - last_token)
    reg_bias = 192

    regs = []
    CSB_Write(regs, reg_bias+3 , feature_in_base            )
    CSB_Write(regs, reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+5 , DAT_IN_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+6 , feature_out_base           )
    CSB_Write(regs, reg_bias+7 , WT_OUT_HEAD_STRIDE         )
    CSB_Write(regs, reg_bias+8 , WT_OUT_LINE_STRIDE         )
    CSB_Write(regs, reg_bias+9 , log2_WT_base_addr_Bank_Step)
    CSB_Write(regs, reg_bias+10, last_token                 )
    CSB_Write(regs, reg_bias+11, Token-last_token           )
    CSB_Write(regs, reg_bias+12, Feature_Head               )
    CSB_Write(regs, reg_bias+13, CHin_div_Tout              )
    CSB_Write(regs, reg_bias+14, trp                        )
    CSB_Write(regs, reg_bias+15, 0                          )
    CSB_Write(regs, reg_bias+16, 0                          )
    CSB_Write(regs, reg_bias+17, 0b100_0000                 )
    CSB_Read(regs, reg_bias+1,1)
    return regs
