# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""accel.hbm.eleminatewise driver task（按算子分类，2026-11-11 由 mvm_task_lib 重组；op 名沿用历史拼写）。"""

import numpy as np
import math
from ..basic import CSB_Read, CSB_Write, CSB_For, CSB_End, Ceil, Ceil_Padding, Tasks
from ...ne import Var, If, For, Numb, expr_for_hook
from ...clib import FP32_to_FP20
from ... import device


# =============================================================================
# HBM0603（version 20240603）
# =============================================================================

@Tasks.Register("accel.hbm.eleminatewise", device.HBM0603)
def EleminateWise(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Mode = kwargs["Mode"]
    Width_in = kwargs["Width_in"]
    A_DAT_IN_BASE_ADDR = None
    B_DAT_IN_BASE_ADDR = None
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

    Win = If(kvcache, 1, Token - last_token)
    Hin = 1
    CHin = Width_in
    CHout = CHin
    Wout = kwargs.get("Wout", Win)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    LN_num_per_AXI_DW = AXI_DAT_WIDTH // (2*MAX_BN_DW)
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout

    ## Hardware Testbench
    Elementwise_reg_bias = 128
    
    regs = []
    CSB_Write(regs, Elementwise_reg_bias+2 , Mode         )
    CSB_Write(regs, Elementwise_reg_bias+3 , A_DAT_IN_BASE_ADDR      )
    CSB_Write(regs, Elementwise_reg_bias+4 , DAT_IN_SURFACE_STRIDE   )
    CSB_Write(regs, Elementwise_reg_bias+5 , DAT_IN_LINE_STRIDE      )
    CSB_Write(regs, Elementwise_reg_bias+6 , DAT_OUT_BASE_ADDR       )
    CSB_Write(regs, Elementwise_reg_bias+7 , DAT_OUT_SURFACE_STRIDE  )
    CSB_Write(regs, Elementwise_reg_bias+8 , DAT_OUT_LINE_STRIDE     )
    CSB_Write(regs, Elementwise_reg_bias+9 , (CHin+Tout-1)//Tout     )
    CSB_Write(regs, Elementwise_reg_bias+10, Hin                     )
    CSB_Write(regs, Elementwise_reg_bias+11, Win                     )
    CSB_Write(regs, Elementwise_reg_bias+12, B_DAT_IN_BASE_ADDR      )
    CSB_Write(regs, Elementwise_reg_bias+13,                        0)
    CSB_Write(regs, Elementwise_reg_bias+14,                0b00_0001)
    CSB_Read(regs, Elementwise_reg_bias+1, 1)
    return regs


# =============================================================================
# EdgeLLMv2（version 20240824）
# =============================================================================

@Tasks.Register("accel.hbm.eleminatewise", device.EdgeLLMv2)
def EleminateWise_v2(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    Mode = kwargs["Mode"]
    Width_in = kwargs["Width_in"]
    A_DAT_IN_BASE_ADDR = kwargs.get("A_DAT_IN_BASE_ADDR")
    B_DAT_IN_BASE_ADDR = kwargs.get("B_DAT_IN_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    last_token = kwargs.get("last_token", 0)
    A_DAT_IN_ONCHIP = kwargs.get("A_DAT_IN_ONCHIP")
    B_DAT_IN_ONCHIP = kwargs.get("B_DAT_IN_ONCHIP")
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

    Win = If(kvcache, 1, Token - last_token)
    Hin = 1
    CHin = Width_in
    CHout = CHin
    Wout = kwargs.get("Wout", Win)
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    CHin_Padding_with_Tout = CHin_div_Tout * Tout
    LN_num_per_AXI_DW = AXI_DAT_WIDTH // (2*MAX_BN_DW)
    Tin_div_Tout = (Tin + Tout - 1) // Tout
    CHout_Padding = CHout_div_Tout * Tout
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout

    ## Hardware Testbench
    Elementwise_reg_bias = 128

    onchip = 0
    if A_DAT_IN_ONCHIP is not None:
        onchip += 0b1
        A_DAT_IN_BASE_ADDR = If(kvcache, A_DAT_IN_ONCHIP, A_DAT_IN_BASE_ADDR)
        B_DAT_IN_BASE_ADDR = If(kvcache, B_DAT_IN_ONCHIP, B_DAT_IN_BASE_ADDR)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        DAT_OUT_BASE_ADDR = If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_BASE_ADDR)

    if onchip:
        onchip = If(kvcache, onchip, 0)
    regs = []
    CSB_Write(regs, Elementwise_reg_bias+2 , Mode         )
    CSB_Write(regs, Elementwise_reg_bias+3 , A_DAT_IN_BASE_ADDR      )
    CSB_Write(regs, Elementwise_reg_bias+4 , DAT_IN_SURFACE_STRIDE   )
    CSB_Write(regs, Elementwise_reg_bias+5 , DAT_IN_LINE_STRIDE      )
    CSB_Write(regs, Elementwise_reg_bias+6 , DAT_OUT_BASE_ADDR       )
    CSB_Write(regs, Elementwise_reg_bias+7 , DAT_OUT_SURFACE_STRIDE  )
    CSB_Write(regs, Elementwise_reg_bias+8 , DAT_OUT_LINE_STRIDE     )
    CSB_Write(regs, Elementwise_reg_bias+9 , (CHin+Tout-1)//Tout     )
    CSB_Write(regs, Elementwise_reg_bias+10, Hin                     )
    CSB_Write(regs, Elementwise_reg_bias+11, Win                     )
    CSB_Write(regs, Elementwise_reg_bias+12, B_DAT_IN_BASE_ADDR      )
    CSB_Write(regs, Elementwise_reg_bias+13,                   onchip)
    CSB_Write(regs, Elementwise_reg_bias+14,                0b00_0001)
    CSB_Read(regs, Elementwise_reg_bias+1, 1)
    return regs
