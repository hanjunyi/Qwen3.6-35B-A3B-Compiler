# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom.hbm.dat2hbm compute task（按算子分类，2026-11-11 重组；def 去 _Task_0912 日期后缀）。"""

import math
import numpy as np
from dlavm import ne
from ...clib import FP32_to_FP20
from ...device import hbm_accel
from ..basic import Tasks
from .. import ir
from ..ir import CSB_Write, CSB_Read, While


# =============================================================================
# HBM0912（version 20240912，原 tasks_hbm_base）
# =============================================================================

@Tasks.Register("atom.hbm.dat2hbm", hbm_accel.HBM0912)
def Dat2HBM(block, args, outputs, device, last_token=0, trp=0, **attrs):
    Token = args[0].shape[-2]
    Feature_Head = args[0].shape[0]
    DAT_IN_BASE_ADDR = args[0].get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    log2_WT_base_addr_Bank_Step = attrs.get("log2_WT_base_addr_Bank_Step", 28)

    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    MAX_TOKEN, HBM_Port = device.MAX_TOKEN, device.HBM_Port
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD

    Win = Token
    CHin = MAX_CH_per_HEAD
    CHout = MAX_CH_per_HEAD
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * CHin_div_Tout
    WT_OUT_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout
    if hasattr(args[0], "strides"):
        DAT_IN_LINE_STRIDE = args[0].strides[-2]
        DAT_IN_HEAD_STRIDE = args[0].strides[-4]
    if hasattr(outputs[0], "strides"):
        WT_OUT_LINE_STRIDE = outputs[0].strides[-2]
        WT_OUT_HEAD_STRIDE = outputs[0].strides[-4]

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR + last_token / HBM_Port * Pixel_Data_Bytes
    reg_bias = 192

    block += CSB_Write(reg_bias+3 , feature_in_base            )
    block += CSB_Write(reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+5 , DAT_IN_LINE_STRIDE         )
    block += CSB_Write(reg_bias+6 , feature_out_base           )
    block += CSB_Write(reg_bias+7 , WT_OUT_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+8 , WT_OUT_LINE_STRIDE         )
    block += CSB_Write(reg_bias+9 , log2_WT_base_addr_Bank_Step)
    block += CSB_Write(reg_bias+10, last_token                 )
    block += CSB_Write(reg_bias+11, Token                      )
    block += CSB_Write(reg_bias+12, Feature_Head               )
    block += CSB_Write(reg_bias+13, CHin_div_Tout              )
    block += CSB_Write(reg_bias+14, trp                        )
    block += CSB_Write(reg_bias+15, 0                          )
    block += CSB_Write(reg_bias+16, 0                          )
    block += CSB_Write(reg_bias+17, 0b100_0000                 )
    block += While(CSB_Read(reg_bias+1) != 1)


# =============================================================================
# HBM1128（version 20241128，原 tasks_hbm1128；def 加 _v1128）
# =============================================================================

@Tasks.Register("atom.hbm.dat2hbm", hbm_accel.HBM1128)
def Dat2HBM_v1128(block, args, outputs, device, last_token=0, trp=0, **attrs):
    Token = args[0].shape[-2]
    Feature_Head = args[0].shape[0]
    DAT_IN_BASE_ADDR = args[0].get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    log2_WT_base_addr_Bank_Step = attrs.get("log2_WT_base_addr_Bank_Step", 28)

    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    MAX_TOKEN, HBM_Port = device.MAX_TOKEN, device.HBM_Port
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD

    Win = Token
    CHin = MAX_CH_per_HEAD
    CHout = MAX_CH_per_HEAD
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)
    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * CHin_div_Tout
    WT_OUT_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * CHout_div_Tout
    if hasattr(args[0], "strides"):
        DAT_IN_LINE_STRIDE = args[0].strides[-2]
        DAT_IN_HEAD_STRIDE = args[0].strides[-4]
    if hasattr(outputs[0], "strides"):
        WT_OUT_LINE_STRIDE = outputs[0].strides[-2]
        WT_OUT_HEAD_STRIDE = outputs[0].strides[-4]

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    reg_bias = 192

    block += CSB_Write(reg_bias+3 , feature_in_base            )
    block += CSB_Write(reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+5 , DAT_IN_LINE_STRIDE         )
    block += CSB_Write(reg_bias+6 , feature_out_base           )
    block += CSB_Write(reg_bias+7 , WT_OUT_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+8 , WT_OUT_LINE_STRIDE         )
    block += CSB_Write(reg_bias+9 , log2_WT_base_addr_Bank_Step)
    block += CSB_Write(reg_bias+10, last_token                 )
    block += CSB_Write(reg_bias+11, Token                      )
    block += CSB_Write(reg_bias+12, Feature_Head               )
    block += CSB_Write(reg_bias+13, CHin_div_Tout              )
    block += CSB_Write(reg_bias+14, trp                        )
    block += CSB_Write(reg_bias+15, 0                          )
    block += CSB_Write(reg_bias+16, 0                          )
    block += CSB_Write(reg_bias+17, 0b100_0000                 )
    block += While(CSB_Read(reg_bias+1) != 1)
