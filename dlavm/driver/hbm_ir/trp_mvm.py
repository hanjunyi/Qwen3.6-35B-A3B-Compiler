# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom.hbm.trp_mvm compute task（按算子分类，2026-11-11 重组；def 去 _task_0912 日期后缀）。"""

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

@Tasks.Register("atom.hbm.trp_mvm", hbm_accel.HBM0912)
def MVM_afterTRP(block, args, outputs, device, kvcache=0, last_token=0, **attrs):
    data, weight = args
    Token = data.shape[-2]
    Feature_Head = data.shape[0]
    Weight_Head = weight.shape[0]
    DAT_IN_BASE_ADDR = data.get_address()
    WT_BASE_ADDR = weight.get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    DAT_IN_ONCHIP = attrs.get("DAT_IN_ONCHIP")
    DAT_OUT_ONCHIP = attrs.get("DAT_OUT_ONCHIP")
    log2_WT_base_addr_Bank_Step = attrs.get("log2_WT_base_addr_Bank_Step", 28)

    Tin = device.base_Tin
    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    MAX_TOKEN = device.MAX_TOKEN
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD

    Dynamic_Token = Token
    Win = Dynamic_Token
    Hin = 1
    CHin = MAX_CH_per_HEAD
    CHout = Token + last_token
    Wout = Win
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)

    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    WET_IN_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WET_IN_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * ((MAX_CH_per_HEAD + Tout - 1) // Tout) 
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout
    if hasattr(args[0], "strides"):
        DAT_IN_LINE_STRIDE = args[0].strides[-2]
        DAT_IN_HEAD_STRIDE = args[0].strides[-4]
    if hasattr(args[1], "strides"):
        WET_IN_LINE_STRIDE = args[1].strides[-2]
        WET_IN_HEAD_STRIDE = args[1].strides[-4]
    if hasattr(outputs[0], "strides"):
        DAT_OUT_LINE_STRIDE = outputs[0].strides[-2]
        DAT_OUT_HEAD_STRIDE = outputs[0].strides[-4]

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    recip_ch = np.array([1/math.sqrt(CHin),], dtype="float16")
    FP16_rsqrt = np.frombuffer(recip_ch.tobytes(), dtype="uint16")[0]
    Head_Cfg = (Feature_Head // Weight_Head - 1) * 256 * 256 + Feature_Head * 256 + Weight_Head
    reg_14 = int(FP16_rsqrt) + (log2_WT_base_addr_Bank_Step << 16)
    reg_bias = 192

    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        feature_in_base = ne.If(kvcache, DAT_IN_ONCHIP, feature_in_base)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        feature_out_base = ne.If(kvcache, DAT_OUT_ONCHIP, feature_out_base)

    if onchip:
        onchip = ne.If(kvcache, onchip, 0)
    block += CSB_Write(reg_bias+2 , WT_BASE_ADDR               )
    block += CSB_Write(reg_bias+3 , feature_in_base            )
    block += CSB_Write(reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+5 , DAT_IN_LINE_STRIDE         )
    block += CSB_Write(reg_bias+6 , feature_out_base           )
    block += CSB_Write(reg_bias+7 , DAT_OUT_HEAD_STRIDE        )
    block += CSB_Write(reg_bias+8 , DAT_OUT_LINE_STRIDE        )
    block += CSB_Write(reg_bias+9 , WET_IN_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+10, WET_IN_LINE_STRIDE         )
    block += CSB_Write(reg_bias+11, CHin                       )
    block += CSB_Write(reg_bias+12, CHout                      )
    block += CSB_Write(reg_bias+13, Dynamic_Token              )
    block += CSB_Write(reg_bias+14, reg_14                     )
    block += CSB_Write(reg_bias+15, Head_Cfg                   )
    block += CSB_Write(reg_bias+16, onchip                     )
    block += CSB_Write(reg_bias+17, 0b00_0010                  )
    block += While(CSB_Read(reg_bias+1) != 1)


# =============================================================================
# HBM1128（version 20241128，原 tasks_hbm1128；def 加 _v1128）
# =============================================================================

@Tasks.Register("atom.hbm.trp_mvm", hbm_accel.HBM1128)
def MVM_afterTRP_v1128(block, args, outputs, device, kvcache=0, last_token=0, **attrs):
    data, weight = args
    Token = data.shape[-2]
    Feature_Head = data.shape[0]
    Weight_Head = weight.shape[0]
    DAT_IN_BASE_ADDR = data.get_address()
    WT_BASE_ADDR = weight.get_address()
    DAT_OUT_BASE_ADDR = outputs[0].get_address()
    DAT_IN_ONCHIP = attrs.get("DAT_IN_ONCHIP")
    DAT_OUT_ONCHIP = attrs.get("DAT_OUT_ONCHIP")
    log2_WT_base_addr_Bank_Step = attrs.get("log2_WT_base_addr_Bank_Step", 28)

    Tin = device.base_Tin
    Tout = device.Tout
    Pixel_Data_Bytes = device.Pixel_Data_Bytes
    MAX_TOKEN = device.MAX_TOKEN
    MAX_CH_per_HEAD = device.MAX_CH_per_HEAD
    sCONV_OUT_DW = device.sCONV_OUT_DW

    Dynamic_Token = Token
    Total_Token = weight.shape[-2]
    Win = Dynamic_Token
    Hin = 1
    CHin = MAX_CH_per_HEAD
    CHout = Token + last_token
    Wout = Win
    Hout = Hin
    CHout_div_Tout = ((CHout + Tout - 1) // Tout)
    CHin_div_Tout = ((CHin + Tout - 1) // Tout)

    DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
    DAT_IN_HEAD_STRIDE = Pixel_Data_Bytes * Win * Hin * CHin_div_Tout
    WET_IN_LINE_STRIDE = Pixel_Data_Bytes * MAX_TOKEN
    WET_IN_HEAD_STRIDE = Pixel_Data_Bytes * MAX_TOKEN * ((MAX_CH_per_HEAD + Tout - 1) // Tout) 
    DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
    DAT_OUT_HEAD_STRIDE = Pixel_Data_Bytes * Wout * Hout * CHout_div_Tout
    if hasattr(args[0], "strides"):
        DAT_IN_LINE_STRIDE = args[0].strides[-2]
        DAT_IN_HEAD_STRIDE = args[0].strides[-4]
    if hasattr(args[1], "strides"):
        WET_IN_LINE_STRIDE = args[1].strides[-2]
        WET_IN_HEAD_STRIDE = args[1].strides[-4]
    if hasattr(outputs[0], "strides"):
        DAT_OUT_LINE_STRIDE = outputs[0].strides[-2]
        DAT_OUT_HEAD_STRIDE = outputs[0].strides[-4]

    # Hardware Testbench
    feature_in_base=DAT_IN_BASE_ADDR
    feature_out_base=DAT_OUT_BASE_ADDR
    Head_Cfg = (Feature_Head // Weight_Head - 1) * 256 * 256 + Feature_Head * 256 + Weight_Head
    reg_14 = FP32_to_FP20(1/math.sqrt(CHin)) + (log2_WT_base_addr_Bank_Step << sCONV_OUT_DW)
    reg_bias = 192

    onchip = 0
    if DAT_IN_ONCHIP is not None:
        onchip += 0b1
        feature_in_base = ne.If(kvcache, DAT_IN_ONCHIP, feature_in_base)
    if DAT_OUT_ONCHIP is not None:
        onchip += 0b10
        feature_out_base = ne.If(kvcache, DAT_OUT_ONCHIP, feature_out_base)

    if onchip:
        onchip = ne.If(kvcache, onchip, 0)
    block += CSB_Write(reg_bias+2 , WT_BASE_ADDR               )
    block += CSB_Write(reg_bias+3 , feature_in_base            )
    block += CSB_Write(reg_bias+4 , DAT_IN_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+5 , DAT_IN_LINE_STRIDE         )
    block += CSB_Write(reg_bias+6 , feature_out_base           )
    block += CSB_Write(reg_bias+7 , DAT_OUT_HEAD_STRIDE        )
    block += CSB_Write(reg_bias+8 , DAT_OUT_LINE_STRIDE        )
    block += CSB_Write(reg_bias+9 , WET_IN_HEAD_STRIDE         )
    block += CSB_Write(reg_bias+10, WET_IN_LINE_STRIDE         )
    block += CSB_Write(reg_bias+11, CHin                       )
    block += CSB_Write(reg_bias+12, Total_Token                )
    block += CSB_Write(reg_bias+13, Dynamic_Token              )
    block += CSB_Write(reg_bias+14, reg_14                     )
    block += CSB_Write(reg_bias+15, Head_Cfg                   )
    block += CSB_Write(reg_bias+16, onchip                     )
    block += CSB_Write(reg_bias+17, 0b00_0010                  )
    block += While(CSB_Read(reg_bias+1) != 1)
