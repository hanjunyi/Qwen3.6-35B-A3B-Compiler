# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""accel.hbm.mvm driver task（按算子分类，2026-11-11 由交付版本文件重组）。

收编 mvm_task_lib（HBM0603/EdgeLLMv2/EdgeLLMv3）与 tasks_hbm0912（HBM0912）的 mvm；5 个 *_MODE 为各版本共享常量（各源文件全同，单份）。分节 = 交付版本升序；注册按 (op, device.version) 回退，见 driver/README.md。"""

import numpy as np
import math
from ..basic import CSB_Read, CSB_Write, CSB_For, CSB_End, Ceil, Ceil_Padding, Tasks
from ...ne import Var, If, For, Numb, expr_for_hook
from ...clib import FP32_to_FP20
from ... import device

MVM_MODE = 0b00100011111
MVMBN_MODE = 0b01100011111
MVMBNARG_MODE = 0b101100011111
MVMBNRES_MODE = 0b11100011111
MVMBNRESARG_MODE = 0b111100011111


# =============================================================================
# HBM0603（version 20240603，原 mvm_task_lib）
# =============================================================================

@Tasks.Register("accel.hbm.mvm", device.HBM0603)
def MVMBasic(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    kvcache_offset = kwargs.get("kvcache_offset", 0)
    Head = kwargs.get("Head", 1)
    Padding = kwargs.get("padding", 0)
    Width_in = kwargs["Width_in"]
    Width_out = kwargs["Width_out"]
    EW_MODE = kwargs.get("EW_MODE", 0)
    RELU_EN = kwargs.get("RELU_EN", 0)
    DAT_OUT_LINE_STRIDE = kwargs.get("DAT_OUT_LINE_STRIDE")
    DAT_OUT_SURFACE_STRIDE = kwargs.get("DAT_OUT_SURFACE_STRIDE")
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    HBM00_WT_BASE_ADDR = kwargs.get("HBM00_WT_BASE_ADDR")
    BN_BASE_ADDR = kwargs.get("BN_BASE_ADDR")
    Res_Add_BASE_ADDR = kwargs.get("Res_Add_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    AUGMAX_OUT_ADDR = kwargs.get("AUGMAX_OUT_ADDR")
    log2_WT_base_addr_Bank_Step = kwargs.get("log2_WT_base_addr_Bank_Step", 28)
    Skip_Factor = kwargs.get("Skip_Factor", 1)
    last_token = kwargs.get("last_token", 0)
    full = kwargs.get("full", 0)
    DAT_IN_ONCHIP = None
    RES_IN_ONCHIP = None
    DAT_OUT_ONCHIP = None

    if full:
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
        MAX_TOKEN = device.MAX_TOKEN

        real_Token = Token - last_token
        split_token = 64
        for_k = Var("for_k")
        Win = If(kvcache, 1, If((real_Token) > split_token, If(for_k < Ceil(real_Token, split_token)-1, split_token, real_Token%split_token), real_Token))
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (real_Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        regs = []
        @expr_for_hook(CSB_For, CSB_End)
        def for_mvm_single(k):
            DAT_IN_ADDR = DAT_IN_BASE_ADDR + k * split_token * Pixel_Data_Bytes
            RES_IN_ADDR = Res_Add_BASE_ADDR + If(mode==MVMBNRES_MODE or mode==MVMBNRESARG_MODE, k * split_token * Pixel_Data_Bytes, 0)
            DAT_OUT_ADDR = feature_out_base + k * split_token * Pixel_Data_Bytes
            onchip = 0
            if DAT_IN_ONCHIP is not None:
                onchip += 0b1
                DAT_IN_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_ADDR)
            if RES_IN_ONCHIP is not None:
                RES_IN_ADDR = If(kvcache, RES_IN_ONCHIP, RES_IN_ADDR)
            if DAT_OUT_ONCHIP is not None:
                onchip += 0b10
                DAT_OUT_ADDR = If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_ADDR)
            CSB_Write(regs, 2,CHin)
            CSB_Write(regs, 3,Win)
            CSB_Write(regs, 4,Hin)
            CSB_Write(regs, 5,Wout)
            CSB_Write(regs, 6,Hout)
            CSB_Write(regs, 7,CHout)
            CSB_Write(regs, 8,CHout_last)
            CSB_Write(regs, 9,Win)
            
            CSB_Write(regs, 10,DAT_IN_ADDR)
            CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
            CSB_Write(regs, 12,wt_size_in_bits)
            CSB_Write(regs, 13,DAT_OUT_ADDR)
            CSB_Write(regs, 14,CHout_Split_Times_minus1)
            CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
            CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
            if AUGMAX_OUT_ADDR is not None:
                CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
            else:
                CSB_Write(regs, 17,Skip_Factor-1)
            CSB_Write(regs, 18,onchip)
            
            CSB_Write(regs, 19,0)
            CSB_Write(regs, 20,0)
            CSB_Write(regs, 21,1)
            CSB_Write(regs, 22,1)
            CSB_Write(regs, 23,1)
            CSB_Write(regs, 24,1)
            CSB_Write(regs, 25,0)
            CSB_Write(regs, 26,BN_BASE_ADDR)
            CSB_Write(regs, 27,RES_IN_ADDR)
            CSB_Write(regs, 28,0)
            CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
            CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
            CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
            CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
            CSB_Write(regs, 33,mode)
            
            if AUGMAX_OUT_ADDR is not None:
                CSB_Read(regs, 40, 1)
            else:
                CSB_Read(regs, 1, 1)
        for_expr_k = For(for_k, Numb(0), If(kvcache, 1, Ceil(real_Token, split_token)), for_mvm_single)
        for_expr_k.run(regs)
        return regs
    else:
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
        MAX_TOKEN = device.MAX_TOKEN

        Win = If(kvcache, 1, Token - last_token)
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        onchip = 0
        if DAT_IN_ONCHIP is not None:
            onchip += 0b1
            DAT_IN_BASE_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_BASE_ADDR)
        if RES_IN_ONCHIP is not None:
            Res_Add_BASE_ADDR = If(kvcache, RES_IN_ONCHIP, Res_Add_BASE_ADDR)
        if DAT_OUT_ONCHIP is not None:
            onchip += 0b10
            feature_out_base = If(kvcache, DAT_OUT_ONCHIP, feature_out_base)
        regs = []
        CSB_Write(regs, 2,CHin)
        CSB_Write(regs, 3,Win)
        CSB_Write(regs, 4,Hin)
        CSB_Write(regs, 5,Wout)
        CSB_Write(regs, 6,Hout)
        CSB_Write(regs, 7,CHout)
        CSB_Write(regs, 8,CHout_last)
        CSB_Write(regs, 9,If(kvcache, 1, (Token - last_token)))
        
        CSB_Write(regs, 10,DAT_IN_BASE_ADDR)
        CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
        CSB_Write(regs, 12,wt_size_in_bits)
        CSB_Write(regs, 13,feature_out_base)
        CSB_Write(regs, 14,CHout_Split_Times_minus1)
        CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
        CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
        if AUGMAX_OUT_ADDR is not None:
            CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
        else:
            CSB_Write(regs, 17,Skip_Factor-1)
        CSB_Write(regs, 18,onchip)
        
        CSB_Write(regs, 19,0)
        CSB_Write(regs, 20,0)
        CSB_Write(regs, 21,1)
        CSB_Write(regs, 22,1)
        CSB_Write(regs, 23,1)
        CSB_Write(regs, 24,1)
        CSB_Write(regs, 25,0)
        CSB_Write(regs, 26,BN_BASE_ADDR)
        CSB_Write(regs, 27,Res_Add_BASE_ADDR)
        CSB_Write(regs, 28,0)
        CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
        CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
        CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
        CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
        CSB_Write(regs, 33,mode)
        
        if AUGMAX_OUT_ADDR is not None:
            CSB_Read(regs, 40, 1)
        else:
            CSB_Read(regs, 1, 1)
        return regs


# =============================================================================
# EdgeLLMv2（version 20240824，原 mvm_task_lib；def 加 _v0824）
# =============================================================================

@Tasks.Register("accel.hbm.mvm", device.EdgeLLMv2)
def MVMBasic_v0824(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    kvcache_offset = kwargs.get("kvcache_offset", 0)
    Head = kwargs.get("Head", 1)
    Padding = kwargs.get("padding", 0)
    Width_in = kwargs["Width_in"]
    Width_out = kwargs["Width_out"]
    EW_MODE = kwargs.get("EW_MODE", 0)
    RELU_EN = kwargs.get("RELU_EN", 0)
    DAT_OUT_LINE_STRIDE = kwargs.get("DAT_OUT_LINE_STRIDE")
    DAT_OUT_SURFACE_STRIDE = kwargs.get("DAT_OUT_SURFACE_STRIDE")
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    HBM00_WT_BASE_ADDR = kwargs.get("HBM00_WT_BASE_ADDR")
    BN_BASE_ADDR = kwargs.get("BN_BASE_ADDR")
    Res_Add_BASE_ADDR = kwargs.get("Res_Add_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    AUGMAX_OUT_ADDR = kwargs.get("AUGMAX_OUT_ADDR")
    log2_WT_base_addr_Bank_Step = kwargs.get("log2_WT_base_addr_Bank_Step", 28)
    Skip_Factor = kwargs.get("Skip_Factor", 1)
    last_token = kwargs.get("last_token", 0)
    full = kwargs.get("full", 0)
    DAT_IN_ONCHIP = kwargs.get("DAT_IN_ONCHIP")
    RES_IN_ONCHIP = kwargs.get("RES_IN_ONCHIP")
    DAT_OUT_ONCHIP = kwargs.get("DAT_OUT_ONCHIP")
    reg_22 = (device.log2_WT_CH_Tgroup << device.log2_CH) + device.WT_CH_Tgroup
    reg_23 = (device.log2_T_quant_block << device.log2_CH) + device.T_quant_block

    if full:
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
        MAX_TOKEN = device.MAX_TOKEN

        real_Token = Token - last_token
        split_token = 64
        for_k = Var("for_k")
        Win = If(kvcache, 1, If((real_Token) > split_token, If(for_k < Ceil(real_Token, split_token)-1, split_token, real_Token%split_token), real_Token))
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last
        Last_Group_CHin = If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (real_Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        regs = []
        @expr_for_hook(CSB_For, CSB_End)
        def for_mvm_single(k):
            DAT_IN_ADDR = DAT_IN_BASE_ADDR + k * split_token * Pixel_Data_Bytes
            RES_IN_ADDR = Res_Add_BASE_ADDR + If(mode==MVMBNRES_MODE or mode==MVMBNRESARG_MODE, k * split_token * Pixel_Data_Bytes, 0)
            DAT_OUT_ADDR = feature_out_base + k * split_token * Pixel_Data_Bytes
            onchip = 0
            if DAT_IN_ONCHIP is not None:
                onchip += 0b1
                DAT_IN_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_ADDR)
            if RES_IN_ONCHIP is not None:
                RES_IN_ADDR = If(kvcache, RES_IN_ONCHIP, RES_IN_ADDR)
            if DAT_OUT_ONCHIP is not None:
                onchip += 0b10
                DAT_OUT_ADDR = If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_ADDR)
            if onchip:
                onchip = If(kvcache, onchip, 0)
            CSB_Write(regs, 2,CHin)
            CSB_Write(regs, 3,Win)
            CSB_Write(regs, 4,Hin)
            CSB_Write(regs, 5,Wout)
            CSB_Write(regs, 6,Hout)
            CSB_Write(regs, 7,CHout)
            CSB_Write(regs, 8,CHout_last)
            CSB_Write(regs, 9,Win)
            
            CSB_Write(regs, 10,DAT_IN_ADDR)
            CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
            CSB_Write(regs, 12,wt_size_in_bits)
            CSB_Write(regs, 13,DAT_OUT_ADDR)
            CSB_Write(regs, 14,CHout_Split_Times_minus1)
            CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
            CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
            if AUGMAX_OUT_ADDR is not None:
                CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
            else:
                CSB_Write(regs, 17,Skip_Factor-1)
            CSB_Write(regs, 18,onchip)
            
            CSB_Write(regs, 19,0)
            CSB_Write(regs, 20,0)
            CSB_Write(regs, 21,0)
            CSB_Write(regs, 22,reg_22)
            CSB_Write(regs, 23,reg_23)
            CSB_Write(regs, 24,Last_Group_CHin)
            CSB_Write(regs, 25,0)
            CSB_Write(regs, 26,BN_BASE_ADDR)
            CSB_Write(regs, 27,RES_IN_ADDR)
            CSB_Write(regs, 28,0)
            CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
            CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
            CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
            CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
            CSB_Write(regs, 33,mode)
            
            if AUGMAX_OUT_ADDR is not None:
                CSB_Read(regs, 40, 1)
            else:
                CSB_Read(regs, 1, 1)
        for_expr_k = For(for_k, Numb(0), If(kvcache, 1, Ceil(real_Token, split_token)), for_mvm_single)
        for_expr_k.run(regs)
        return regs
    else:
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
        MAX_TOKEN = device.MAX_TOKEN

        Win = If(kvcache, 1, Token - last_token)
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last
        Last_Group_CHin = If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        onchip = 0
        if DAT_IN_ONCHIP is not None:
            onchip += 0b1
            DAT_IN_BASE_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_BASE_ADDR)
        if RES_IN_ONCHIP is not None:
            Res_Add_BASE_ADDR = If(kvcache, RES_IN_ONCHIP, Res_Add_BASE_ADDR)
        if DAT_OUT_ONCHIP is not None:
            onchip += 0b10
            feature_out_base = If(kvcache, DAT_OUT_ONCHIP, feature_out_base)
        if onchip:
            onchip = If(kvcache, onchip, 0)
        regs = []
        CSB_Write(regs, 2,CHin)
        CSB_Write(regs, 3,Win)
        CSB_Write(regs, 4,Hin)
        CSB_Write(regs, 5,Wout)
        CSB_Write(regs, 6,Hout)
        CSB_Write(regs, 7,CHout)
        CSB_Write(regs, 8,CHout_last)
        CSB_Write(regs, 9,If(kvcache, 1, (Token - last_token)))
        
        CSB_Write(regs, 10,DAT_IN_BASE_ADDR)
        CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
        CSB_Write(regs, 12,wt_size_in_bits)
        CSB_Write(regs, 13,feature_out_base)
        CSB_Write(regs, 14,CHout_Split_Times_minus1)
        CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
        CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
        if AUGMAX_OUT_ADDR is not None:
            CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
        else:
            CSB_Write(regs, 17,Skip_Factor-1)
        CSB_Write(regs, 18,onchip)
        
        CSB_Write(regs, 19,0)
        CSB_Write(regs, 20,0)
        CSB_Write(regs, 21,0)
        CSB_Write(regs, 22,reg_22)
        CSB_Write(regs, 23,reg_23)
        CSB_Write(regs, 24,Last_Group_CHin)
        CSB_Write(regs, 25,0)
        CSB_Write(regs, 26,BN_BASE_ADDR)
        CSB_Write(regs, 27,Res_Add_BASE_ADDR)
        CSB_Write(regs, 28,0)
        CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
        CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
        CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
        CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
        CSB_Write(regs, 33,mode)
        
        if AUGMAX_OUT_ADDR is not None:
            CSB_Read(regs, 40, 1)
        else:
            CSB_Read(regs, 1, 1)
        return regs


# =============================================================================
# EdgeLLMv3（version 20240831，原 mvm_task_lib；def 加 _v0831）
# =============================================================================

@Tasks.Register("accel.hbm.mvm", device.EdgeLLMv3)
def MVMBasic_v0831(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    kvcache_offset = kwargs.get("kvcache_offset", 0)
    Head = kwargs.get("Head", 1)
    Padding = kwargs.get("padding", 0)
    Width_in = kwargs["Width_in"]
    Width_out = kwargs["Width_out"]
    EW_MODE = kwargs.get("EW_MODE", 0)
    RELU_EN = kwargs.get("RELU_EN", 0)
    DAT_OUT_LINE_STRIDE = kwargs.get("DAT_OUT_LINE_STRIDE")
    DAT_OUT_SURFACE_STRIDE = kwargs.get("DAT_OUT_SURFACE_STRIDE")
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    HBM00_WT_BASE_ADDR = kwargs.get("HBM00_WT_BASE_ADDR")
    BN_BASE_ADDR = kwargs.get("BN_BASE_ADDR")
    Res_Add_BASE_ADDR = kwargs.get("Res_Add_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    AUGMAX_OUT_ADDR = kwargs.get("AUGMAX_OUT_ADDR")
    log2_WT_base_addr_Bank_Step = kwargs.get("log2_WT_base_addr_Bank_Step", 28)
    Skip_Factor = kwargs.get("Skip_Factor", 1)
    last_token = kwargs.get("last_token", 0)
    full = kwargs.get("full", 0)
    DAT_IN_ONCHIP = kwargs.get("DAT_IN_ONCHIP")
    RES_IN_ONCHIP = kwargs.get("RES_IN_ONCHIP")
    DAT_OUT_ONCHIP = kwargs.get("DAT_OUT_ONCHIP")
    reg_22 = (device.log2_WT_CH_Tgroup << device.log2_CH) + device.WT_CH_Tgroup
    reg_23 = (device.log2_T_quant_block << device.log2_CH) + device.T_quant_block

    if full:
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
        MAX_TOKEN = device.MAX_TOKEN

        real_Token = Token - last_token
        split_token = device.DAT_BRAM_DEPTH * device.Pixel_Data_Bytes // Width_in // 2
        for_k = Var("for_k")
        Win = If(kvcache, 1, If((real_Token) > split_token, If(for_k < Ceil(real_Token, split_token)-1, split_token, real_Token%split_token), real_Token))
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last
        Last_Group_CHin = If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (real_Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        regs = []
        @expr_for_hook(CSB_For, CSB_End)
        def for_mvm_single(k):
            DAT_IN_ADDR = DAT_IN_BASE_ADDR + k * split_token * Pixel_Data_Bytes
            RES_IN_ADDR = Res_Add_BASE_ADDR + If(mode==MVMBNRES_MODE or mode==MVMBNRESARG_MODE, k * split_token * Pixel_Data_Bytes, 0)
            DAT_OUT_ADDR = feature_out_base + k * split_token * Pixel_Data_Bytes
            onchip = 0
            if DAT_IN_ONCHIP is not None:
                onchip += 0b1
                DAT_IN_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_ADDR)
            if RES_IN_ONCHIP is not None:
                RES_IN_ADDR = If(kvcache, RES_IN_ONCHIP, RES_IN_ADDR)
            if DAT_OUT_ONCHIP is not None:
                onchip += 0b10
                DAT_OUT_ADDR = If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_ADDR)
            if onchip:
                onchip = If(kvcache, onchip, 0)
            CSB_Write(regs, 2,CHin)
            CSB_Write(regs, 3,Win)
            CSB_Write(regs, 4,Hin)
            CSB_Write(regs, 5,Wout)
            CSB_Write(regs, 6,Hout)
            CSB_Write(regs, 7,CHout)
            CSB_Write(regs, 8,CHout_last)
            CSB_Write(regs, 9,Win)
            
            CSB_Write(regs, 10,DAT_IN_ADDR)
            CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
            CSB_Write(regs, 12,wt_size_in_bits)
            CSB_Write(regs, 13,DAT_OUT_ADDR)
            CSB_Write(regs, 14,CHout_Split_Times_minus1)
            CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
            CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
            if AUGMAX_OUT_ADDR is not None:
                CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
            else:
                CSB_Write(regs, 17,Skip_Factor-1)
            CSB_Write(regs, 18,onchip)
            
            CSB_Write(regs, 19,0)
            CSB_Write(regs, 20,0)
            CSB_Write(regs, 21,0)
            CSB_Write(regs, 22,reg_22)
            CSB_Write(regs, 23,reg_23)
            CSB_Write(regs, 24,Last_Group_CHin)
            CSB_Write(regs, 25,0)
            CSB_Write(regs, 26,BN_BASE_ADDR)
            CSB_Write(regs, 27,RES_IN_ADDR)
            CSB_Write(regs, 28,0)
            CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
            CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
            CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
            CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
            CSB_Write(regs, 33,mode)
            
            if AUGMAX_OUT_ADDR is not None:
                CSB_Read(regs, 40, 1)
            else:
                CSB_Read(regs, 1, 1)
        for_expr_k = For(for_k, Numb(0), If(kvcache, 1, Ceil(real_Token, split_token)), for_mvm_single)
        for_expr_k.run(regs)
        return regs
    else:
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
        MAX_TOKEN = device.MAX_TOKEN

        Win = If(kvcache, 1, Token - last_token)
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last
        Last_Group_CHin = If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        onchip = 0
        if DAT_IN_ONCHIP is not None:
            onchip += 0b1
            DAT_IN_BASE_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_BASE_ADDR)
        if RES_IN_ONCHIP is not None:
            Res_Add_BASE_ADDR = If(kvcache, RES_IN_ONCHIP, Res_Add_BASE_ADDR)
        if DAT_OUT_ONCHIP is not None:
            onchip += 0b10
            feature_out_base = If(kvcache, DAT_OUT_ONCHIP, feature_out_base)
        if onchip:
            onchip = If(kvcache, onchip, 0)
        regs = []
        CSB_Write(regs, 2,CHin)
        CSB_Write(regs, 3,Win)
        CSB_Write(regs, 4,Hin)
        CSB_Write(regs, 5,Wout)
        CSB_Write(regs, 6,Hout)
        CSB_Write(regs, 7,CHout)
        CSB_Write(regs, 8,CHout_last)
        CSB_Write(regs, 9,If(kvcache, 1, (Token - last_token)))
        
        CSB_Write(regs, 10,DAT_IN_BASE_ADDR)
        CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
        CSB_Write(regs, 12,wt_size_in_bits)
        CSB_Write(regs, 13,feature_out_base)
        CSB_Write(regs, 14,CHout_Split_Times_minus1)
        CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
        CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
        if AUGMAX_OUT_ADDR is not None:
            CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
        else:
            CSB_Write(regs, 17,Skip_Factor-1)
        CSB_Write(regs, 18,onchip)
        
        CSB_Write(regs, 19,0)
        CSB_Write(regs, 20,0)
        CSB_Write(regs, 21,0)
        CSB_Write(regs, 22,reg_22)
        CSB_Write(regs, 23,reg_23)
        CSB_Write(regs, 24,Last_Group_CHin)
        CSB_Write(regs, 25,0)
        CSB_Write(regs, 26,BN_BASE_ADDR)
        CSB_Write(regs, 27,Res_Add_BASE_ADDR)
        CSB_Write(regs, 28,0)
        CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
        CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
        CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
        CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
        CSB_Write(regs, 33,mode)
        
        CSB_Read(regs, 1, 1)
        return regs


# =============================================================================
# HBM0912（version 20240912，原 tasks_hbm0912；def 加 _v0912）
# =============================================================================

@Tasks.Register("accel.hbm.mvm", device.HBM0912)
def MVMBasic_v0912(**kwargs):
    device = kwargs["device"]
    Token = kwargs["Token"]
    kvcache = kwargs.get("kvcache", 0)
    kvcache_offset = kwargs.get("kvcache_offset", 0)
    Head = kwargs.get("Head", 1)
    Padding = kwargs.get("padding", 0)
    Width_in = kwargs["Width_in"]
    Width_out = kwargs["Width_out"]
    EW_MODE = kwargs.get("EW_MODE", 0)
    RELU_EN = kwargs.get("RELU_EN", 0)
    DAT_OUT_LINE_STRIDE = kwargs.get("DAT_OUT_LINE_STRIDE")
    DAT_OUT_SURFACE_STRIDE = kwargs.get("DAT_OUT_SURFACE_STRIDE")
    DAT_IN_BASE_ADDR = kwargs.get("DAT_IN_BASE_ADDR")
    HBM00_WT_BASE_ADDR = kwargs.get("HBM00_WT_BASE_ADDR")
    BN_BASE_ADDR = kwargs.get("BN_BASE_ADDR")
    Res_Add_BASE_ADDR = kwargs.get("Res_Add_BASE_ADDR")
    DAT_OUT_BASE_ADDR = kwargs.get("DAT_OUT_BASE_ADDR")
    AUGMAX_OUT_ADDR = kwargs.get("AUGMAX_OUT_ADDR")
    log2_WT_base_addr_Bank_Step = kwargs.get("log2_WT_base_addr_Bank_Step", 28)
    Skip_Factor = kwargs.get("Skip_Factor", 1)
    last_token = kwargs.get("last_token", 0)
    full = kwargs.get("full", 0)
    DAT_IN_ONCHIP = kwargs.get("DAT_IN_ONCHIP")
    RES_IN_ONCHIP = kwargs.get("RES_IN_ONCHIP")
    DAT_OUT_ONCHIP = kwargs.get("DAT_OUT_ONCHIP")
    reg_22 = (device.log2_WT_CH_Tgroup << device.log2_CH) + device.WT_CH_Tgroup
    reg_23 = (device.log2_T_quant_block << device.log2_CH) + device.T_quant_block

    if full:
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
        MAX_TOKEN = device.MAX_TOKEN

        real_Token = Token - last_token
        split_token = device.DAT_BRAM_DEPTH * device.Pixel_Data_Bytes // Width_in // (16//8)
        for_k = Var("for_k")
        Win = If(kvcache, 1, If((real_Token) > split_token, If(for_k < Ceil(real_Token, split_token)-1, split_token, real_Token%split_token), real_Token))
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token)
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * If(kvcache, 1, real_Token) * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)

        out_ch_slice=((WT_BRAM_DEPTH*2)//min_wt_depth)*Tout
        tp_out_ch_slice=1<<(int(math.ceil(math.log2(out_ch_slice))))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)

        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last
        Last_Group_CHin = If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (real_Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        regs = []
        @expr_for_hook(CSB_For, CSB_End)
        def for_mvm_single(k):
            DAT_IN_ADDR = DAT_IN_BASE_ADDR + k * split_token * Pixel_Data_Bytes
            RES_IN_ADDR = Res_Add_BASE_ADDR + If(mode==MVMBNRES_MODE or mode==MVMBNRESARG_MODE, k * split_token * Pixel_Data_Bytes, 0)
            DAT_OUT_ADDR = feature_out_base + k * split_token * Pixel_Data_Bytes
            onchip = 0
            if DAT_IN_ONCHIP is not None:
                onchip += 0b1
                DAT_IN_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_ADDR)
            if RES_IN_ONCHIP is not None:
                RES_IN_ADDR = If(kvcache, RES_IN_ONCHIP, RES_IN_ADDR)
            if DAT_OUT_ONCHIP is not None:
                onchip += 0b10
                DAT_OUT_ADDR = If(kvcache, DAT_OUT_ONCHIP, DAT_OUT_ADDR)
            if onchip:
                onchip = If(kvcache, onchip, 0)
            CSB_Write(regs, 2,CHin)
            CSB_Write(regs, 3,Win)
            CSB_Write(regs, 4,Hin)
            CSB_Write(regs, 5,Wout)
            CSB_Write(regs, 6,Hout)
            CSB_Write(regs, 7,CHout)
            CSB_Write(regs, 8,CHout_last)
            CSB_Write(regs, 9,Win)
            
            CSB_Write(regs, 10,DAT_IN_ADDR)
            CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
            CSB_Write(regs, 12,wt_size_in_bits)
            CSB_Write(regs, 13,DAT_OUT_ADDR)
            CSB_Write(regs, 14,CHout_Split_Times_minus1)
            CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
            CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
            if AUGMAX_OUT_ADDR is not None:
                CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
            else:
                CSB_Write(regs, 17,Skip_Factor-1)
            CSB_Write(regs, 18,onchip)
            
            CSB_Write(regs, 19,0)
            CSB_Write(regs, 20,0)
            CSB_Write(regs, 21,0)
            CSB_Write(regs, 22,reg_22)
            CSB_Write(regs, 23,reg_23)
            CSB_Write(regs, 24,Last_Group_CHin)
            CSB_Write(regs, 25,0)
            CSB_Write(regs, 26,BN_BASE_ADDR)
            CSB_Write(regs, 27,RES_IN_ADDR)
            CSB_Write(regs, 28,0)
            CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
            CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
            CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
            CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
            CSB_Write(regs, 33,mode)
            
            if AUGMAX_OUT_ADDR is not None:
                CSB_Read(regs, 40, 1)
            else:
                CSB_Read(regs, 1, 1)
        for_expr_k = For(for_k, Numb(0), If(kvcache, 1, Ceil(real_Token, split_token)), for_mvm_single)
        for_expr_k.run(regs)
        return regs
    else:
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
        MAX_TOKEN = device.MAX_TOKEN
        ASYN_FACTOR = device.ASYN_FACTOR

        Win = If(kvcache, 1, Token - last_token)
        Hin = Head
        CHin = Width_in
        CHout = Width_out
        Wout = Win
        Hout = Hin
        CHout_div_Tout = ((CHout + Tout - 1) // Tout)
        CHin_div_Tout = ((CHin + Tout - 1) // Tout)
        CHin_Padding_with_Tout = CHin_div_Tout * Tout
        Tin_div_Tout = (Tin + Tout - 1) // Tout
        CHout_Padding = CHout_div_Tout * Tout
        DAT_IN_LINE_STRIDE = Pixel_Data_Bytes * Win
        DAT_IN_SURFACE_STRIDE = Pixel_Data_Bytes * Win * Hin
        if DAT_OUT_LINE_STRIDE is None or DAT_OUT_SURFACE_STRIDE is None:
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes * Wout
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes * Wout * Hout

        WT_CHin_div_Tin = (CHin + Tin - 1) // Tin
        WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
        WT_scale_group_nums = (WT_CHin_Padding_with_Tin + WT_CH_Tgroup-1) // WT_CH_Tgroup
        WT_scale_bits = CHout_Padding*HBM_AXI_DATA_WIDTH*WT_scale_group_nums
        WT_SIZE_IN_BYTES = (((CHout_Padding*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))

        if AUGMAX_OUT_ADDR is not None:
            if Res_Add_BASE_ADDR is not None:
                mode = MVMBNRESARG_MODE
            elif BN_BASE_ADDR is not None:
                mode = MVMBNARG_MODE
                Res_Add_BASE_ADDR = 0
            else:
                raise RuntimeError("MVM does NOT support ArgMax")
        elif Res_Add_BASE_ADDR is not None:
            mode = MVMBNRES_MODE
        elif BN_BASE_ADDR is not None:
            mode = MVMBN_MODE
            Res_Add_BASE_ADDR = 0
        else:
            mode = MVM_MODE
            BN_BASE_ADDR = 0
            Res_Add_BASE_ADDR = 0
        
        ## Hardware Testbench
        CHin = CHin_Padding_with_Tout
        CHout = CHout_Padding
        dat_num_per_row=Win*WT_CHin_div_Tin
        min_dat_depth=dat_num_per_row
        min_wt_depth=WT_CHin_div_Tin*((Tin*MAX_WT_DW)//HBM_AXI_DATA_WIDTH)*(Tout//HBM_Port)
        out_ch_slice=((WT_BRAM_DEPTH*ASYN_FACTOR)//min_wt_depth)*Tout
        tp_out_ch_slice=1<<(int(math.ceil(math.log2(out_ch_slice))))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
        BN_FIFO_bits=AXI_BN_WIDTH*BN_FIFO_DEP*BN_FIFO_NUM
        BN_FIFO_chout_num=BN_FIFO_bits//(MAX_BN_DW*2)

        '''
        if out_ch_slice>BN_FIFO_chout_num and mode != MVM_MODE:
            out_ch_slice=BN_FIFO_chout_num

        if out_ch_slice>=CHout_Padding:
            out_ch_slice=CHout_Padding
            CHout_Split_Times=1
        else:
            CHout_Split_Times=(CHout_Padding+out_ch_slice-1)//out_ch_slice

        if CHout%out_ch_slice==0:
            out_ch_slice_last=out_ch_slice
        else:
            out_ch_slice_last=CHout_Padding%out_ch_slice
        '''
        if mode != MVM_MODE:
            out_ch_slice = If(out_ch_slice>BN_FIFO_chout_num, BN_FIFO_chout_num, out_ch_slice)
        out_ch_slice = If(out_ch_slice >= CHout_Padding, CHout_Padding, out_ch_slice)
        CHout_Split_Times = If(out_ch_slice >= CHout_Padding, 1, (CHout_Padding+out_ch_slice-1)//out_ch_slice)
        out_ch_slice_last = If(CHout%out_ch_slice, CHout_Padding%out_ch_slice, out_ch_slice)
        CHout_Split_Times_minus1=CHout_Split_Times-1
        wt_size_in_bits = WT_SIZE_IN_BYTES // CHout_Padding * 8
        CHout = out_ch_slice
        CHout_last = out_ch_slice_last
        Last_Group_CHin = If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

        if Padding:
            feature_out_base = If(kvcache, DAT_OUT_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_OUT_BASE_ADDR + last_token*Pixel_Data_Bytes)
            DAT_OUT_LINE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN
            DAT_OUT_SURFACE_STRIDE = Pixel_Data_Bytes*MAX_TOKEN*Hout
        else:
            DAT_IN_BASE_ADDR = If(kvcache_offset, DAT_IN_BASE_ADDR + (Token-1)*Pixel_Data_Bytes, DAT_IN_BASE_ADDR)
            DAT_IN_LINE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win, DAT_IN_LINE_STRIDE)
            DAT_IN_SURFACE_STRIDE = If(kvcache_offset, Pixel_Data_Bytes * Win * Hin, DAT_IN_SURFACE_STRIDE)
            feature_out_base = DAT_OUT_BASE_ADDR

        onchip = 0
        if DAT_IN_ONCHIP is not None:
            onchip += 0b1
            DAT_IN_BASE_ADDR = If(kvcache, DAT_IN_ONCHIP, DAT_IN_BASE_ADDR)
        if RES_IN_ONCHIP is not None:
            Res_Add_BASE_ADDR = If(kvcache, RES_IN_ONCHIP, Res_Add_BASE_ADDR)
        if DAT_OUT_ONCHIP is not None:
            onchip += 0b10
            feature_out_base = If(kvcache, DAT_OUT_ONCHIP, feature_out_base)
        if onchip:
            onchip = If(kvcache, onchip, 0)
        regs = []
        CSB_Write(regs, 2,CHin)
        CSB_Write(regs, 3,Win)
        CSB_Write(regs, 4,Hin)
        CSB_Write(regs, 5,Wout)
        CSB_Write(regs, 6,Hout)
        CSB_Write(regs, 7,CHout)
        CSB_Write(regs, 8,CHout_last)
        CSB_Write(regs, 9,If(kvcache, 1, (Token - last_token)))
        
        CSB_Write(regs, 10,DAT_IN_BASE_ADDR)
        CSB_Write(regs, 11,HBM00_WT_BASE_ADDR)
        CSB_Write(regs, 12,wt_size_in_bits)
        CSB_Write(regs, 13,feature_out_base)
        CSB_Write(regs, 14,CHout_Split_Times_minus1)
        CSB_Write(regs, 15,log2_WT_base_addr_Bank_Step)
        CSB_Write(regs, 16,(EW_MODE << 1) + RELU_EN)
        if AUGMAX_OUT_ADDR is not None:
            CSB_Write(regs, 17,AUGMAX_OUT_ADDR)
        else:
            CSB_Write(regs, 17,Skip_Factor-1)
        CSB_Write(regs, 18,onchip)
        
        CSB_Write(regs, 19,0)
        CSB_Write(regs, 20,0)
        CSB_Write(regs, 21,0)
        CSB_Write(regs, 22,reg_22)
        CSB_Write(regs, 23,reg_23)
        CSB_Write(regs, 24,Last_Group_CHin)
        CSB_Write(regs, 25,0)
        CSB_Write(regs, 26,BN_BASE_ADDR)
        CSB_Write(regs, 27,Res_Add_BASE_ADDR)
        CSB_Write(regs, 28,0)
        CSB_Write(regs, 29,DAT_IN_SURFACE_STRIDE)
        CSB_Write(regs, 30,DAT_IN_LINE_STRIDE)
        CSB_Write(regs, 31,DAT_OUT_SURFACE_STRIDE)
        CSB_Write(regs, 32,DAT_OUT_LINE_STRIDE)
        CSB_Write(regs, 33,mode)
        
        CSB_Read(regs, 1, 1)
        return regs
