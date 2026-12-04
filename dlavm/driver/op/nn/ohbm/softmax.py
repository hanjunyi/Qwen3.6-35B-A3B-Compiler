# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""nn.softmax task。

收编 op：ohbm.nn.softmax（基线/0316/0323 三版）。
"""
import math
from dlavm import ne
from dlavm.adr import Op, Attrs
from dlavm.device import ohbm_accel
from dlavm.clib import FP32_to_FP20
from .... import ir
from ....ir import CSB_Write, CSB_Read, While
from ....basic import Tasks, Ceil, Ceil_Padding

# =============================================================================
# 基线交付版 2025-02-19（version 20250312，原 tasks_0219）
# =============================================================================

@Tasks.Register("ohbm.nn.softmax", ohbm_accel.OHBM)
def Softmax(func, args, outputs, attrs):
    device = args[0].device
    data = args[0]

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    feature_out_base_addr = outputs[0].get_address()
    Need_Mask = 1 if attrs.get("mask") else 0
    if attrs.get("auto_mask"):
        Need_Mask = ne.If(Height > 1, 1, 0)
    last_token = Width_in - Height

    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    CHin_Padding_with_LTout = CHin_Padding

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    Softmax_reg_bias=128
    
    Onchip_Dat_BRAM_Bits    =device.TOTAL_DAT_BRAM_BITS
    Total_Dat_Bits_perWTHead=Height*CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head
    Total_Dat_Bits_PerToken =CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head
    Onchip_Token_perWTHead  =Onchip_Dat_BRAM_Bits//Total_Dat_Bits_PerToken
    
    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_per_slice         = func.assign("out_w_per_slice", Wout, "int")
    out_w_in_last_slice     = func.assign("out_w_in_last_slice", Wout, "int")
    t_if = ir.If(Total_Dat_Bits_perWTHead>Onchip_Dat_BRAM_Bits)
    with t_if.then_block as _then:
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+Onchip_Token_perWTHead-1)//Onchip_Token_perWTHead-1)
        out_w_per_slice        =_then.assign_var(out_w_per_slice, Onchip_Token_perWTHead)
        out_w_in_last_slice    =_then.assign_var(out_w_in_last_slice, Wout-(Wout_Split_Times_minus1)*out_w_per_slice)
    func += t_if
    with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
        w = w_for.var
        Win = ne.If(w < Wout_Split_Times_minus1, out_w_per_slice, out_w_in_last_slice)
        tp_feature_in_base_addr =feature_in_base_addr  +w*out_w_per_slice*device.HBM_1Row_Bytes
        tp_feature_out_base_addr=feature_out_base_addr +w*out_w_per_slice*device.HBM_1Row_Bytes
        Win_offset=w*out_w_per_slice+last_token
       
        w_for += CSB_Write(Softmax_reg_bias+2 , Need_Mask                 )
        w_for += CSB_Write(Softmax_reg_bias+3 , tp_feature_in_base_addr   )
        w_for += CSB_Write(Softmax_reg_bias+4 , feature_in_head_stride    )
        w_for += CSB_Write(Softmax_reg_bias+5 , feature_in_line_stride    )
        w_for += CSB_Write(Softmax_reg_bias+6 , tp_feature_out_base_addr  )
        w_for += CSB_Write(Softmax_reg_bias+7 , feature_out_head_stride   )
        w_for += CSB_Write(Softmax_reg_bias+8 , feature_out_line_stride   )
        w_for += CSB_Write(Softmax_reg_bias+9 , Width_in                  ) # Token
        w_for += CSB_Write(Softmax_reg_bias+10, Feature_Head              )
        w_for += CSB_Write(Softmax_reg_bias+11, Width_in                  ) # Token
        w_for += CSB_Write(Softmax_reg_bias+12, Win                       )
        w_for += CSB_Write(Softmax_reg_bias+13, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+14, Win_offset                )
        w_for += CSB_Write(Softmax_reg_bias+15, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+16, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+17, 0b1000                    )
   
        w_for += While(CSB_Read(Softmax_reg_bias+1)!=1) 
    func += w_for

# =============================================================================
# 2025-03-16 交付版（version 20250316，原 tasks_0316）
# =============================================================================

@Tasks.Register("ohbm.nn.softmax", ohbm_accel.OHBM0316)
def Softmax_v0316(func, args, outputs, attrs):
    device = args[0].device
    data = args[0]

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    feature_out_base_addr = outputs[0].get_address()
    Need_Mask = 1 if attrs.get("mask") else 0
    if attrs.get("auto_mask"):
        Need_Mask = ne.If(Height > 1, 1, 0)
    last_token = Width_in - Height

    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    CHin_Padding_with_LTout = CHin_Padding

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    Softmax_reg_bias=128

    Total_Dat_Bits_PerToken =CHin_Padding_with_LTout*device.MAX_DAT_DW
    Onchip_Token_perWTHead  =device.TOTAL_DAT_BRAM_BITS//Total_Dat_Bits_PerToken
    Required_Dat_BRAM_Bits  =device.AXI_BURST_LEN*device.MAX_DAT_DW*CHin_Padding_with_LTout
    
    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_per_slice         = func.assign("out_w_per_slice", Wout, "int")
    out_w_in_last_slice     = func.assign("out_w_in_last_slice", Wout, "int")
    t_if = ir.If(Required_Dat_BRAM_Bits>device.TOTAL_DAT_BRAM_BITS)
    with t_if.then_block as _then:
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+Onchip_Token_perWTHead-1)//Onchip_Token_perWTHead-1)
        out_w_per_slice        =_then.assign_var(out_w_per_slice, Onchip_Token_perWTHead)
        out_w_in_last_slice    =_then.assign_var(out_w_in_last_slice, Wout-(Wout_Split_Times_minus1)*out_w_per_slice)
    func += t_if
    with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
        w = w_for.var
        Win = ne.If(w < Wout_Split_Times_minus1, out_w_per_slice, out_w_in_last_slice)
        tp_feature_in_base_addr =feature_in_base_addr  +w*out_w_per_slice*device.HBM_1Row_Bytes
        tp_feature_out_base_addr=feature_out_base_addr +w*out_w_per_slice*device.HBM_1Row_Bytes
        Win_offset=w*out_w_per_slice+last_token
       
        w_for += CSB_Write(Softmax_reg_bias+2 , Need_Mask                 )
        w_for += CSB_Write(Softmax_reg_bias+3 , tp_feature_in_base_addr   )
        w_for += CSB_Write(Softmax_reg_bias+4 , feature_in_head_stride    )
        w_for += CSB_Write(Softmax_reg_bias+5 , feature_in_line_stride    )
        w_for += CSB_Write(Softmax_reg_bias+6 , tp_feature_out_base_addr  )
        w_for += CSB_Write(Softmax_reg_bias+7 , feature_out_head_stride   )
        w_for += CSB_Write(Softmax_reg_bias+8 , feature_out_line_stride   )
        w_for += CSB_Write(Softmax_reg_bias+9 , Width_in                  ) # Token
        w_for += CSB_Write(Softmax_reg_bias+10, Feature_Head              )
        w_for += CSB_Write(Softmax_reg_bias+11, Width_in                  ) # Token
        w_for += CSB_Write(Softmax_reg_bias+12, Win                       )
        w_for += CSB_Write(Softmax_reg_bias+13, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+14, Win_offset                )
        w_for += CSB_Write(Softmax_reg_bias+15, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+16, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+17, 0b1000                    )
   
        w_for += While(CSB_Read(Softmax_reg_bias+1)!=1) 
    func += w_for

# =============================================================================
# 2025-03-23 交付版（version 20250323，原 tasks_0323）
# =============================================================================

@Tasks.Register("ohbm.nn.softmax", ohbm_accel.OHBM0323)
def Softmax_v0323(func, args, outputs, attrs):
    device = args[0].device
    data = args[0]

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    feature_out_base_addr = outputs[0].get_address()
    last_token = Width_in - Height
    Need_Mask = 1 if attrs.get("mask") else 0
    if attrs.get("auto_mask"):
        Need_Mask = ne.If(Height > 1, 1, 0)

    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    CHin_Padding_with_LTout = CHin_Padding

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    Softmax_reg_bias=128

    Total_Dat_Bits_PerToken =CHin_Padding_with_LTout*device.MAX_DAT_DW
    Onchip_Token_perWTHead  =device.TOTAL_DAT_BRAM_BITS//Total_Dat_Bits_PerToken
    Required_Dat_BRAM_Bits  =device.AXI_BURST_LEN*device.MAX_DAT_DW*CHin_Padding_with_LTout
    
    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_per_slice         = func.assign("out_w_per_slice", Wout, "int")
    out_w_in_last_slice     = func.assign("out_w_in_last_slice", Wout, "int")
    t_if = ir.If(Required_Dat_BRAM_Bits>device.TOTAL_DAT_BRAM_BITS)
    with t_if.then_block as _then:
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+Onchip_Token_perWTHead-1)//Onchip_Token_perWTHead-1)
        out_w_per_slice        =_then.assign_var(out_w_per_slice, Onchip_Token_perWTHead)
        out_w_in_last_slice    =_then.assign_var(out_w_in_last_slice, Wout-(Wout_Split_Times_minus1)*out_w_per_slice)
    func += t_if
    with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
        w = w_for.var
        Win = ne.If(w < Wout_Split_Times_minus1, out_w_per_slice, out_w_in_last_slice)
        tp_feature_in_base_addr =feature_in_base_addr  +w*out_w_per_slice*device.HBM_1Row_Bytes
        tp_feature_out_base_addr=feature_out_base_addr +w*out_w_per_slice*device.HBM_1Row_Bytes
        Win_offset=w*out_w_per_slice+last_token
 
        en_log2addr = 0xff00000000
        feature_in_addr = w_for.assign("feature_in_addr", tp_feature_in_base_addr, "uint64_t")
        feature_out_addr = w_for.assign("feature_out_addr", tp_feature_out_base_addr, "uint64_t")
        in_addr_low32bits = ir.Cast(feature_in_addr, "uint32_t")
        out_addr_low32bits = ir.Cast(feature_out_addr, "uint32_t")
        addr_high32bits = ((feature_in_addr & en_log2addr) >> 32) + \
                          ((feature_out_addr & en_log2addr) >> 24) 
      
        w_for += CSB_Write(Softmax_reg_bias+2 , addr_high32bits           )
        w_for += CSB_Write(Softmax_reg_bias+3 , in_addr_low32bits         )
        w_for += CSB_Write(Softmax_reg_bias+4 , feature_in_head_stride    )
        w_for += CSB_Write(Softmax_reg_bias+5 , feature_in_line_stride    )
        w_for += CSB_Write(Softmax_reg_bias+6 , out_addr_low32bits        )
        w_for += CSB_Write(Softmax_reg_bias+7 , feature_out_head_stride   )
        w_for += CSB_Write(Softmax_reg_bias+8 , feature_out_line_stride   )
        w_for += CSB_Write(Softmax_reg_bias+9 , CHin                      ) # Token
        w_for += CSB_Write(Softmax_reg_bias+10, Feature_Head              )
        w_for += CSB_Write(Softmax_reg_bias+11, Width_in                  ) # Token
        w_for += CSB_Write(Softmax_reg_bias+12, Win                       )
        w_for += CSB_Write(Softmax_reg_bias+13, Win_offset                )
        w_for += CSB_Write(Softmax_reg_bias+14, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+15, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+16, 0                         )
        w_for += CSB_Write(Softmax_reg_bias+17, 0b1000                    )
   
        w_for += While(CSB_Read(Softmax_reg_bias+1)!=1) 
    func += w_for
