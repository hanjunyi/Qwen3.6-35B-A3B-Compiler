# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""nn.norm task。

收编 op：ohbm.nn.norm（基线/0316/0323/0807 四版）。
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

@Tasks.Register("ohbm.nn.norm", ohbm_accel.OHBM)
def Norm(func, args, outputs, attrs):
    device = args[0].device
    data, weight = args

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_base_addr = outputs[0].get_address()
    en_log2addr = 0xff00000000
    addr_high32bits = ((feature_in_base_addr & en_log2addr) >> 32) | \
                  ((feature_out_base_addr & en_log2addr) >> 24) | \
                  ((wt_base_addr & en_log2addr) >> 16)
    Layer_Norm = 0 if attrs.get("rms") else 1

    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    # CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    CHin_Padding_with_LTout = CHin_Padding

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    # feature_in_surface_stride = device.HBM_1Row_Bytes * Win * Hin
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    # feature_out_surface_stride = device.HBM_1Row_Bytes * Wout * Hout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "heads"):
        Padding_Feature_Head = data.heads[2]
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        # feature_in_surface_stride = data.strides[-2]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        # feature_out_surface_stride = outputs[0].strides[-2]
        feature_out_head_stride = outputs[0].strides[-3]

    # task function
    FP20_recip_CH_r = FP32_to_FP20(1/(CHin))
    pixel_in=Height
    ch_out=Width_in
    Ln_reg_bias=128
    
    Onchip_Dat_BRAM_Bits    =device.TOTAL_DAT_BRAM_BITS
    Total_Dat_Bits_perWTHead=Height*CHin_Padding_with_LTout*device.MAX_DAT_DW
    Total_Dat_Bits_PerToken =CHin_Padding_with_LTout*device.MAX_DAT_DW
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
       
        w_for += CSB_Write(Ln_reg_bias+2 , wt_base_addr              )
        w_for += CSB_Write(Ln_reg_bias+3 , tp_feature_in_base_addr   )
        w_for += CSB_Write(Ln_reg_bias+4 , feature_in_head_stride    )#132
        w_for += CSB_Write(Ln_reg_bias+5 , feature_in_line_stride    )#133
        w_for += CSB_Write(Ln_reg_bias+6 , tp_feature_out_base_addr  )
        w_for += CSB_Write(Ln_reg_bias+7 , feature_out_head_stride   )#135
        w_for += CSB_Write(Ln_reg_bias+8 , feature_out_line_stride   )#136
        w_for += CSB_Write(Ln_reg_bias+9 , CHin                      )
        w_for += CSB_Write(Ln_reg_bias+10, Padding_Feature_Head      )#138
        w_for += CSB_Write(Ln_reg_bias+11, Win                       )
        w_for += CSB_Write(Ln_reg_bias+12, Layer_Norm                )#?
        w_for += CSB_Write(Ln_reg_bias+13, FP20_recip_CH_r           )
        w_for += CSB_Write(Ln_reg_bias+14, addr_high32bits           )
        w_for += CSB_Write(Ln_reg_bias+15, Layer_Norm                )#?
        w_for += CSB_Write(Ln_reg_bias+16, 0                         )
        w_for += CSB_Write(Ln_reg_bias+17, 0b100000                  )
   
        w_for += While(CSB_Read(Ln_reg_bias+1)!=1) 
    func += w_for

# =============================================================================
# 2025-03-16 交付版（version 20250316，原 tasks_0316）
# =============================================================================

@Tasks.Register("ohbm.nn.norm", ohbm_accel.OHBM0316)
def Norm_v0316(func, args, outputs, attrs):
    device = args[0].device
    data, weight = args

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_base_addr = outputs[0].get_address()
    Layer_Norm = 0 if attrs.get("rms") else 1

    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHin_Padding_with_LTout = CHin_Padding

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_surface_stride = device.HBM_1Row_Bytes * Win * Hin
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_surface_stride = device.HBM_1Row_Bytes * Wout * Hout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_surface_stride = data.strides[-2]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_surface_stride = outputs[0].strides[-2]

    # task function
    FP20_recip_CH_r = FP32_to_FP20(1/(CHin))
    pixel_in=Height
    ch_out=Width_in
    Ln_reg_bias=128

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
       
        w_for += CSB_Write(Ln_reg_bias+2 , wt_base_addr              )
        w_for += CSB_Write(Ln_reg_bias+3 , tp_feature_in_base_addr   )
        w_for += CSB_Write(Ln_reg_bias+4 , feature_in_surface_stride )
        w_for += CSB_Write(Ln_reg_bias+5 , feature_in_line_stride    )
        w_for += CSB_Write(Ln_reg_bias+6 , tp_feature_out_base_addr  )
        w_for += CSB_Write(Ln_reg_bias+7 , feature_out_surface_stride)
        w_for += CSB_Write(Ln_reg_bias+8 , feature_out_line_stride   )
        w_for += CSB_Write(Ln_reg_bias+9 , CHin                      )
        w_for += CSB_Write(Ln_reg_bias+10, Hin                       )
        w_for += CSB_Write(Ln_reg_bias+11, Win                       )
        w_for += CSB_Write(Ln_reg_bias+12, pixel_in                  )
        w_for += CSB_Write(Ln_reg_bias+13, FP20_recip_CH_r           )
        w_for += CSB_Write(Ln_reg_bias+14, 0                         )
        w_for += CSB_Write(Ln_reg_bias+15, Layer_Norm                )
        w_for += CSB_Write(Ln_reg_bias+16, 0                         )
        w_for += CSB_Write(Ln_reg_bias+17, 0b100000                  )
   
        w_for += While(CSB_Read(Ln_reg_bias+1)!=1) 
    func += w_for

# =============================================================================
# 2025-03-23 交付版（version 20250323，原 tasks_0323）
# =============================================================================

@Tasks.Register("ohbm.nn.norm", ohbm_accel.OHBM0323)
def Norm_v0323(func, args, outputs, attrs):
    device = args[0].device
    data, weight = args

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_base_addr = outputs[0].get_address()
    Layer_Norm = 0 if attrs.get("rms") else 1

    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHin_Padding_with_LTout = CHin_Padding

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_surface_stride = device.HBM_1Row_Bytes * Win * Hin
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_surface_stride = device.HBM_1Row_Bytes * Wout * Hout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_surface_stride = data.strides[-2]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_surface_stride = outputs[0].strides[-2]

    # task function
    FP20_recip_CH_r = FP32_to_FP20(1/(CHin))
    pixel_in=Height
    ch_out=Width_in
    Ln_reg_bias=128
    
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

        en_log2addr = 0xff00000000
        feature_in_addr = w_for.assign("feature_in_addr", tp_feature_in_base_addr, "uint64_t")
        wt_base_addr = w_for.assign("wt_base_addr", wt_base_addr, "uint64_t")
        feature_out_addr = w_for.assign("feature_out_addr", tp_feature_out_base_addr, "uint64_t")
        in_addr_low32bits = ir.Cast(feature_in_addr, "uint32_t")
        wt_addr_low32bits = ir.Cast(wt_base_addr, "uint32_t")
        out_addr_low32bits = ir.Cast(feature_out_addr, "uint32_t")
        addr_high32bits = ((feature_in_addr & en_log2addr) >> 32) + \
                          ((feature_out_addr & en_log2addr) >> 24) + \
                          ((wt_base_addr & en_log2addr) >> 16)

        w_for += CSB_Write(Ln_reg_bias+2 , wt_addr_low32bits         )
        w_for += CSB_Write(Ln_reg_bias+3 , in_addr_low32bits         )
        w_for += CSB_Write(Ln_reg_bias+4 , feature_in_surface_stride )
        w_for += CSB_Write(Ln_reg_bias+5 , feature_in_line_stride    )
        w_for += CSB_Write(Ln_reg_bias+6 , out_addr_low32bits        )
        w_for += CSB_Write(Ln_reg_bias+7 , feature_out_surface_stride)
        w_for += CSB_Write(Ln_reg_bias+8 , feature_out_line_stride   )
        w_for += CSB_Write(Ln_reg_bias+9 , CHin                      )
        w_for += CSB_Write(Ln_reg_bias+10, Hin                       )
        w_for += CSB_Write(Ln_reg_bias+11, Win                       )
        w_for += CSB_Write(Ln_reg_bias+12, Layer_Norm                )
        w_for += CSB_Write(Ln_reg_bias+13, FP20_recip_CH_r           )
        w_for += CSB_Write(Ln_reg_bias+14, addr_high32bits           )
        w_for += CSB_Write(Ln_reg_bias+15, 0                         )
        w_for += CSB_Write(Ln_reg_bias+16, 0                         )
        w_for += CSB_Write(Ln_reg_bias+17, 0b100000                  )
   
        w_for += While(CSB_Read(Ln_reg_bias+1)!=1) 
    func += w_for

# =============================================================================
# 2025-08-07 交付版 = vhk158 芯片档（version 20250807，原 tasks_0807）
# =============================================================================

@Tasks.Register("ohbm.nn.norm", ohbm_accel.OHBM0807)
def Norm_v0807(func, args, outputs, attrs):
    device = args[0].device
    data, weight = args

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape[-3:]
    Width_out = Width_in
    feature_in_base_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_base_addr = outputs[0].get_address()
    Layer_Norm = 0 if attrs.get("rms") else 1
    # Padding_Feature_Head = attrs.get("feature_head")
    Padding_Feature_Head = Head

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

    # 0807 new
    LN_MAX_CH_per_HEAD = 2**(math.floor(math.log2(Width_in)))
    INOUT_HEAD_MODE = 0 if LN_MAX_CH_per_HEAD>=device.L_Tout else 1
    CHout_Padding_with_LTout = CHout_div_LTout * device.L_Tout
    Head_x_CHout = Padding_Feature_Head*device.MAX_CH_per_HEAD if INOUT_HEAD_MODE==1 else Padding_Feature_Head*CHout_Padding_with_LTout
    Head_x_CH_div_LTout = Ceil(Head_x_CHout, device.L_Tout)
    LTout_div_CHout = Ceil(device.L_Tout, LN_MAX_CH_per_HEAD)
    Group_Head_Num = Head_x_CH_div_LTout if INOUT_HEAD_MODE==1 else Padding_Feature_Head

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_surface_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_surface_stride = device.HBM_1Row_Bytes * Wout * Hout * CHin_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_surface_stride = data.strides[-2]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_surface_stride = outputs[0].strides[-2]

    # Optional logical dimension for a zero-padded physical row. Default paths
    # keep their existing mean coefficient; only an explicit model attribute
    # changes it. This also preserves epsilon semantics unlike gain compensation.
    logical_channels = attrs.get('logical_channels', CHin)
    if not isinstance(logical_channels, int) or not 1 <= logical_channels <= CHin:
        raise ValueError('logical_channels must be within the physical norm width')
    FP20_recip_CH_r = FP32_to_FP20(1/logical_channels)
    pixel_in=Height
    ch_out=Width_in
    Ln_reg_bias=128
    reg15 = LTout_div_CHout + Head_x_CH_div_LTout*2**8 + Group_Head_Num*2**16 + INOUT_HEAD_MODE*2**24
    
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

        en_log2addr = 0xff00000000
        feature_in_addr = w_for.assign("feature_in_addr", tp_feature_in_base_addr, "uint64_t")
        wt_base_addr = w_for.assign("wt_base_addr", wt_base_addr, "uint64_t")
        feature_out_addr = w_for.assign("feature_out_addr", tp_feature_out_base_addr, "uint64_t")
        in_addr_low32bits = ir.Cast(feature_in_addr, "uint32_t")
        wt_addr_low32bits = ir.Cast(wt_base_addr, "uint32_t")
        out_addr_low32bits = ir.Cast(feature_out_addr, "uint32_t")
        addr_high32bits = ((feature_in_addr & en_log2addr) >> 32) + \
                          ((feature_out_addr & en_log2addr) >> 24) + \
                          ((wt_base_addr & en_log2addr) >> 16)

        w_for += CSB_Write(Ln_reg_bias+2 , wt_addr_low32bits         )
        w_for += CSB_Write(Ln_reg_bias+3 , in_addr_low32bits         )
        w_for += CSB_Write(Ln_reg_bias+4 , feature_in_surface_stride )
        w_for += CSB_Write(Ln_reg_bias+5 , feature_in_line_stride    )
        w_for += CSB_Write(Ln_reg_bias+6 , out_addr_low32bits        )
        w_for += CSB_Write(Ln_reg_bias+7 , feature_out_surface_stride)
        w_for += CSB_Write(Ln_reg_bias+8 , feature_out_line_stride   )
        w_for += CSB_Write(Ln_reg_bias+9 , CHin                      )
        w_for += CSB_Write(Ln_reg_bias+10, Padding_Feature_Head      )
        w_for += CSB_Write(Ln_reg_bias+11, Win                       )
        w_for += CSB_Write(Ln_reg_bias+12, Layer_Norm                )
        w_for += CSB_Write(Ln_reg_bias+13, FP20_recip_CH_r           )
        w_for += CSB_Write(Ln_reg_bias+14, addr_high32bits           )
        w_for += CSB_Write(Ln_reg_bias+15, reg15                     )
        w_for += CSB_Write(Ln_reg_bias+16, 0                         )
        w_for += CSB_Write(Ln_reg_bias+17, 0b100000                  )
   
        w_for += While(CSB_Read(Ln_reg_bias+1)!=1) 
    func += w_for
