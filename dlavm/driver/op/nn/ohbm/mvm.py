# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""MVM 家族 task（按算子分类，2026-11-10 由交付版本文件重组）。

收编 op：ohbm.nn.mvm / mvm_f16xf16 / conv2d 与 atom.ohbm.nn.{mvm,mvm_f16xi4,mvm_f16xf16,conv2d}；MVMMode 为各版本共享常量类（AST 全同，单份）。分节 = 交付版本升序；同文件同名 def 冲突时后版加 _v<版本> 后缀（再撞加序号），注册按 (op, device.version) 回退，见 README.md。
"""
import math
from dlavm import ne
from dlavm.adr import Op, Attrs
from dlavm.device import ohbm_accel
from dlavm.clib import FP32_to_FP20
from .... import ir
from ....ir import CSB_Write, CSB_Read, While
from ....basic import Tasks, Ceil, Ceil_Padding

# Compile-time flag for the csb_burst MVM attribute. backend.build lowers one
# graph at a time, so the atom can read the flag set by its driver.
_Q36_MVM_CSB_BURST = False

# =============================================================================
# 基线交付版 2025-02-19（version 20250312，原 tasks_0219）
# =============================================================================

@Tasks.Register("atom.ohbm.nn.mvm", ohbm_accel.OHBM)
def AtomMVMSingleTime(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      CHout_Split_Times_minus1, relu_en, reg_16,
                      wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                      feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
                      feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
                      reg_17, reg_18, reg_19_y, reg_20_x, reg_26, reg_27, reg_28, mode):
    onchip_mode = 0
    block += CSB_Write (2 , CHin                      )
    block += CSB_Write (3 , Win                       )
    block += CSB_Write (4 , Hin                       )
    block += CSB_Write (5 , Wout                      )
    block += CSB_Write (6 , Hout                      )
    block += CSB_Write (7 , CHout                     )
    block += CSB_Write (8 , CHout_offset              )
    block += CSB_Write (9 , CHout_Split_Times_minus1  )
    block += CSB_Write (10, feature_in_addr           )
    block += CSB_Write (11, wt_base_addr              )
    block += CSB_Write (12, wt_bits_in_one_CHout      )
    block += CSB_Write (13, feature_out_addr          )
    block += CSB_Write (14, relu_en                   )
    block += CSB_Write (15, onchip_mode               )
    block += CSB_Write (16, reg_16                    )
    block += CSB_Write (17, reg_17                    )
    block += CSB_Write (18, reg_18                    )

    block += CSB_Write (19, reg_19_y                  )
    block += CSB_Write (20, reg_20_x                  )
    block += CSB_Write (21, 0                         )
    block += CSB_Write (22, wt_ch_group_reg           )
    block += CSB_Write (23, t_quant_block_reg         )
    block += CSB_Write (24, Last_Group_CHin           )

    block += CSB_Write (25, BN_base_addr              )
    block += CSB_Write (26, reg_26                    )
    block += CSB_Write (27, reg_27                    )
    block += CSB_Write (28, reg_28                    )
    block += CSB_Write (29, feature_in_surface_stride )
    block += CSB_Write (30, feature_in_line_stride    )
    block += CSB_Write (31, feature_out_surface_stride)
    block += CSB_Write (32, feature_out_line_stride   )

    block += CSB_Write (33, mode                      )
    block += While(CSB_Read(1)!=1)

@Tasks.Register("atom.ohbm.nn.mvm_f16xi4", ohbm_accel.OHBM)
def AtomMVMSingleTime_v0219(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      CHout_Split_Times_minus1, relu_en, wt_reuse, dat_reuse,
                      wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                      feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
                      feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    if mode not in [MVMMode.bn, MVMMode.bn_argmax]:
        BN_base_addr = 0
    if mode not in [MVMMode.bn_argmax]:
        CHout_Split_Times_minus1 = 0
    reg_16 = dat_reuse*2 + wt_reuse
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
         0, 0, MVMMode.reg_19_y, MVMMode.reg_20_x, 0, 0, 0, mode)

@Tasks.Register("atom.ohbm.nn.conv2d", ohbm_accel.OHBM)
def AtomMVMSingleTime_v0219_b2(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      relu_en, wt_reuse, dat_reuse, Py_now, Px, Ky, Kx, Sy, Sx,
                      feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
                      feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    CHout_Split_Times_minus1 = 0
    wt_ch_group_reg = 0
    t_quant_block_reg = 0
    Last_Group_CHin = 0
    reg_16 = dat_reuse*2 + wt_reuse
    reg_17 = 1
    reg_19_y = Py_now + (Sy << (device.log2_P)) + (Ky << (device.log2_P + device.log2_S))
    reg_20_x = Px + (Sx << (device.log2_P)) + (Kx << (device.log2_P + device.log2_S))
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
         reg_17, 0, reg_19_y, reg_20_x, 0, 0, 0, mode)

@Tasks.Register("atom.ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM)
def AtomMVMSingleTime_v0219_b3(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      wt_reuse, dat_reuse, reg_17, reg_18, reg_26, reg_27, reg_28,
                      feature_in_addr, feature_in_head_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout,
                      feature_out_addr, feature_out_head_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    BN_base_addr = 0
    CHout_Split_Times_minus1 = 0
    wt_ch_group_reg = 0
    t_quant_block_reg = 0
    Last_Group_CHin = 0
    relu_en = 0
    reg_16 = dat_reuse*2 + wt_reuse
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_head_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_head_stride, feature_out_line_stride, 
         reg_17, reg_18, MVMMode.reg_19_y, MVMMode.reg_20_x, reg_26, reg_27, reg_28, mode)

@Tasks.Register("ohbm.nn.mvm", ohbm_accel.OHBM)
def MVM(func, args, outputs, attrs):
    if len(args) > 3:
        raise RuntimeError("not support res in mvm")
    device = args[0].device

    mode = MVMMode.norm
    if len(args) == 2:
        data, weight = args
    elif len(args) == 3:
        data, weight, bn = args
        if attrs.get("argmax"):
            mode = MVMMode.bn_argmax
        else:
            mode = MVMMode.bn

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape[-3:]
    Width_out = weight.shape[0]
    if hasattr(data, "heads"):
        Head, Width_in = 1, Width_in*data.heads[-1]
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    BN_base_addr = 0
    feature_out_addr = outputs[0].get_address()
    relu_en = attrs.get("relu", 0)
    if mode in [MVMMode.bn, MVMMode.bn_argmax]:
        BN_base_addr = bn.get_address()
    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    WT_CHin_div_Tin = Ceil(CHin, device.Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*device.Tin
    WT_CHout_Padding_with_Tout = CHout_div_Tout*device.Tout

    WT_CH_Tgroup = (device.T_quant_block*Sparsity_Factor*device.HBM_AXI_DATA_WIDTH//device.WT_quant_scale_DW)
    WT_scale_group_nums = ((WT_CHin_Padding_with_Tin+WT_CH_Tgroup-1)//WT_CH_Tgroup)
    WT_scale_bits = (WT_CHout_Padding_with_Tout*device.HBM_AXI_DATA_WIDTH*WT_scale_group_nums)
    WT_SIZE_IN_BYTES = (((WT_CHout_Padding_with_Tout*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))
    WT_BYTES_per_CH = WT_SIZE_IN_BYTES//WT_CHout_Padding_with_Tout
    log2_WT_CH_Tgroup = int(math.log2(WT_CH_Tgroup))
    Last_Group_CHin = ne.If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)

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

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding*device.MAX_DAT_DW))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout)*device.Tout

    tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
    if tp_out_ch_slice>out_ch_slice:
        out_ch_slice=tp_out_ch_slice//2
    else:
        out_ch_slice=tp_out_ch_slice
    
    if out_ch_slice>device.MAX_BN_CH:
        out_ch_slice=device.MAX_BN_CH
 
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice

    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
        
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*CHin_Padding*Win*Hin*(CHout_Split_Times_minus1+1)*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*CHin_Padding*Win*Hin*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    wt_ch_group_reg = (log2_WT_CH_Tgroup << device.log2_CH) + WT_CH_Tgroup
    t_quant_block_reg = (device.log2_T_quant_block << device.log2_CH) + device.T_quant_block

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xi4", device)

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
            ch = ch_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                CH_in_now = CHin
                CH_out_offset = ch*out_ch_slice
                W_in_offset = w*out_w_slice
                W_out_offset = w*out_w_slice
                CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                dma_dat_reuse_now = 0
                dma_wt_reuse_now = ne.If(w, 1, 0)
                W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                task(w_for, CH_in_now, 1, W_in_now, CH_out_offset, CH_out_now, 1, W_out_now,
                     CHout_Split_Times_minus1, relu_en, dma_wt_reuse_now, dma_dat_reuse_now,
                     wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                     feature_in_addr+device.HBM_1Row_Bytes*W_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_per_CH//device.HBM_Port*out_ch_slice*ch, WT_BYTES_per_CH*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*out_ch_slice//(device.L_Tout//2)),
                     feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            ch_for += w_for
        _then += ch_for
    with t_if.else_block as _else:
        with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
            w = w_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                CH_in_now = CHin
                CH_out_offset = ch*out_ch_slice
                W_in_offset = w*out_w_slice
                W_out_offset = w*out_w_slice
                CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                dma_wt_reuse_now = 0
                dma_dat_reuse_now = ne.If(ch, 1, 0)
                W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                task(ch_for, CH_in_now, 1, W_in_now, CH_out_offset, CH_out_now, 1, W_out_now,
                     CHout_Split_Times_minus1, relu_en, dma_wt_reuse_now, dma_dat_reuse_now,
                     wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                     feature_in_addr+device.HBM_1Row_Bytes*W_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_per_CH//device.HBM_Port*out_ch_slice*ch, WT_BYTES_per_CH*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*out_ch_slice//(device.L_Tout//2)),
                     feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            w_for += ch_for
        _else += w_for
    func += t_if

@Tasks.Register("ohbm.nn.conv2d", ohbm_accel.OHBM)
def Conv2d(func, args, outputs, attrs):
    device = args[0].device

    mode = MVMMode.bn
    data, weight, bn = args

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape
    Ky, Kx, _, Width_out = weight.shape
    Hout, Wout, _ = outputs[0].shape
    if hasattr(data, "heads"):
        Head, Width_in = 1, Width_in*data.heads[-1]
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    BN_base_addr = 0
    feature_out_addr = outputs[0].get_address()
    relu_en = attrs.get("relu", 0)
    if mode in [MVMMode.bn, MVMMode.bn_argmax]:
        BN_base_addr = bn.get_address()
    # pre process
    Tb = 1
    Hin, Win = Head, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = Hout, Wout
    CHout = Ceil_Padding(Width_out, device.Tout)
    Sy, Sx = attrs.get("strides")
    Py, Px = attrs.get("padding")
    Ky, Kx = Ky, Kx
    T_quant_block = device.T_quant_block
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    WT_CHin_div_Tin = Ceil(CHin, device.Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*device.Tin
    WT_CHout_Padding_with_Tout = CHout_div_Tout*device.Tout

    WT_CHin_Padding_with_Tin = (WT_CHin_div_Tin*device.Tin)
    WT_CHout_Padding_with_Tout = (CHout_div_Tout*device.Tout)
    WT_CHin_div_Tblock       = Ceil(WT_CHin_Padding_with_Tin, T_quant_block)
    Tblock_div_Tin           = (T_quant_block//device.Tin)
    
    CHin_WT_Bytes            = (WT_CHin_Padding_with_Tin*WT_DW//8)
    WT_CHin_div_Tin          = Ceil(CHin, device.Tin)
    WT_SIZE_IN_BYTES         = ((Kx*Ky*WT_CHout_Padding_with_Tout*WT_CHin_Padding_with_Tin*WT_DW)>>3)
    WT_BYTES_PER_CHOUT       = (WT_SIZE_IN_BYTES//WT_CHout_Padding_with_Tout)
    WT_NUM_DIV_TIN           = (WT_CHout_Padding_with_Tout*WT_CHin_div_Tin)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_surface_stride = device.HBM_1Row_Bytes * Win * Hin
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_surface_stride = device.HBM_1Row_Bytes * Wout * Hout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_surface_stride = data.strides[-2]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_surface_stride = outputs[0].strides[-2]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =Ky*dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_BYTES_PER_CHOUT*device.Tout*8
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)

    """
    TODO: min_dat_depth > device.ID0_BRAM_DEPTH: return error
    """

    # ir: create local variable
    mininum_bw=0
    overlap=Ky-Sy
    CHout_in_each_split=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout)*device.Tout
    
    tp_CHout_in_each_split=(1<<int(math.log2(CHout_in_each_split)))
    CHout_in_each_split = ne.If(tp_CHout_in_each_split>CHout_in_each_split, tp_CHout_in_each_split//2, tp_CHout_in_each_split)
    CHout_Split_Times = ne.If(CHout_in_each_split < CHout, (CHout+CHout_in_each_split-1)//CHout_in_each_split, 1)
    last_CHout_in_each_split = ne.If(CHout%CHout_in_each_split, CHout%CHout_in_each_split, CHout_in_each_split)

    Hout_first  = func.assign("Hout_first", Hout, "int")
    Hin_first   = func.assign("Hin_first", Hin, "int")
    Hout_middle = func.assign("Hout_middle", Hout, "int")
    Hin_middle  = func.assign("Hin_middle", Hin, "int")
    t_if = ir.If(Hin>device.TOTAL_DAT_BRAM_BITS//dat_bits_per_row)
    with t_if.then_block as _then:
        Hout_first  = _then.assign_var(Hout_first , ((device.TOTAL_DAT_BRAM_BITS//dat_bits_per_row)+Py-Ky)//Sy+1  )
        Hin_first   = _then.assign_var(Hin_first  , (Hout_first-1)*Sy+Ky-Py                                       )
        Hout_middle = _then.assign_var(Hout_middle, ((device.TOTAL_DAT_BRAM_BITS//dat_bits_per_row)-Ky)//Sy+1     )
        Hin_middle  = _then.assign_var(Hin_middle , (Hout_middle-1)*Sy+Ky                                         )
    func += t_if

    Hout_first = ne.If(Hout_first>=Hout, Hout, Hout_first)
    Hin_first = ne.If(Hout_first>=Hout, Hin, Hin_first)

    Hout_Split_Times = ne.If((Hout-Hout_first)%Hout_middle, (Hout-Hout_first)//Hout_middle+2, (Hout-Hout_first)//Hout_middle+1)
    Hout_last = ne.If((Hout-Hout_first)%Hout_middle, (Hout-Hout_first)%Hout_middle, Hout_middle)

    Hin_last=Hin-Hin_first+overlap-(Hout_Split_Times-2)*(Hin_middle-overlap)

    total_clks_if_reuse_wt=Tb*(dat_bits_per_row*Hin+dat_bits_per_row*overlap*(Hout_Split_Times-1))*(CHout_Split_Times)*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(dat_bits_per_row*Hin+dat_bits_per_row*overlap*(Hout_Split_Times-1))*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES*(Hout_Split_Times)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")
    Hout_Split_Times = func.assign("Hout_Split_Times", Hout_Split_Times, "int")
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")

    task = Tasks.Get("atom.ohbm.nn.conv2d", device)

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("ch", 0, CHout_Split_Times, 1) as ch_for:
            ch = ch_for.var
            with ir.For("h", 0, Hout_Split_Times, 1) as h_for:
                h = h_for.var
                CH_in_now = CHin
                dma_dat_reuse_now = 0
                CH_out_offset = ch*CHout_in_each_split
                CH_out_now = ne.If(ch < CHout_Split_Times-1, CHout_in_each_split, last_CHout_in_each_split)
                dma_wt_reuse_now = ne.If(h, 1, 0)
                H_in_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hin_last, Hin_middle), Hin_first)
                H_out_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hout_last, Hout_middle), Hout_first)
                H_in_offset = ne.If(h, (Hin_first-overlap)+(h-1)*(Hin_middle-overlap), 0)
                H_out_offset = ne.If(h, (Hout_first)+(h-1)*(Hout_middle), 0)
                Py_now = ne.If(h, 0, Py)
                task(h_for, CH_in_now, H_in_now, Win, CH_out_offset, CH_out_now, H_out_now, Wout,
                     relu_en, dma_wt_reuse_now, dma_dat_reuse_now, Py_now, Px, Ky, Kx, Sy, Sx,
                     feature_in_addr+feature_in_line_stride*H_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_PER_CHOUT//device.HBM_Port*CHout_in_each_split*ch, WT_BYTES_PER_CHOUT*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*CHout_in_each_split//(device.L_Tout//2)),
                     feature_out_addr+feature_out_line_stride*H_out_offset+feature_out_surface_stride*(ch*CHout_in_each_split//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            ch_for += h_for
        _then += ch_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Hout_Split_Times, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times, 1) as ch_for:
                ch = ch_for.var
                CH_in_now = CHin
                dma_wt_reuse_now = 0
                CH_out_offset = ch*CHout_in_each_split
                CH_out_now = ne.If(ch < CHout_Split_Times-1, CHout_in_each_split, last_CHout_in_each_split)
                dma_dat_reuse_now = ne.If(ch, 1, 0)
                H_in_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hin_last, Hin_middle), Hin_first)
                H_out_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hout_last, Hout_middle), Hout_first)
                H_in_offset = ne.If(h, (Hin_first-overlap)+(h-1)*(Hin_middle-overlap), 0)
                H_out_offset = ne.If(h, (Hout_first)+(h-1)*(Hout_middle), 0)
                Py_now = ne.If(h, 0, Py)
                task(ch_for, CH_in_now, H_in_now, Win, CH_out_offset, CH_out_now, H_out_now, Wout,
                     relu_en, dma_wt_reuse_now, dma_dat_reuse_now, Py_now, Px, Ky, Kx, Sy, Sx,
                     feature_in_addr+feature_in_line_stride*H_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_PER_CHOUT//device.HBM_Port*CHout_in_each_split*ch, WT_BYTES_PER_CHOUT*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*CHout_in_each_split//(device.L_Tout//2)),
                     feature_out_addr+feature_out_line_stride*H_out_offset+feature_out_surface_stride*(ch*CHout_in_each_split//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            h_for += ch_for
        _else += h_for
    func += t_if

@Tasks.Register("ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM)
def MVMF16xF16(func, args, outputs, attrs):
    device = args[0].device

    mode = MVMMode.norm
    data, weight = args
    
    w_trp = attrs.get("w_trp")
    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Tin = device.s_Tin
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Weight_Head = weight.shape[0]
    if hasattr(data, "heads"):
        Feature_Head = data.heads[0]
    if w_trp:
        Width_out = weight.shape[-2]
        MAX_CH_per_HEAD = Width_in
    else:
        Width_out = weight.shape[-1]
        MAX_CH_per_HEAD = Width_out
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_addr = outputs[0].get_address()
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

    Head_x_CHin           = Feature_Head//Weight_Head*CHin
    Head_x_CHin_div_LTout = (Head_x_CHin+device.L_Tout-1)//device.L_Tout
    LTout_div_CHin        = device.L_Tout//MAX_CH_per_HEAD # MAX_CH_per_HEAD
    Head_x_CH_div_LTout   = (Feature_Head//Weight_Head+LTout_div_CHin-1)//LTout_div_CHin

    WT_CHin                 = device.MAX_TOKEN
    WT_CHout                = MAX_CH_per_HEAD
    WT_CHin_div_Tin = Ceil(CHin, Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
    WT_CHout_Padding_with_Tout = Ceil(WT_CHout, device.Tout)*device.Tout

    WT_BYTES_PER_HEAD       = (WT_CHout_Padding_with_Tout * WT_CHin_Padding_with_Tin * device.MAX_DAT_DW // 8)
    WT_BYTES_PER_CHOUT      = (WT_BYTES_PER_HEAD//WT_CHout_Padding_with_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    WT_HEAD_STRIDE          = ((device.MAX_DAT_DW*WT_CHout//8)*device.MAX_TOKEN//device.HBM_Port)
    WT_LINE_STRIDE          = ((device.MAX_DAT_DW*device.Tout//8)*device.MAX_TOKEN//device.HBM_Port)
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(weight, "strides"):
        WT_LINE_STRIDE = weight.strides[-1]
        WT_HEAD_STRIDE = weight.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if w_trp:
        dat_bits_per_row_all_Head=Win*(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW)
    else:
        dat_bits_per_row_all_Head=Win*(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head)
    min_dat_depth            =dat_bits_per_row_all_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout_per_Head=device.Tout*WT_CHin_Padding_with_Tin*device.MAX_DAT_DW
    min_wt_depth             =wt_bits_per_Tout_per_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    '''
    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm_f16xf16 driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)
    '''

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        if w_trp:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW))
        else:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout_per_Head)*device.Tout

    if isinstance(out_ch_slice, ne.Expr):
        tp_out_ch_slice=ne.Numb(1) << (out_ch_slice.log2().cast_int())
        # tp_out_ch_slice=1
        out_ch_slice = ne.If(tp_out_ch_slice>out_ch_slice, tp_out_ch_slice//2, tp_out_ch_slice)
        out_ch_slice = func.assign("tp_out_ch_slice", out_ch_slice, "int")
    else:
        tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
    
    out_ch_slice = ne.If(out_ch_slice>device.MAX_BN_CH, device.MAX_BN_CH, out_ch_slice)
    out_ch_slice = ne.If(out_ch_slice<CHout, out_ch_slice, CHout)
    out_ch_slice = func.assign("out_ch_slice", out_ch_slice, "int")
    CHout_Split_Times = ne.If(out_ch_slice<CHout, (CHout+out_ch_slice-1)//out_ch_slice, 1)
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")
    out_ch_slice_last = ne.If(CHout%out_ch_slice, CHout%out_ch_slice, out_ch_slice)
    out_ch_slice_last = func.assign("out_ch_slice_last", out_ch_slice_last, "int")

    '''
    if out_ch_slice>device.MAX_BN_CH:
        out_ch_slice=device.MAX_BN_CH
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice
    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
    '''
        
    L_Tout_DAT_DW = device.L_Tout*device.MAX_DAT_DW
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win*(CHout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xf16", device)

    reg_17 = 3
    reg_18 = FP32_to_FP20(1.0)
    reg_26 = 0
    reg_27 = (Head_x_CH_div_LTout << 8) + LTout_div_CHin
    reg_28 = 2
    if attrs.get("w_trp"):
        reg_17 = 2
        reg_18 = FP32_to_FP20(1/math.sqrt(Width_in))
        reg_28 = 1
    else:
        reg_26 = WT_LINE_STRIDE

    H_in_now = Feature_Head // Weight_Head
    H_out_now = H_in_now
    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                    w = w_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_dat_reuse_now = 0
                    dma_wt_reuse_now = ne.If(w, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                    tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT//device.HBM_Port*out_ch_slice*ch+h*WT_HEAD_STRIDE;                    
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(w_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                ch_for += w_for
            h_for += ch_for
        _then += h_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                    ch = ch_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_wt_reuse_now = 0
                    dma_dat_reuse_now = ne.If(ch, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                    tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT//device.HBM_Port*out_ch_slice*ch+h*WT_HEAD_STRIDE;                    
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(ch_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                w_for += ch_for
            h_for += w_for
        _else += h_for
    func += t_if

class MVMMode:

    norm = 0b001111
    bn = 0b011111
    bn_argmax = 0b111111

    device = ohbm_accel.OHBM
    Py, Px = 0, 0
    Sy, Sx = 1, 1
    Ky, Kx = 1, 1
    reg_19_y = Py + (Sy << (device.log2_P)) + (Ky << (device.log2_P + device.log2_S))
    reg_20_x = Px + (Sx << (device.log2_P)) + (Kx << (device.log2_P + device.log2_S))

# =============================================================================
# 2025-03-23 交付版（version 20250323，原 tasks_0323）
# =============================================================================

@Tasks.Register("atom.ohbm.nn.mvm", ohbm_accel.OHBM0323)
def AtomMVMSingleTime_v0323(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      CHout_Split_Times_minus1, relu_en, reg_16,
                      wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                      feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
                      feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
                      reg_17, reg_18, reg_19_y, reg_20_x, reg_26, reg_27, reg_28, mode):
    onchip_mode = 0
    en_log2addr = 0xff00000000
    feature_in_addr = block.assign("feature_in_addr", feature_in_addr, "uint64_t")
    wt_base_addr = block.assign("wt_base_addr", wt_base_addr, "uint64_t")
    feature_out_addr = block.assign("feature_out_addr", feature_out_addr, "uint64_t")
    in_addr_low32bits = ir.Cast(feature_in_addr, "uint32_t")
    wt_addr_low32bits = ir.Cast(wt_base_addr, "uint32_t")
    out_addr_low32bits = ir.Cast(feature_out_addr, "uint32_t")
    if BN_base_addr:
        BN_base_addr = block.assign("BN_base_addr", BN_base_addr, "uint64_t")
        addr_high32bits = ((BN_base_addr & en_log2addr) >> 8)
        BN_addr_low32bits = ir.Cast(BN_base_addr, "uint32_t")
    else:
        addr_high32bits = 0
        BN_addr_low32bits = 0
    addr_high32bits += ((feature_in_addr & en_log2addr) >> 32) + \
                       ((feature_out_addr & en_log2addr) >> 24) + \
                       ((wt_base_addr & en_log2addr) >> 16)

    if _Q36_MVM_CSB_BURST:
        values = [CHin, Win, Hin, Wout, Hout, CHout, CHout_offset,
                  CHout_Split_Times_minus1, in_addr_low32bits, wt_addr_low32bits,
                  wt_bits_in_one_CHout, out_addr_low32bits, relu_en, onchip_mode,
                  reg_16, reg_17, reg_18, reg_19_y, reg_20_x, 0,
                  wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                  BN_addr_low32bits, reg_26, reg_27, reg_28,
                  feature_in_surface_stride, feature_in_line_stride,
                  feature_out_surface_stride, feature_out_line_stride,
                  ir.Cast(addr_high32bits, "uint32_t"), mode]
        _a = [_v.simplify() if isinstance(_v, ne.Expr) else _v for _v in values]
        block += ir.ExternCall("CSB_Write_Burst_33", [2] + _a)
    else:
        block += CSB_Write (2 , CHin                                    )
        block += CSB_Write (3 , Win                                     )
        block += CSB_Write (4 , Hin                                     )
        block += CSB_Write (5 , Wout                                    )
        block += CSB_Write (6 , Hout                                    )
        block += CSB_Write (7 , CHout                                   )
        block += CSB_Write (8 , CHout_offset                            )
        block += CSB_Write (9 , CHout_Split_Times_minus1                )
        block += CSB_Write (10, in_addr_low32bits                       )
        block += CSB_Write (11, wt_addr_low32bits                       )
        block += CSB_Write (12, wt_bits_in_one_CHout                    )
        block += CSB_Write (13, out_addr_low32bits                      )
        block += CSB_Write (14, relu_en                                 )
        block += CSB_Write (15, onchip_mode                             )
        block += CSB_Write (16, reg_16                                  )
        block += CSB_Write (17, reg_17                                  )
        block += CSB_Write (18, reg_18                                  )

        block += CSB_Write (19, reg_19_y                                )
        block += CSB_Write (20, reg_20_x                                )
        block += CSB_Write (21, 0                                       )
        block += CSB_Write (22, wt_ch_group_reg                         )
        block += CSB_Write (23, t_quant_block_reg                       )
        block += CSB_Write (24, Last_Group_CHin                         )

        block += CSB_Write (25, BN_addr_low32bits                       )
        block += CSB_Write (26, reg_26                                  )
        block += CSB_Write (27, reg_27                                  )
        block += CSB_Write (28, reg_28                                  )
        block += CSB_Write (29, feature_in_surface_stride               )
        block += CSB_Write (30, feature_in_line_stride                  )
        block += CSB_Write (31, feature_out_surface_stride              )
        block += CSB_Write (32, feature_out_line_stride                 )
        block += CSB_Write (33, ir.Cast(addr_high32bits, "uint32_t")    )

        block += CSB_Write (34, mode                      )
    block += While(CSB_Read(1)!=1)

@Tasks.Register("atom.ohbm.nn.mvm_f16xi4", ohbm_accel.OHBM0323)
def AtomMVMSingleTime_v0323_b2(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      CHout_Split_Times_minus1, relu_en, wt_reuse, dat_reuse,
                      wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                      feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
                      feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    BN_mode = 1
    if mode not in [MVMMode.bn, MVMMode.bn_argmax]:
        BN_base_addr = 0
        BN_mode = 0
    if mode not in [MVMMode.bn_argmax]:
        CHout_Split_Times_minus1 = 0
    reg_16 = dat_reuse*2 + wt_reuse + BN_mode*4
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
         1, 0, MVMMode.reg_19_y, MVMMode.reg_20_x, 0, 0, 0, mode)

@Tasks.Register("atom.ohbm.nn.conv2d", ohbm_accel.OHBM0323)
def AtomMVMSingleTime_v0323_b3(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      relu_en, wt_reuse, dat_reuse, Py_now, Px, Ky, Kx, Sy, Sx,
                      feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
                      feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    CHout_Split_Times_minus1 = 0
    wt_ch_group_reg = 0
    t_quant_block_reg = 0
    Last_Group_CHin = 0
    BN_mode = 1
    reg_16 = dat_reuse*2 + wt_reuse + BN_mode*4
    reg_17 = 2
    reg_19_y = Py_now + (Sy << (device.log2_P)) + (Ky << (device.log2_P + device.log2_S))
    reg_20_x = Px + (Sx << (device.log2_P)) + (Kx << (device.log2_P + device.log2_S))
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_surface_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_surface_stride, feature_out_line_stride, 
         reg_17, 0, reg_19_y, reg_20_x, 0, 0, 0, mode)

@Tasks.Register("atom.ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM0323)
def AtomMVMSingleTime_v0323_b4(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
                      wt_reuse, dat_reuse, reg_17, reg_18, reg_26, reg_27, reg_28,
                      feature_in_addr, feature_in_head_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout,
                      feature_out_addr, feature_out_head_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    BN_base_addr = 0
    CHout_Split_Times_minus1 = 0
    wt_ch_group_reg = 0
    t_quant_block_reg = 0
    Last_Group_CHin = 0
    relu_en = 0
    reg_16 = dat_reuse*2 + wt_reuse
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_head_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_head_stride, feature_out_line_stride, 
         reg_17, reg_18, MVMMode.reg_19_y, MVMMode.reg_20_x, reg_26, reg_27, reg_28, mode)

@Tasks.Register("ohbm.nn.mvm", ohbm_accel.OHBM0323)
def MVM_v0323(func, args, outputs, attrs):

    # if len(args) > 3:
    #     raise RuntimeError("not support res in mvm")
    device = args[0].device

    mode = MVMMode.norm
    if len(args) == 2:
        data, weight = args

    elif len(args) == 3:
        data, weight, bn = args
        if attrs.get("argmax"):
            mode = MVMMode.bn_argmax
        else:
            if attrs.get("out_offset", 0):
                mode = MVMMode.norm
            else:
                mode = MVMMode.bn
    elif len(args) == 4:
        data, weight, bn, input = args
        mode = MVMMode.bn
    else:
        raise RuntimeError("not support res in mvm")
    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in = data.shape[-3:]
    Width_out = weight.shape[0]
    if hasattr(data, "heads"):
        Head, Width_in = 1, Width_in*data.heads[-1]
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    BN_base_addr = 0
    feature_out_addr = outputs[0].get_address()

    #********************************
    if len(args) == 4:
        # data, weight, bn, input = args
        if attrs.get("out_offset", 0):
            feature_out_addr = input.get_address() + attrs.get("out_offset", 0)
        elif attrs.get("in_offset", 0):
            feature_in_addr = data.get_address() + attrs.get("in_offset", 0)

    #********************************
    relu_en = attrs.get("relu", 0)
    if mode in [MVMMode.bn, MVMMode.bn_argmax]:
         BN_base_addr = bn.get_address() + attrs.get("bn_offset", 0)

    if len(args) == 3:
        data, weight, input = args
        if attrs.get("out_offset", 0):
            feature_out_addr = input.get_address() + attrs.get("out_offset", 0)
    elif len(args) == 4:
        data, weight, bn, input = args
        if attrs.get("in_offset", 0):
            feature_in_addr = input.get_address() + attrs.get("in_offset", 0)
##################################################
    if attrs.get("token_index") is not None:
        # 正确从 attrs 获取值，而不是从 args 强行解包
        token_index = attrs.get("token_index")
        expert_index = attrs.get("expert_index")
        
        Head, Height, Width_in = data.shape[-3:]
        feature_in_addr = feature_in_addr + token_index * Width_in * 16 / 8 / 32
        cal_mode = attrs.get("cal_mode")
        if (cal_mode==2):
            wt_base_addr = wt_base_addr + expert_index * 26624
        else:
            wt_base_addr = wt_base_addr + expert_index * 25344
    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    WT_CHin_div_Tin = Ceil(CHin, device.Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*device.Tin
    WT_CHout_Padding_with_Tout = CHout_div_Tout*device.Tout

    WT_CH_Tgroup = (device.T_quant_block*Sparsity_Factor*device.s_HBM_AXI_DATA_WIDTH//device.WT_quant_scale_DW)
    WT_scale_group_nums = ((WT_CHin_Padding_with_Tin+WT_CH_Tgroup-1)//WT_CH_Tgroup)
    WT_scale_bits = (WT_CHout_Padding_with_Tout*device.s_HBM_AXI_DATA_WIDTH*WT_scale_group_nums)
    WT_SIZE_IN_BYTES = (((WT_CHout_Padding_with_Tout*WT_CHin_Padding_with_Tin*WT_DW)>>3)+((WT_scale_bits)>>3))
    WT_BYTES_per_CH = WT_SIZE_IN_BYTES//WT_CHout_Padding_with_Tout
    log2_WT_CH_Tgroup = int(math.log2(WT_CH_Tgroup))
    Last_Group_CHin = ne.If(WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CHin_Padding_with_Tin%WT_CH_Tgroup, WT_CH_Tgroup)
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

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding*device.MAX_DAT_DW))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout)*device.Tout

    tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
    if tp_out_ch_slice>out_ch_slice:
        out_ch_slice=tp_out_ch_slice//2
    else:
        out_ch_slice=tp_out_ch_slice
    
    #===========================
    #   need to modify
    #===========================
    # if(mode == MVMMode.bn & out_ch_slice>device.MAX_BN_CH):
    if(out_ch_slice>device.MAX_BN_CH):
        out_ch_slice=device.MAX_BN_CH
 
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice

    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
        
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*CHin_Padding*Win*Hin*(CHout_Split_Times_minus1+1)*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*CHin_Padding*Win*Hin*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    wt_ch_group_reg = (log2_WT_CH_Tgroup << device.log2_CH) + WT_CH_Tgroup
    t_quant_block_reg = (device.log2_T_quant_block << device.log2_CH) + device.T_quant_block

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xi4", device)

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
            ch = ch_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                CH_in_now = CHin
                CH_out_offset = ch*out_ch_slice
                W_in_offset = w*out_w_slice
                W_out_offset = w*out_w_slice
                CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                dma_dat_reuse_now = 0
                dma_wt_reuse_now = ne.If(w, 1, 0)
                W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                task(w_for, CH_in_now, 1, W_in_now, CH_out_offset, CH_out_now, 1, W_out_now,
                     CHout_Split_Times_minus1, relu_en, dma_wt_reuse_now, dma_dat_reuse_now,
                     wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                     feature_in_addr+device.HBM_1Row_Bytes*W_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_per_CH//device.HBM_Port*out_ch_slice*ch, WT_BYTES_per_CH*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*out_ch_slice//(device.L_Tout//2)),
                     feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+feature_out_surface_stride*(ch*out_ch_slice//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            ch_for += w_for
        _then += ch_for
    with t_if.else_block as _else:
        with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
            w = w_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                CH_in_now = CHin
                CH_out_offset = ch*out_ch_slice
                W_in_offset = w*out_w_slice
                W_out_offset = w*out_w_slice
                CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                dma_wt_reuse_now = 0
                dma_dat_reuse_now = ne.If(ch, 1, 0)
                W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                task(ch_for, CH_in_now, 1, W_in_now, CH_out_offset, CH_out_now, 1, W_out_now,
                     CHout_Split_Times_minus1, relu_en, dma_wt_reuse_now, dma_dat_reuse_now,
                     wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
                     feature_in_addr+device.HBM_1Row_Bytes*W_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_per_CH//device.HBM_Port*out_ch_slice*ch, WT_BYTES_per_CH*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*out_ch_slice//(device.L_Tout//2)),
                     feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+feature_out_surface_stride*(ch*out_ch_slice//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            w_for += ch_for
        _else += w_for
    func += t_if

@Tasks.Register("ohbm.nn.conv2d", ohbm_accel.OHBM0323)
def Conv2d_v0323(func, args, outputs, attrs):
    device = args[0].device

    mode = MVMMode.bn
    data, weight, bn = args

    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Sparsity_Factor = 1
    Head, Height, Width_in, bs = data.shape
    Ky, Kx, _, Width_out = weight.shape
    Hout, Wout, _ = outputs[0].shape
    if hasattr(data, "heads"):
        Head, Width_in = 1, Width_in*data.heads[-1]
    addr_offset = 0
    if attrs.get("addr_offset") is True:
        addr_offset = int(2*attrs.get("split_num")*Head*Height*Ceil_Padding(Width_in, device.L_Tout)/device.HBM_Port)
    feature_in_addr = data.get_address() + addr_offset
    wt_base_addr = weight.get_address()
    BN_base_addr = 0
    feature_out_addr = outputs[0].get_address()
    relu_en = attrs.get("relu", 0)
    if mode in [MVMMode.bn, MVMMode.bn_argmax]:
        BN_base_addr = bn.get_address()
    # pre process
    Tb = 1
    Hin, Win = Head, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = Hout, Wout
    CHout = Ceil_Padding(Width_out, device.Tout)
    Sy, Sx = attrs.get("strides")
    Py, Px = attrs.get("padding")
    Ky, Kx = Ky, Kx
    T_quant_block = device.T_quant_block
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    WT_CHin_div_Tin = Ceil(CHin, device.Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*device.Tin
    WT_CHout_Padding_with_Tout = CHout_div_Tout*device.Tout

    WT_CHin_Padding_with_Tin = (WT_CHin_div_Tin*device.Tin)
    WT_CHout_Padding_with_Tout = (CHout_div_Tout*device.Tout)
    WT_CHin_div_Tblock       = Ceil(WT_CHin_Padding_with_Tin, T_quant_block)
    Tblock_div_Tin           = (T_quant_block//device.Tin)
    
    CHin_WT_Bytes            = (WT_CHin_Padding_with_Tin*WT_DW//8)
    WT_CHin_div_Tin          = Ceil(CHin, device.Tin)
    WT_SIZE_IN_BYTES         = ((Kx*Ky*WT_CHout_Padding_with_Tout*WT_CHin_Padding_with_Tin*WT_DW)>>3)
    WT_BYTES_PER_CHOUT       = (WT_SIZE_IN_BYTES//WT_CHout_Padding_with_Tout)
    WT_NUM_DIV_TIN           = (WT_CHout_Padding_with_Tout*WT_CHin_div_Tin)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_surface_stride = device.HBM_1Row_Bytes * Win * Hin
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_surface_stride = device.HBM_1Row_Bytes * Wout * Hout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_surface_stride = data.strides[-2]
        feature_in_head_stride = data.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_surface_stride = outputs[0].strides[-2]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =Ky*dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_BYTES_PER_CHOUT*device.Tout*8
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)

    """
    TODO: min_dat_depth > device.ID0_BRAM_DEPTH: return error
    """

    # ir: create local variable
    mininum_bw=0
    overlap=Ky-Sy
    CHout_in_each_split=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout)*device.Tout
    
    tp_CHout_in_each_split=(1<<int(math.log2(CHout_in_each_split)))
    CHout_in_each_split = ne.If(tp_CHout_in_each_split>CHout_in_each_split, tp_CHout_in_each_split//2, tp_CHout_in_each_split)
    CHout_in_each_split = ne.If(CHout_in_each_split>device.MAX_BN_CH, device.MAX_BN_CH, CHout_in_each_split)
    CHout_Split_Times = ne.If(CHout_in_each_split < CHout, (CHout+CHout_in_each_split-1)//CHout_in_each_split, 1)
    last_CHout_in_each_split = ne.If(CHout%CHout_in_each_split, CHout%CHout_in_each_split, CHout_in_each_split)

    Hout_first  = func.assign("Hout_first", Hout, "int")
    Hin_first   = func.assign("Hin_first", Hin, "int")
    Hout_middle = func.assign("Hout_middle", Hout, "int")
    Hin_middle  = func.assign("Hin_middle", Hin, "int")
    t_if = ir.If(Hin>device.TOTAL_DAT_BRAM_BITS//dat_bits_per_row)
    with t_if.then_block as _then:
        Hout_first  = _then.assign_var(Hout_first , ((device.TOTAL_DAT_BRAM_BITS//dat_bits_per_row)+Py-Ky)//Sy+1  )
        Hin_first   = _then.assign_var(Hin_first  , (Hout_first-1)*Sy+Ky-Py                                       )
        Hout_middle = _then.assign_var(Hout_middle, ((device.TOTAL_DAT_BRAM_BITS//dat_bits_per_row)-Ky)//Sy+1     )
        Hin_middle  = _then.assign_var(Hin_middle , (Hout_middle-1)*Sy+Ky                                         )
    func += t_if

    Hout_first = ne.If(Hout_first>=Hout, Hout, Hout_first)
    Hin_first = ne.If(Hout_first>=Hout, Hin, Hin_first)

    Hout_Split_Times = ne.If((Hout-Hout_first)%Hout_middle, (Hout-Hout_first)//Hout_middle+2, (Hout-Hout_first)//Hout_middle+1)
    Hout_last = ne.If((Hout-Hout_first)%Hout_middle, (Hout-Hout_first)%Hout_middle, Hout_middle)

    Hin_last=Hin-Hin_first+overlap-(Hout_Split_Times-2)*(Hin_middle-overlap)

    total_clks_if_reuse_wt=Tb*(dat_bits_per_row*Hin+dat_bits_per_row*overlap*(Hout_Split_Times-1))*(CHout_Split_Times)*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(dat_bits_per_row*Hin+dat_bits_per_row*overlap*(Hout_Split_Times-1))*device.MAX_DAT_DW//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_SIZE_IN_BYTES*(Hout_Split_Times)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")
    Hout_Split_Times = func.assign("Hout_Split_Times", Hout_Split_Times, "int")
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")

    task = Tasks.Get("atom.ohbm.nn.conv2d", device)

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("ch", 0, CHout_Split_Times, 1) as ch_for:
            ch = ch_for.var
            with ir.For("h", 0, Hout_Split_Times, 1) as h_for:
                h = h_for.var
                CH_in_now = CHin
                dma_dat_reuse_now = 0
                CH_out_offset = ch*CHout_in_each_split
                CH_out_now = ne.If(ch < CHout_Split_Times-1, CHout_in_each_split, last_CHout_in_each_split)
                dma_wt_reuse_now = ne.If(h, 1, 0)
                H_in_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hin_last, Hin_middle), Hin_first)
                H_out_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hout_last, Hout_middle), Hout_first)
                H_in_offset = ne.If(h, (Hin_first-overlap)+(h-1)*(Hin_middle-overlap), 0)
                H_out_offset = ne.If(h, (Hout_first)+(h-1)*(Hout_middle), 0)
                Py_now = ne.If(h, 0, Py)
                task(h_for, CH_in_now, H_in_now, Win, CH_out_offset, CH_out_now, H_out_now, Wout,
                     relu_en, dma_wt_reuse_now, dma_dat_reuse_now, Py_now, Px, Ky, Kx, Sy, Sx,
                     feature_in_addr+feature_in_line_stride*H_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_PER_CHOUT//device.HBM_Port*CHout_in_each_split*ch, WT_BYTES_PER_CHOUT*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*CHout_in_each_split//(device.L_Tout//2)),
                     feature_out_addr+feature_out_line_stride*H_out_offset+feature_out_surface_stride*(ch*CHout_in_each_split//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            ch_for += h_for
        _then += ch_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Hout_Split_Times, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times, 1) as ch_for:
                ch = ch_for.var
                CH_in_now = CHin
                dma_wt_reuse_now = 0
                CH_out_offset = ch*CHout_in_each_split
                CH_out_now = ne.If(ch < CHout_Split_Times-1, CHout_in_each_split, last_CHout_in_each_split)
                dma_dat_reuse_now = ne.If(ch, 1, 0)
                H_in_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hin_last, Hin_middle), Hin_first)
                H_out_now = ne.If(h, ne.If(h.eq(Hout_Split_Times-1), Hout_last, Hout_middle), Hout_first)
                H_in_offset = ne.If(h, (Hin_first-overlap)+(h-1)*(Hin_middle-overlap), 0)
                H_out_offset = ne.If(h, (Hout_first)+(h-1)*(Hout_middle), 0)
                Py_now = ne.If(h, 0, Py)
                task(ch_for, CH_in_now, H_in_now, Win, CH_out_offset, CH_out_now, H_out_now, Wout,
                     relu_en, dma_wt_reuse_now, dma_dat_reuse_now, Py_now, Px, Ky, Kx, Sy, Sx,
                     feature_in_addr+feature_in_line_stride*H_in_offset, feature_in_surface_stride, feature_in_line_stride,
                     wt_base_addr+WT_BYTES_PER_CHOUT//device.HBM_Port*CHout_in_each_split*ch, WT_BYTES_PER_CHOUT*8,
                     BN_base_addr + device.HBM_1Row_Bytes*(ch*CHout_in_each_split//(device.L_Tout//2)),
                     feature_out_addr+feature_out_line_stride*H_out_offset+feature_out_surface_stride*(ch*CHout_in_each_split//device.L_Tout),
                     feature_out_surface_stride, feature_out_line_stride, mode, device)
            h_for += ch_for
        _else += h_for
    func += t_if

@Tasks.Register("ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM0323)
def MVMF16xF16_v0323(func, args, outputs, attrs):
    device = args[0].device

    mode = MVMMode.norm
    data, weight = args
    
    w_trp = attrs.get("w_trp")
    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Tin = device.s_Tin
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Weight_Head = weight.shape[0]
    Padding_Feature_Head = None
    if hasattr(data, "heads"):
        Feature_Head = data.heads[0]
        Padding_Feature_Head = data.heads[2]
    if w_trp:
        Width_out = weight.shape[-2]
        MAX_CH_per_HEAD = Width_in
    else:
        Width_out = weight.shape[-1]
        MAX_CH_per_HEAD = Width_out
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_addr = outputs[0].get_address()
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

    Head_x_CHin           = Feature_Head//Weight_Head*CHin
    Head_x_CHin_div_LTout = (Head_x_CHin+device.L_Tout-1)//device.L_Tout
    LTout_div_CHin        = device.L_Tout//MAX_CH_per_HEAD # MAX_CH_per_HEAD
    Head_x_CH_div_LTout   = (Feature_Head//Weight_Head+LTout_div_CHin-1)//LTout_div_CHin
    if Padding_Feature_Head is None:
        Feature_Head_in_Padding = (Head_x_CHin_div_LTout*device.L_Tout//CHin)
        Padding_Feature_Head    = (Feature_Head_in_Padding*Weight_Head)

    WT_CHin                 = device.MAX_TOKEN
    WT_CHout                = MAX_CH_per_HEAD
    WT_CHin_div_Tin = Ceil(CHin, Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
    WT_CHout_Padding_with_Tout = Ceil(WT_CHout, device.Tout)*device.Tout

    WT_BYTES_PER_HEAD       = (WT_CHout_Padding_with_Tout * WT_CHin_Padding_with_Tin * device.MAX_DAT_DW // 8)
    WT_BYTES_PER_CHOUT      = (WT_BYTES_PER_HEAD//WT_CHout_Padding_with_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    WT_HEAD_STRIDE          = ((device.MAX_DAT_DW*WT_CHout//8)*device.MAX_TOKEN//device.HBM_Port)
    WT_LINE_STRIDE          = ((device.MAX_DAT_DW*device.Tout//8)*device.MAX_TOKEN//device.HBM_Port)
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(weight, "strides"):
        WT_LINE_STRIDE = weight.strides[-1]
        WT_HEAD_STRIDE = weight.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if w_trp:
        dat_bits_per_row_all_Head=Win*(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW)
    else:
        dat_bits_per_row_all_Head=Win*(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head)
    min_dat_depth            =dat_bits_per_row_all_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout_per_Head=device.Tout*WT_CHin_Padding_with_Tin*device.MAX_DAT_DW
    min_wt_depth             =wt_bits_per_Tout_per_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    '''
    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm_f16xf16 driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)
    '''

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        if w_trp:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW))
        else:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout_per_Head)*device.Tout

    if isinstance(out_ch_slice, ne.Expr):
        tp_out_ch_slice=ne.Numb(1) << (out_ch_slice.log2().cast_int())
        tp_out_ch_slice = func.assign("tp_log_out_ch_slice", tp_out_ch_slice, "int")
        # tp_out_ch_slice=1
        out_ch_slice = ne.If(tp_out_ch_slice>out_ch_slice, tp_out_ch_slice//2, tp_out_ch_slice)
        out_ch_slice = func.assign("tp_out_ch_slice", out_ch_slice, "int")
    else:
        tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
    
    out_ch_slice = ne.If(out_ch_slice>device.MAX_BN_CH, device.MAX_BN_CH, out_ch_slice)
    out_ch_slice = ne.If(out_ch_slice<CHout, out_ch_slice, CHout)
    out_ch_slice = func.assign("out_ch_slice", out_ch_slice, "int")
    CHout_Split_Times = ne.If(out_ch_slice<CHout, (CHout+out_ch_slice-1)//out_ch_slice, 1)
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")
    out_ch_slice_last = ne.If(CHout%out_ch_slice, CHout%out_ch_slice, out_ch_slice)
    out_ch_slice_last = func.assign("out_ch_slice_last", out_ch_slice_last, "int")

    '''
    if out_ch_slice>device.MAX_BN_CH:
        out_ch_slice=device.MAX_BN_CH
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice
    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
    '''
        
    L_Tout_DAT_DW = device.L_Tout*device.MAX_DAT_DW
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win*(CHout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xf16", device)

    reg_17 = 4
    reg_18 = FP32_to_FP20(1.0)
    reg_26 = WT_LINE_STRIDE
    reg_27 = (Head_x_CH_div_LTout << 8) + LTout_div_CHin
    reg_28 = 2
    H_in_now = Feature_Head // Weight_Head
    H_out_now = H_in_now
    if attrs.get("w_trp"):
        reg_17 = 3
        reg_18 = FP32_to_FP20(1/math.sqrt(Width_in))
        reg_26 = 0
        reg_28 = 1
        H_in_now = Padding_Feature_Head // Weight_Head
        H_out_now = Feature_Head // Weight_Head

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                    w = w_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_dat_reuse_now = 0
                    dma_wt_reuse_now = ne.If(w, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(w_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                ch_for += w_for
            h_for += ch_for
        _then += h_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                    ch = ch_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_wt_reuse_now = 0
                    dma_dat_reuse_now = ne.If(ch, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(ch_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                w_for += ch_for
            h_for += w_for
        _else += h_for
    func += t_if

# =============================================================================
# 2025-03-26 交付版（version 20250326，原 tasks_0326）
# =============================================================================

@Tasks.Register("ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM0326)
def MVMF16xF16_v0326(func, args, outputs, attrs):
    device = args[0].device

    mode = MVMMode.norm
    data, weight = args
    
    w_trp = attrs.get("w_trp")
    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Tin = device.s_Tin
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Weight_Head = weight.shape[0]
    Padding_Feature_Head = None
    if hasattr(data, "heads"):
        Feature_Head = data.heads[0]
        Padding_Feature_Head = data.heads[2]
    if w_trp:
        Width_out = weight.shape[-2]
        MAX_CH_per_HEAD = Width_in
    else:
        Width_out = weight.shape[-1]
        MAX_CH_per_HEAD = Width_out
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_addr = outputs[0].get_address()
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

    Head_x_CHin           = Feature_Head//Weight_Head*CHin
    Head_x_CHin_div_LTout = (Head_x_CHin+device.L_Tout-1)//device.L_Tout
    LTout_div_CHin        = device.L_Tout//MAX_CH_per_HEAD # MAX_CH_per_HEAD
    Head_x_CH_div_LTout   = (Feature_Head//Weight_Head*MAX_CH_per_HEAD+device.L_Tout-1)//device.L_Tout
    if Padding_Feature_Head is None:
        Feature_Head_in_Padding = (Head_x_CHin_div_LTout*device.L_Tout//CHin)
        Padding_Feature_Head    = (Feature_Head_in_Padding*Weight_Head)

    WT_CHin                 = device.MAX_TOKEN
    WT_CHout                = MAX_CH_per_HEAD
    WT_CHin_div_Tin = Ceil(CHin, Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
    WT_CHout_Padding_with_Tout = Ceil(WT_CHout, device.Tout)*device.Tout

    WT_BYTES_PER_HEAD       = (WT_CHout_Padding_with_Tout * WT_CHin_Padding_with_Tin * device.MAX_DAT_DW // 8)
    WT_BYTES_PER_CHOUT      = (WT_BYTES_PER_HEAD//WT_CHout_Padding_with_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    WT_HEAD_STRIDE          = ((device.MAX_DAT_DW*WT_CHout//8)*device.MAX_TOKEN//device.HBM_Port)
    WT_LINE_STRIDE          = ((device.MAX_DAT_DW*device.Tout//8)*device.MAX_TOKEN//device.HBM_Port)
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(weight, "strides"):
        WT_LINE_STRIDE = weight.strides[-1]
        WT_HEAD_STRIDE = weight.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if w_trp:
        dat_bits_per_row_all_Head=Win*(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW)
    else:
        dat_bits_per_row_all_Head=Win*(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head)
    min_dat_depth            =dat_bits_per_row_all_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout_per_Head=device.Tout*WT_CHin_Padding_with_Tin*device.MAX_DAT_DW
    min_wt_depth             =wt_bits_per_Tout_per_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    '''
    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm_f16xf16 driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)
    '''

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        if w_trp:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW))
        else:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout_per_Head)*device.Tout

    if isinstance(out_ch_slice, ne.Expr):
        tp_out_ch_slice=ne.Numb(1) << (out_ch_slice.log2().cast_int())
        tp_out_ch_slice = func.assign("tp_log_out_ch_slice", tp_out_ch_slice, "int")
        # tp_out_ch_slice=1
        out_ch_slice = ne.If(tp_out_ch_slice>out_ch_slice, tp_out_ch_slice//2, tp_out_ch_slice)
        out_ch_slice = func.assign("tp_out_ch_slice", out_ch_slice, "int")
    else:
        tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
    
    out_ch_slice = ne.If(out_ch_slice>device.MAX_BN_CH, device.MAX_BN_CH, out_ch_slice)
    out_ch_slice = ne.If(out_ch_slice<CHout, out_ch_slice, CHout)
    out_ch_slice = func.assign("out_ch_slice", out_ch_slice, "int")
    CHout_Split_Times = ne.If(out_ch_slice<CHout, (CHout+out_ch_slice-1)//out_ch_slice, 1)
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")
    out_ch_slice_last = ne.If(CHout%out_ch_slice, CHout%out_ch_slice, out_ch_slice)
    out_ch_slice_last = func.assign("out_ch_slice_last", out_ch_slice_last, "int")

    '''
    if out_ch_slice>device.MAX_BN_CH:
        out_ch_slice=device.MAX_BN_CH
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice
    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
    '''
        
    L_Tout_DAT_DW = device.L_Tout*device.MAX_DAT_DW
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win*(CHout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xf16", device)

    reg_17 = 4
    reg_18 = FP32_to_FP20(1.0)
    reg_26 = WT_LINE_STRIDE
    reg_27 = (Head_x_CH_div_LTout << 8) + LTout_div_CHin
    reg_28 = ne.If(LTout_div_CHin > 1, 2, 0)
    H_in_now = Feature_Head // Weight_Head
    H_out_now = H_in_now
    if attrs.get("w_trp"):
        reg_17 = 3
        reg_18 = FP32_to_FP20(1/math.sqrt(Width_in))
        reg_26 = 0
        reg_28 = ne.If(LTout_div_CHin >= 1, 1, 0)
        H_in_now = Padding_Feature_Head // Weight_Head
        H_out_now = Feature_Head // Weight_Head

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                    w = w_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_dat_reuse_now = 0
                    dma_wt_reuse_now = ne.If(w, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(w_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                ch_for += w_for
            h_for += ch_for
        _then += h_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                    ch = ch_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_wt_reuse_now = 0
                    dma_dat_reuse_now = ne.If(ch, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(ch_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                w_for += ch_for
            h_for += w_for
        _else += h_for
    func += t_if

# =============================================================================
# 2025-04-07 交付版（version 20250407，原 tasks_0407）
# =============================================================================

@Tasks.Register("ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM0407)
def MVMF16xF16_v0407(func, args, outputs, attrs):
    device = args[0].device

    mode = MVMMode.norm
    data, weight = args
    
    w_trp = attrs.get("w_trp")
    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Tin = device.s_Tin
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Weight_Head = weight.shape[0]
    Padding_Feature_Head = None
    if hasattr(data, "heads"):
        Feature_Head = data.heads[0]
        Weight_Head = data.heads[1]
        Padding_Feature_Head = data.heads[2]
    if w_trp:
        Width_out = weight.shape[-2]
        MAX_CH_per_HEAD = Width_in
    else:
        Width_out = weight.shape[-1]
        MAX_CH_per_HEAD = Width_out
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_addr = outputs[0].get_address()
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

    Head_x_CHin           = Feature_Head//Weight_Head*CHin
    Head_x_CHin_div_LTout = (Head_x_CHin+device.L_Tout-1)//device.L_Tout
    LTout_div_CHin        = device.L_Tout//MAX_CH_per_HEAD # MAX_CH_per_HEAD
    Head_x_CH_div_LTout   = (Feature_Head//Weight_Head*MAX_CH_per_HEAD+device.L_Tout-1)//device.L_Tout
    if Padding_Feature_Head is None:
        Feature_Head_in_Padding = (Head_x_CHin_div_LTout*device.L_Tout//CHin)
        Padding_Feature_Head    = (Feature_Head_in_Padding*Weight_Head)

    WT_CHin                 = device.MAX_TOKEN
    WT_CHout                = MAX_CH_per_HEAD
    WT_CHin_div_Tin = Ceil(CHin, Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
    WT_CHout_Padding_with_Tout = Ceil(WT_CHout, device.Tout)*device.Tout

    WT_BYTES_PER_HEAD       = (WT_CHout_Padding_with_Tout * WT_CHin_Padding_with_Tin * device.MAX_DAT_DW // 8)
    WT_BYTES_PER_CHOUT      = (WT_BYTES_PER_HEAD//WT_CHout_Padding_with_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    WT_HEAD_STRIDE          = ((device.MAX_DAT_DW*WT_CHout//8)*device.MAX_TOKEN//device.HBM_Port)
    WT_LINE_STRIDE          = ((device.MAX_DAT_DW*device.Tout//8)*device.MAX_TOKEN//device.HBM_Port)
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(weight, "strides"):
        WT_LINE_STRIDE = weight.strides[-1]
        WT_HEAD_STRIDE = weight.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if w_trp:
        dat_bits_per_row_all_Head=Win*(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW)
    else:
        dat_bits_per_row_all_Head=Win*(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head)
    min_dat_depth            =dat_bits_per_row_all_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout_per_Head=device.Tout*WT_CHin_Padding_with_Tin*device.MAX_DAT_DW
    min_wt_depth             =wt_bits_per_Tout_per_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    '''
    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm_f16xf16 driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)
    '''

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        if w_trp:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW))
        else:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout_per_Head)*device.Tout

    if isinstance(out_ch_slice, ne.Expr):
        tp_out_ch_slice=ne.Numb(1) << (out_ch_slice.log2().cast_int())
        tp_out_ch_slice = func.assign("tp_log_out_ch_slice", tp_out_ch_slice, "int")
        # tp_out_ch_slice=1
        out_ch_slice = ne.If(tp_out_ch_slice>out_ch_slice, tp_out_ch_slice//2, tp_out_ch_slice)
        out_ch_slice = func.assign("tp_out_ch_slice", out_ch_slice, "int")
    else:
        tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
    
    out_ch_slice = ne.If(out_ch_slice>device.MAX_BN_CH, device.MAX_BN_CH, out_ch_slice)
    out_ch_slice = ne.If(out_ch_slice<CHout, out_ch_slice, CHout)
    out_ch_slice = func.assign("out_ch_slice", out_ch_slice, "int")
    CHout_Split_Times = ne.If(out_ch_slice<CHout, (CHout+out_ch_slice-1)//out_ch_slice, 1)
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")
    out_ch_slice_last = ne.If(CHout%out_ch_slice, CHout%out_ch_slice, out_ch_slice)
    out_ch_slice_last = func.assign("out_ch_slice_last", out_ch_slice_last, "int")

    '''
    if out_ch_slice>device.MAX_BN_CH:
        out_ch_slice=device.MAX_BN_CH
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice
    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
    '''
        
    L_Tout_DAT_DW = device.L_Tout*device.MAX_DAT_DW
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win*(CHout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xf16", device)

    reg_9 = Width_out
    reg_17 = 4
    reg_18 = FP32_to_FP20(1.0)
    reg_26 = WT_LINE_STRIDE
    reg_27 = (Head_x_CH_div_LTout << 8) + LTout_div_CHin
    reg_28 = ne.If(LTout_div_CHin > 1, 2, 0)
    H_in_now = Feature_Head // Weight_Head
    H_out_now = H_in_now
    if attrs.get("w_trp"):
        reg_9 = 0
        reg_17 = 3
        reg_18 = FP32_to_FP20(1/math.sqrt(Width_in))
        reg_26 = 0
        reg_28 = ne.If(LTout_div_CHin >= 1, 1, 0)
        H_in_now = Padding_Feature_Head // Weight_Head
        H_out_now = Feature_Head // Weight_Head
    if attrs.get("rsqrt_data") is not None:
        rsqrt_data = attrs.get("rsqrt_data")
        reg_18 = FP32_to_FP20(1/math.sqrt(rsqrt_data))

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                    w = w_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_dat_reuse_now = 0
                    dma_wt_reuse_now = ne.If(w, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride//CHout_div_LTout*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(w_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now, reg_9,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                ch_for += w_for
            h_for += ch_for
        _then += h_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                    ch = ch_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_wt_reuse_now = 0
                    dma_dat_reuse_now = ne.If(ch, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride//CHout_div_LTout*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*out_w_slice)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                    task(ch_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now, reg_9,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                w_for += ch_for
            h_for += w_for
        _else += h_for
    func += t_if

@Tasks.Register("atom.ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM0407)
def AtomMVMSingleTime_v0407(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout, CHout_Split_Times_minus1,
                      wt_reuse, dat_reuse, reg_17, reg_18, reg_26, reg_27, reg_28,
                      feature_in_addr, feature_in_head_stride, feature_in_line_stride,
                      wt_base_addr, wt_bits_in_one_CHout,
                      feature_out_addr, feature_out_head_stride, feature_out_line_stride, 
                      mode, device):
    task = Tasks.Get("atom.ohbm.nn.mvm", device)
    BN_base_addr = 0
    wt_ch_group_reg = 0
    t_quant_block_reg = 0
    Last_Group_CHin = 0
    relu_en = 0
    reg_16 = dat_reuse*2 + wt_reuse
    task(block, CHin, Hin, Win, CHout_offset, CHout, Hout, Wout,
         CHout_Split_Times_minus1, relu_en, reg_16,
         wt_ch_group_reg, t_quant_block_reg, Last_Group_CHin,
         feature_in_addr, feature_in_head_stride, feature_in_line_stride,
         wt_base_addr, wt_bits_in_one_CHout, BN_base_addr,
         feature_out_addr, feature_out_head_stride, feature_out_line_stride, 
         reg_17, reg_18, MVMMode.reg_19_y, MVMMode.reg_20_x, reg_26, reg_27, reg_28, mode)

# =============================================================================
# 2025-08-07 交付版 = vhk158 芯片档（version 20250807，原 tasks_0807）
# =============================================================================

@Tasks.Register("ohbm.nn.mvm_f16xf16", ohbm_accel.OHBM0807)
def MVMF16xF16_v0807(func, args, outputs, attrs):
    global _Q36_MVM_CSB_BURST
    _Q36_MVM_CSB_BURST = bool(attrs.get("csb_burst"))
    device = args[0].device

    mode = MVMMode.norm
    data, weight = args
    
    w_trp = attrs.get("w_trp")
    # macro define testbench
    WT_DW = device.MAX_WT_DW
    Tin = device.s_Tin
    Sparsity_Factor = 1
    Feature_Head, Height, Width_in = data.shape[-3:]
    Weight_Head = weight.shape[0]
    Padding_Feature_Head = None
    if hasattr(data, "heads"):
        Feature_Head = data.heads[0]
        Weight_Head = data.heads[1]
        Padding_Feature_Head = data.heads[2]
    if w_trp:
        Width_out = weight.shape[-2]
        MAX_CH_per_HEAD = Width_in
    else:
        Width_out = weight.shape[-1]
        MAX_CH_per_HEAD = Width_out
    feature_in_addr = data.get_address()
    wt_base_addr = weight.get_address()
    feature_out_addr = outputs[0].get_address()
    # pre process
    Tb = 1
    Hin, Win = 1, Height
    CHin = Ceil_Padding(Width_in, device.Tout)
    Hout, Wout = 1, Height
    CHout = Ceil_Padding(Width_out, device.Tout)
    CHin_div_LTout = Ceil(CHin, device.L_Tout)
    CHin_div_Tout = Ceil(CHin, device.Tout)
    CHin_Padding = CHin_div_LTout * device.L_Tout
    CHout_div_Tout = Ceil(CHout, device.Tout)
    CHout_div_LTout = Ceil(CHout, device.L_Tout)
    CHin_Padding_with_LTout = CHin_Padding

    Head_x_CHin           = Feature_Head//Weight_Head*CHin
    Head_x_CHin_div_LTout = (Head_x_CHin+device.L_Tout-1)//device.L_Tout
    LTout_div_CHin        = device.L_Tout//MAX_CH_per_HEAD # MAX_CH_per_HEAD
    Head_x_CH_div_LTout   = (Feature_Head//Weight_Head*MAX_CH_per_HEAD+device.L_Tout-1)//device.L_Tout
    if Padding_Feature_Head is None:
        Feature_Head_in_Padding = (Head_x_CHin_div_LTout*device.L_Tout//CHin)
        Padding_Feature_Head    = (Feature_Head_in_Padding*Weight_Head)

    WT_CHin                 = device.MAX_TOKEN
    WT_CHout                = MAX_CH_per_HEAD
    WT_CHin_div_Tin = Ceil(CHin, Tin)
    WT_CHin_Padding_with_Tin = WT_CHin_div_Tin*Tin
    WT_CHout_Padding_with_Tout = Ceil(WT_CHout, device.Tout)*device.Tout

    WT_BYTES_PER_HEAD       = (WT_CHout_Padding_with_Tout * WT_CHin_Padding_with_Tin * device.MAX_DAT_DW // 8)
    WT_BYTES_PER_CHOUT      = (WT_BYTES_PER_HEAD//WT_CHout_Padding_with_Tout)

    # stride load or compute
    feature_in_line_stride = device.HBM_1Row_Bytes * Win
    feature_in_head_stride = device.HBM_1Row_Bytes * Win * Hin * CHin_div_LTout
    WT_HEAD_STRIDE          = ((device.MAX_DAT_DW*WT_CHout//8)*device.MAX_TOKEN//device.HBM_Port)
    WT_LINE_STRIDE          = ((device.MAX_DAT_DW*device.Tout//8)*device.MAX_TOKEN//device.HBM_Port)
    feature_out_line_stride = device.HBM_1Row_Bytes * Wout
    feature_out_head_stride = device.HBM_1Row_Bytes * Wout * Hout * CHout_div_LTout
    if hasattr(data, "strides"):
        feature_in_line_stride = data.strides[-1]
        feature_in_head_stride = data.strides[-3]
    if hasattr(weight, "strides"):
        WT_LINE_STRIDE = weight.strides[-1]
        WT_HEAD_STRIDE = weight.strides[-3]
    if hasattr(outputs[0], "strides"):
        feature_out_line_stride = outputs[0].strides[-1]
        feature_out_head_stride = outputs[0].strides[-3]

    # loop define
    dat_bits_per_row=Win*CHin_Padding*device.MAX_DAT_DW
    min_dat_depth   =dat_bits_per_row//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout=WT_CHin_Padding_with_Tin*device.Tout*device.MAX_WT_DW
    min_wt_depth    =wt_bits_per_Tout//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    if w_trp:
        dat_bits_per_row_all_Head=Win*(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW)
    else:
        dat_bits_per_row_all_Head=Win*(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head)
    min_dat_depth            =dat_bits_per_row_all_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)
    wt_bits_per_Tout_per_Head=device.Tout*WT_CHin_Padding_with_Tin*device.MAX_DAT_DW
    min_wt_depth             =wt_bits_per_Tout_per_Head//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port*device.ASYN_FACTOR)

    '''
    if min_wt_depth>device.ID1_BRAM_DEPTH:
        print("ohbm.nn.mvm_f16xf16 driver task error:")
        print("=======================================================================")
        print("================ FPGA WT BRAM DEPTH not enough!    ====================")
        print("=======================================================================")
        exit(-1)
    '''

    # ir: create local variable
    min_dat_depth = func.assign("min_dat_depth", min_dat_depth, "int")

    Wout_Split_Times_minus1 = func.assign("Wout_Split_Times_minus1", 0, "int")
    out_w_slice             = func.assign("out_w_slice", Wout, "int")
    out_w_slice_last        = func.assign("out_w_slice_last", Wout, "int")
    t_if = ir.If(min_dat_depth>device.ID0_BRAM_DEPTH)
    with t_if.then_block as _then:
        if w_trp:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(Head_x_CHin_div_LTout*device.L_Tout*device.MAX_DAT_DW))
        else:
            out_w_slice            =_then.assign_var(out_w_slice, device.TOTAL_DAT_BRAM_BITS//(CHin_Padding_with_LTout*device.MAX_DAT_DW*Feature_Head))
        out_w_slice_last       =_then.assign_var(out_w_slice_last, ne.If(Wout%out_w_slice, Wout%out_w_slice, out_w_slice))
        Wout_Split_Times_minus1=_then.assign_var(Wout_Split_Times_minus1, (Wout+out_w_slice-1)//out_w_slice-1)
    func += t_if

    out_ch_slice=(device.TOTAL_WT_BRAM_BITS//wt_bits_per_Tout_per_Head)*device.Tout

    if isinstance(out_ch_slice, ne.Expr):
        tp_out_ch_slice=ne.Numb(1) << (out_ch_slice.log2().cast_int())
        tp_out_ch_slice = func.assign("tp_log_out_ch_slice", tp_out_ch_slice, "int")
        # tp_out_ch_slice=1
        out_ch_slice = ne.If(tp_out_ch_slice>out_ch_slice, tp_out_ch_slice//2, tp_out_ch_slice)
        out_ch_slice = func.assign("tp_out_ch_slice", out_ch_slice, "int")
    else:
        tp_out_ch_slice=1<<(int(math.log2(out_ch_slice)))
        if tp_out_ch_slice>out_ch_slice:
            out_ch_slice=tp_out_ch_slice//2
        else:
            out_ch_slice=tp_out_ch_slice
    
    out_ch_slice = ne.If(out_ch_slice>device.MAX_BN_CH, device.MAX_BN_CH, out_ch_slice)
    out_ch_slice = ne.If(out_ch_slice<CHout, out_ch_slice, CHout)
    out_ch_slice = func.assign("out_ch_slice", out_ch_slice, "int")
    CHout_Split_Times = ne.If(out_ch_slice<CHout, (CHout+out_ch_slice-1)//out_ch_slice, 1)
    CHout_Split_Times = func.assign("CHout_Split_Times", CHout_Split_Times, "int")
    out_ch_slice_last = ne.If(CHout%out_ch_slice, CHout%out_ch_slice, out_ch_slice)
    out_ch_slice_last = func.assign("out_ch_slice_last", out_ch_slice_last, "int")

    '''
    if out_ch_slice>device.MAX_BN_CH:
        out_ch_slice=device.MAX_BN_CH
    if out_ch_slice>=CHout:
        out_ch_slice=CHout
        CHout_Split_Times=1
    else:
        CHout_Split_Times=(CHout+out_ch_slice-1)//out_ch_slice
    if CHout%out_ch_slice:
        out_ch_slice_last=CHout%out_ch_slice
    else:
        out_ch_slice_last=out_ch_slice
    '''
        
    L_Tout_DAT_DW = device.L_Tout*device.MAX_DAT_DW
    CHout_Split_Times_minus1=CHout_Split_Times-1
    total_clks_if_reuse_wt=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win*(CHout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_dat=Tb*(Head_x_CHin_div_LTout*L_Tout_DAT_DW)*Win//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port) \
                          +WT_BYTES_PER_HEAD*(Wout_Split_Times_minus1+1)//(device.HBM_AXI_DATA_WIDTH*device.HBM_Port)+20
    total_clks_if_reuse_wt =func.assign("total_clks_if_reuse_wt", total_clks_if_reuse_wt, "int")
    total_clks_if_reuse_dat=func.assign("total_clks_if_reuse_dat", total_clks_if_reuse_dat, "int")

    task = Tasks.Get("atom.ohbm.nn.mvm_f16xf16", device)

    reg_9 = Width_out
    reg_17 = 4
    reg_18 = FP32_to_FP20(1.0)
    reg_26 = WT_LINE_STRIDE
    reg_27 = (Head_x_CH_div_LTout << 8) + LTout_div_CHin
    reg_28 = ne.If(LTout_div_CHin > 1, 2, 0)
    H_in_now = Feature_Head // Weight_Head
    H_out_now = H_in_now
    if attrs.get("w_trp"):
        reg_9 = 0
        reg_17 = 3
        reg_18 = FP32_to_FP20(1/math.sqrt(Width_in))
        reg_26 = 0
        reg_28 = ne.If(LTout_div_CHin >= 1, 1, 0)
        H_in_now = Padding_Feature_Head // Weight_Head
        H_out_now = Feature_Head // Weight_Head
    if attrs.get("rsqrt_data") is not None:
        rsqrt_data = attrs.get("rsqrt_data")
        reg_18 = FP32_to_FP20(1/math.sqrt(rsqrt_data))
    if attrs.get("w_trp") and attrs.get("real_CHin_pre_Head") is not None:
        reg_18 = FP32_to_FP20(1/math.sqrt(attrs.get("real_CHin_pre_Head")))

    t_if = ir.If(total_clks_if_reuse_wt < total_clks_if_reuse_dat)
    with t_if.then_block as _then:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                ch = ch_for.var
                with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                    w = w_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_dat_reuse_now = 0
                    dma_wt_reuse_now = ne.If(w, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride//CHout_div_LTout*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        # penghaoxiang edit at 2025.11.4
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*Wout)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                        ################################
                    task(w_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now, reg_9,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                ch_for += w_for
            h_for += ch_for
        _then += h_for
    with t_if.else_block as _else:
        with ir.For("h", 0, Weight_Head, 1) as h_for:
            h = h_for.var
            with ir.For("w", 0, Wout_Split_Times_minus1+1, 1) as w_for:
                w = w_for.var
                with ir.For("ch", 0, CHout_Split_Times_minus1+1, 1) as ch_for:
                    ch = ch_for.var
                    CH_in_now = CHin
                    CH_out_offset = ch*out_ch_slice
                    W_in_offset = w*out_w_slice
                    W_out_offset = w*out_w_slice
                    CH_out_now = ne.If(ch < CHout_Split_Times_minus1, out_ch_slice, out_ch_slice_last)
                    dma_wt_reuse_now = 0
                    dma_dat_reuse_now = ne.If(ch, 1, 0)
                    W_in_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    W_out_now = ne.If(w < Wout_Split_Times_minus1, out_w_slice, out_w_slice_last)
                    tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*(Feature_Head//Weight_Head)
                    tp_wt_addr =wt_base_addr+WT_LINE_STRIDE*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                    tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+h*feature_out_head_stride//CHout_div_LTout*Head_x_CH_div_LTout
                    if w_trp:
                        tp_in_addr =feature_in_addr+device.HBM_1Row_Bytes*W_in_offset+h*feature_in_head_stride*Head_x_CH_div_LTout
                        # penghaoxiang edit at 2025.11.4
                        tp_wt_addr =wt_base_addr+WT_BYTES_PER_CHOUT*ch*out_ch_slice//device.Tout+h*WT_HEAD_STRIDE
                        tp_out_addr=feature_out_addr+device.HBM_1Row_Bytes*W_out_offset+(device.HBM_1Row_Bytes*Wout)*(ch*out_ch_slice//device.L_Tout) \
                                    +h*feature_out_head_stride*(Feature_Head//Weight_Head)
                        ################################
                    task(ch_for, CH_in_now, H_in_now, W_in_now, CH_out_offset, CH_out_now, H_out_now, W_out_now, reg_9,
                         dma_wt_reuse_now, dma_dat_reuse_now, reg_17, reg_18, reg_26, reg_27, reg_28,
                         tp_in_addr, feature_in_head_stride, feature_in_line_stride,
                         tp_wt_addr, WT_BYTES_PER_CHOUT*8,
                         tp_out_addr, feature_out_head_stride, feature_out_line_stride, mode, device)
                w_for += ch_for
            h_for += w_for
        _else += h_for
    func += t_if
