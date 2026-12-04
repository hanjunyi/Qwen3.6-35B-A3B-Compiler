# Created by hanjunyi
# Copied compiler source; original authorship retained.
from dlavm import ne
from dlavm.adr import Op, Attrs
from dlavm.device import ohbm_accel
from .... import ir
from ....basic import Tasks, get_vars, ten2list
from . import (
    # 算子分类 task 文件（2026-11-10 由交付版本文件 tasks_<日期>.py 重组：
    # 同算子各交付版本的变体合并进同一文件、按版本分节；注册按
    # (op, device.version) 回退与文件布局无关，谱系见本目录 README.md）
    mvm,         # ohbm.nn.mvm / mvm_f16xf16 / conv2d + atom.ohbm.nn.*
    norm,        # ohbm.nn.norm
    softmax,     # ohbm.nn.softmax
    elementwise, # ohbm.nn.elementwise
    activate,    # ohbm.nn.activate
    rope,        # ohbm.nn.rope
    kvcache,     # ohbm.nn.kvcache2hbm
    atom,        # atom.hbm.pcie2mem（HBM 权重装载）
)


@Op.RegisterAttrs("nn.mvm_f16xi4", "compute", ohbm_accel.OHBM)
def MVM(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.mvm", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.mvm_f16xi4_moe", "compute", ohbm_accel.OHBM260115)
def MVM_moe(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.mvm_moe", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.mvm_f16xf16", "compute", ohbm_accel.OHBM)
def MVMF16xF16(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + ten2list(args[1]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.mvm_f16xf16", device)(func, args, outputs, attrs)
    return func


@Op.RegisterAttrs("nn.conv2d", "compute", ohbm_accel.OHBM)
def Conv2d(args, outputs, attrs):
    if attrs.get("split_num") is not None:
        device = args[0].tensors[0].device
        split_num = attrs.get("split_num")
        tensor = args[0].tensors[split_num]
        vars_args = ten2list(tensor) + [attrs]
        with ir.Function(get_vars(vars_args)) as func:
            Tasks.Get("ohbm.nn.conv2d", device)(func, (tensor, args[1], args[2]), outputs, attrs)
        return func
    else:
        device = args[0].device
        vars_args = ten2list(args[0]) + [attrs]
        with ir.Function(get_vars(vars_args)) as func:
            Tasks.Get("ohbm.nn.conv2d", device)(func, args, outputs, attrs)
        return func


@Op.RegisterAttrs("nn.norm", "compute", ohbm_accel.OHBM)
def Norm(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.norm", device)(func, args, outputs, attrs)
    return func


@Op.RegisterAttrs("nn.softmax", "compute", ohbm_accel.OHBM)
def Softmax(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.softmax", device)(func, args, outputs, attrs)
    return func


@Op.RegisterAttrs("nn.elementwise", "compute", ohbm_accel.OHBM)
def Elementwise(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.elementwise", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.elementwise_moe", "compute", ohbm_accel.OHBM260115)
def Elementwise_moe(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.elementwise_moe", device)(func, args, outputs, attrs)
    return func


@Op.RegisterAttrs("nn.activate", "compute", ohbm_accel.OHBM)
def Activate(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.activate", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.activate_moe", "compute", ohbm_accel.OHBM260115)
def Activate_moe(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.activate_moe", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.moe_gate", "compute", ohbm_accel.OHBM260115)
def Moe_gate(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.moe_gate", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.concat_moe", "compute", ohbm_accel.OHBM260115)
def Concat_moe(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.concat_moe", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.kvcache2hbm", "compute", ohbm_accel.OHBM)
def Kvcache2hbm(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.kvcache2hbm", device)(func, args, outputs, attrs)
    return func

@Op.RegisterAttrs("nn.rope", "compute", ohbm_accel.OHBM)
def PosEmb(args, outputs, attrs):
    device = args[0].device
    vars_args = ten2list(args[0]) + [attrs]
    with ir.Function(get_vars(vars_args)) as func:
        Tasks.Get("ohbm.nn.rope", device)(func, args, outputs, attrs)
    return func


@Op.RegisterAttrs("nn.empty", "compute", ohbm_accel.OHBM)
def Empty(args, outputs, attrs):
    return ir.Empty


@Op.RegisterAttrs("nn.concat", "compute")
def ConcatCompute(args, output, attrs):
    return output[0]