# Created by hanjunyi
# Copied compiler source; original authorship retained.
from ..base import Op, VM, Call, Var, Constant, DataEnum, DataType
from dlavm.device.ohbm_accel import OHBM

# penghaoxiang edit in 2026/0317 about var_hbm, var_ddr, const_ddr, const_hbm, add device parameter

def var_hbm(name, shape, pad_shape=None, dtype=DataEnum.fp16, device=OHBM):
    dtype = DataType(dtype, DataEnum.hbm)
    expr = Var(name, shape, pad_shape, dtype, device=device)
    expr.prefix = "runtime"
    return expr


def var_ddr(name, shape, dtype=DataEnum.fp16, device=OHBM):
    dtype = DataType(dtype, DataEnum.ddr)
    expr = Var(name, shape, dtype, device=device)
    expr.prefix = "runtime"
    return expr


def const_ddr(name, data, shape=None, dtype=DataEnum.fp16, device=OHBM):
    dtype = DataType(dtype, DataEnum.ddr)
    expr = Constant(name, data, shape, dtype, device=device)
    expr.prefix = "weight"
    return expr


def const_hbm(name, data, shape=None, dtype=DataEnum.int4, ports_occupied=None, device=OHBM):
    dtype = DataType(dtype, DataEnum.hbm)
    expr = Constant(name, data, shape, dtype, ports_occupied=ports_occupied, device=device)
    expr.prefix = "hbm"
    return expr


def split(data, axis, new_chs=[], dynamic=True):
    attrs = {
        "axis": axis,
        "new_chs": new_chs,
        "dynamic": dynamic
    }
    return VM(Op.Get("accel.split"), [data], attrs)


def reshape(data, new_shape, force=0):
    attrs = {
        "new_shape": new_shape,
        "force": force
    }
    return VM(Op.Get("accel.reshape"), [data], attrs)


def realloc(data, new_shape):
    attrs = {
        "new_shape": new_shape
    }
    return VM(Op.Get("accel.realloc"), [data], attrs)


def tuple(exprs):
    attrs = {}
    return VM(Op.Get("accel.tuple"), exprs, attrs)


def concat(exprs, dim=0, **kwattrs):
    attrs = {
        "dim": dim,
        **kwattrs
    }
    return VM(Op.Get("accel.concat"), exprs, attrs)
