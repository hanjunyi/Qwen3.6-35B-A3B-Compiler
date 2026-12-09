# Created by hanjunyi
# Copied compiler source; original authorship retained.
from ...adr.base import Attrs
from dlavm.device import ohbm_accel


class Conv2dAttrs(Attrs):

    default = {
        "relu": False,
        "padding" : [0, 0],
        "strides" : [1, 1],
        # attention
    }


class MVMF16xI4Attrs(Attrs):

    default = {
        "relu": False,
        "argmax": False,
        # attention
        "out_heads": None, # want list, [Feature_Head, Weight_Head]
        "ch_head": ohbm_accel.OHBM.MAX_CH_per_HEAD,
    }

class MVMF16xI4MOEAttrs(Attrs):

    default = {
        "relu": False,
        "argmax": False,
        # attention
        "out_heads": None, # want list, [Feature_Head, Weight_Head]
        "ch_head": ohbm_accel.OHBM.MAX_CH_per_HEAD,
        "down_mode": 1,  # 0 represent gate or up
        "topk": 8,
    }

class MOEGATEAttrs(Attrs):

    default = {
        "topk": 8,
    }


class MVMF16xF16Attrs(Attrs):

    default = {
        "w_trp": False,
        "rsqrt_data": ohbm_accel.OHBM.MAX_CH_per_HEAD,
        "real_CHin_pre_Head": None,  # 仅 w_trp=True 时生效，优先级高于 rsqrt_data
        "csb_burst": None,  # coalesce the contiguous reg2..34 MVM CSR block
    }


class NormAttrs(Attrs):

    default = {
        "moe_dataformat": False,
        "head_num": 1,
    }


class SoftmaxAttrs(Attrs):

    default = {
        "mask": False,
        "auto_mask": False,
        "moe_datain": 0,
    }


class ElementwiseMode:

    init = -1
    add = 0
    sub = 1
    mul = 2
    sub_mul = 3

class ElementwiseAttrs(Attrs):

    default = {
        "mode": ElementwiseMode.init,
        "atten_mask": False,
    }


class KvcacheAttrs(Attrs):

    default = {
        "k_mode": None,
        "cache_len": 0,
        "cache_size": ohbm_accel.OHBM.MAX_TOKEN,
        "split_heads": None,
        "csb_burst": None,
        "in_head_pack": None,
    }


class RoPEMode:

    init = -1
    qwen = 0
    glm = 1

class RoPEAttrs(Attrs):

    default = {
        "mode": RoPEMode.init,
        "last_token": 0,
    }


class EmptyAttrs(Attrs):

    default = {
        "shape": [],
        "device": ohbm_accel.OHBM,
    }


class ConcatAttrs(Attrs):

    default = {
        "axis": 0,
    }


class ConcatMoeAttrs(Attrs):

    default = {
        "topk": 8,
        "mode": 0,
    }