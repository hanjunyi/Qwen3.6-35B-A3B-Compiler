# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom.hbm.{aux,wt2hbm,pcie2mem} 基线 HBM 数据搬运/装载 atom（2026-11-11 由 tasks_hbm_base 重组）。"""

import math
import numpy as np
from dlavm import ne
from ...clib import FP32_to_FP20
from ...device import hbm_accel
from ..basic import Tasks
from .. import ir
from ..ir import CSB_Write, CSB_Read, While


# =============================================================================
# HBM 基线（version 20240101）
# =============================================================================

@Tasks.Register("atom.hbm.aux", hbm_accel.HBM)
def AUX(func, inst_addr, aux_numb, task_numb, upt_calls=[]):
    func += CSB_Write(64+1, inst_addr)
    func += CSB_Write(64+2, aux_numb)
    func += CSB_Write(64+3, task_numb)
    func += CSB_Write(64+9, 1)
    for call in upt_calls:
        func += call
        func.update_args(call.func.args)
    func += While(CSB_Read(64) != 1)

@Tasks.Register("atom.hbm.wt2hbm", hbm_accel.HBM)
def Wt2HBM(rt_addr, hbm_addr, fname, total_bytes, ddr_base, device):
    with ir.Function([ne.Var("prefix", -1, "char*")]) as func:
        path = func.args[0]
        with ir.For("port", 0, device.HBM_Port, 1, "uint64_t") as port:
            total_bits = total_bytes * 8
            split_times=(total_bits+device.AUX_WT_BUF_DEPTH*device.AXI_DAT_WIDTH-1)//(device.AUX_WT_BUF_DEPTH*device.AXI_DAT_WIDTH)
            if split_times == 1:
                last_split_bits = total_bits
            else:
                last_split_bits = total_bits % (device.AUX_WT_BUF_DEPTH*device.AXI_DAT_WIDTH)
            if split_times==1:
                total_bits_in_each_slice=total_bits
            else:
                total_bits_in_each_slice=device.AUX_WT_BUF_DEPTH*device.AXI_DAT_WIDTH
            real_path = port[ir.StrFormat("real_path", "%s/"+fname, path, port.var)]
            rt_addr = ne.Var(rt_addr, -1)
            ddr_addr = ir.Cast(rt_addr + ddr_base, "uint64_t")
            port += ir.MemWriteFile(ddr_addr, real_path.var, total_bytes)
            hbm_out_addr = port.assign("hbm_out_addr", ne.Var(hbm_addr, -1) + (1 << device.log2_Bank_Step) * port.var, "uint64_t")
            if split_times == 1:
                port += CSB_Write(64+4, rt_addr)
                port += CSB_Write(64+5, ir.Cast(hbm_out_addr, "int"))
                port += CSB_Write(64+6, ir.Cast(hbm_out_addr >> 32, "int"))
                port += CSB_Write(64+7, last_split_bits)
                port += CSB_Write(64+8, port.var)
                port += CSB_Write(64+9, 2)
                port += While(CSB_Read(64) != 1)
            else:
                addr_step = device.AUX_WT_BUF_DEPTH * device.AXI_DAT_WIDTH // 8
                with ir.For("i", 0, split_times, 1) as i:
                    i += CSB_Write(64+4, rt_addr + i.var*addr_step)
                    i += CSB_Write(64+5, ir.Cast(hbm_out_addr, "int"))
                    i += CSB_Write(64+6, ir.Cast(hbm_out_addr >> 32, "int"))
                    i += CSB_Write(64+7, ne.If(i.var < split_times-1, total_bits_in_each_slice, last_split_bits))
                    i += CSB_Write(64+8, port.var)
                    i += CSB_Write(64+9, 2)
                    i += While(CSB_Read(64) != 1)
                    i += ir.Inplace(hbm_out_addr, ne.Op.add, 65536)
                port += i
            port += ir.MemInit(ddr_addr, total_bytes)
        func += port
    return func


@Tasks.Register("atom.hbm.pcie2mem", hbm_accel.HBM)
def PCIe2MEM(addr, fname, total_bytes, addr_base, device, is_hbm):
    with ir.Function([ne.Var("prefix", -1, "char*")]) as func:
        path = func.args[0]
        addr = ne.Var(addr, -1)
        if is_hbm:
            with ir.For("port", 0, device.HBM_Port, 1, "uint64_t") as port:
                real_addr = addr + addr_base + port.var*(1 << device.log2_Bank_Step)
                real_path = port[ir.StrFormat("real_path", "%s/"+fname, path, port.var)]
                port += ir.MemWriteFile(ir.Cast(real_addr, "uint64_t"), real_path.var, total_bytes)
            func += port
        else:
            real_addr = addr + addr_base
            real_path = func[ir.StrFormat("real_path", "%s/"+fname, path)]
            func += ir.MemWriteFile(ir.Cast(real_addr, "uint64_t"), real_path.var, total_bytes)
    return func
