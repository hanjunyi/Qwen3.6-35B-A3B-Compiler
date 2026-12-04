# Created by hanjunyi
# Copied compiler source; original authorship retained.
"""atom 级任务。

收编 op：atom.hbm.pcie2mem（HBM 权重装载，唯一实现）。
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

@Tasks.Register("atom.hbm.pcie2mem", ohbm_accel.OHBM)
def PCIe2MEM(addr, fname, total_bytes, addr_base, device, is_hbm, ports_occupied):
    with ir.Function([ne.Var("prefix", -1, "char*")]) as func:
        path = func.args[0]
        addr = ne.Var(addr, -1)
        if is_hbm:
            if ports_occupied is None:
                ports_occupied = device.HBM_Port
            with ir.For("port", 0, ports_occupied, 1, "uint64_t") as port:
                # real_addr = addr+("0x4000000000") + addr_base + port.var*(1 << device.log2_Bank_Step)
                real_addr = addr + addr_base + port.var*(1 << device.log2_Bank_Step)
                real_path = port[ir.StrFormat("real_path", "%s/"+fname, path, port.var)]
                port += ir.MemWriteFile(ir.Cast(real_addr, "uint64_t"), real_path.var, total_bytes)
            func += port
        else:
            real_path = func[ir.StrFormat("real_path", "%s/"+fname, path)]
            func += ir.MemWriteFile(addr, real_path.var, total_bytes)
    return func
