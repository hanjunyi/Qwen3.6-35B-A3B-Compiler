# Created by hanjunyi
# Copied compiler source; original authorship retained.
from ..adr import Functor, VM, Tensor, Tuple, DataEnum
from .graph_build import GraphBuild 
from dlavm.driver import Tasks, ir, transform
from dlavm import ne


class RegsBuild(GraphBuild):

    def __init__(self, wt2hbm, ddr_base, hbm_base, lite=False, namespace=False, min_loop=2, addr_dtype="uint64_t", const={}, **kwargs):
        super().__init__(**kwargs)
        self.wt2hbm = wt2hbm
        self.ddr_base = ddr_base
        self.hbm_base = hbm_base
        self.addr_dtype = addr_dtype
        self.namespace = namespace
        self.opt_pass = transform.Sequence([
            transform.FoldConstant(const=const),
            # transform.LoopSimplify(min_loop=min_loop, eliminate=False),
            # transform.FoldConstant(),
            transform.DeadCodeEliminate(),
            transform.AddDebugSign(),
        ])

    def _base_addr(self, tensor):
        if tensor.dtype.mapped == DataEnum.hbm:
            return self.hbm_base
        elif tensor.dtype.mapped == DataEnum.ddr:
            return self.ddr_base
        else:
            raise RuntimeError("get unknown type of tensor mapped device")

    def build(self, expr, init_addr, mod_name):
        self.inputs = ir.Block()
        self.outputs = ir.Block()
        self.load_params = ir.Function([], name=mod_name+"_load_params")
        self.model_run = ir.Function([], name=mod_name)
        lib = ir.BlockSplit()
        if self.namespace:
            lib.namespace = mod_name
            self.load_params.name = "load_params"
            self.model_run.name = "model_run"

        graphs = super().build(expr)

        self.storage.set_address(init_addr)
        base_addr_map = {
            "hbm": self.hbm_base,
            # These regions are carved out of HBM address space as well.
            # Make their exported base addresses absolute to match `hbm`.
            "hbm_cache": self.hbm_base,
            "runtime": self.hbm_base,
            "insts": self.hbm_base,
            "ddr": self.ddr_base,
        }
        lib.body = [self.storage.export(self.addr_dtype, base_addr_map=base_addr_map), self.inputs, self.outputs, self.load_params, self.model_run]
        return lib, graphs, self.storage, None, None

    def wrap_output(self, expr):
        super().wrap_output(expr)
        tensor = expr.checked_type
        if isinstance(tensor, Tensor):
            if hasattr(tensor, "csb_read"):
                with ir.Function([], ret="int", name="wrap_" + self.output_name) as f:
                    f += ir.Return(ir.CSB_Read(tensor.csb_read))
                self.outputs += f
            else:
                # storage_id already includes base addr (via Storage.export(base_addr_map=...))
                address = ne.Var(tensor.storage_id, -1, "uint64_t") + tensor.offset
                self.outputs += ir.Assign("output", address, "uint64_t")
                # main.cpp 契约别名（T-PYTEST 2026-11-11）：模板执行入口
                # main.cpp 按 Tuple/argmax 形态引用 output_0 读回输出——
                # 单输出模型原生成 `output`，补同址别名 output_0 使
                # main.cpp 对全部模型形态可编译（Tuple 路径本就出
                # output_{num}，不受影响）
                self.outputs += ir.Assign("output_0", address, "uint64_t")
                # main.cpp 无条件调用 wrap_output(device)（reg40 读回在
                # argmax 形态才有语义）——标量输出补同款实现（读 reg40，
                # 标量模型未写过该寄存器，读回为陈旧 0，无害）。body 用
                # CSB_Read 而非 Return(0)：InferArgs 按 used_args 过滤
                # 形参，空实现会把 device 参数滤掉导致签名 ()
                # 与 main.cpp 契约不符（T-PYTEST 2026-11-11 实测踩坑）
                with ir.Function([], ret="int",
                                 name="wrap_" + self.output_name) as f:
                    f += ir.Return(ir.CSB_Read(40))
                self.outputs += f
        elif isinstance(tensor, Tuple):
            for num, t in enumerate(tensor.tensors):
                if hasattr(t, "csb_read"):
                    with ir.Function([], ret="int", name="wrap_" + self.output_name) as f:
                        f += ir.Return(ir.CSB_Read(t.csb_read))
                    self.outputs += f
                else:
                    # storage_id already includes base addr (via Storage.export(base_addr_map=...))
                    address = ne.Var(t.storage_id, -1, "uint64_t") + t.offset
                    self.outputs += ir.Assign(f"{self.output_name}_{num}", address, "uint64_t")

    def visit_var(self, expr):
        expr = super().visit_var(expr)
        tensor = expr.checked_type
        # storage_id already includes base addr (via Storage.export(base_addr_map=...))
        address = ne.Var(tensor.storage_id, -1, "uint64_t") + tensor.offset
        self.inputs += ir.Assign(expr.name, address, "uint64_t")
        return expr

    def visit_constant(self, expr):
        expr = super().visit_constant(expr)
        device, storage_id = expr.checked_type.device, expr.checked_type.storage_id
        total_bytes = expr.checked_type.get_bytesize()
        # Storage.export() already bakes base addresses into hbm*/ddr* variables
        # via base_addr_map. If we also pass self.hbm_base/self.ddr_base into the
        # load tasks, the generated address becomes (hbmX + base) + base.
        # So for data-loading tasks we pass 0 and let hbm*/ddr* carry the base.
        hbm_base_for_task = 0
        ddr_base_for_task = 0
        if expr.dtype.mapped == DataEnum.hbm and expr.dtype.dtype == DataEnum.int4:
            if self.wt2hbm:
                # TODO: temp ddr storage should not be "runtime0" at all times
                func = Tasks.Get("atom.hbm.wt2hbm", device)("runtime0", storage_id, expr.data, total_bytes, ddr_base_for_task, device)
            else:
                func = Tasks.Get("atom.hbm.pcie2mem", device)(storage_id, expr.data, total_bytes, hbm_base_for_task, device, True, expr.ports_occupied)
        elif expr.dtype.mapped == DataEnum.hbm:
            func = Tasks.Get("atom.hbm.pcie2mem", device)(storage_id, expr.data, total_bytes, hbm_base_for_task, device, True, expr.ports_occupied)
        elif expr.dtype.mapped == DataEnum.ddr:
            func = Tasks.Get("atom.hbm.pcie2mem", device)(storage_id, expr.data, total_bytes, ddr_base_for_task, device, False, expr.ports_occupied)
        else:
            raise RuntimeError("Unsupport!")
        func.name = expr.ir_name
        func_ir = self.opt_pass(func)
        self.load_params += ir.Call(func_ir)
        self.load_params.update_args(func_ir.args)
        return expr

    def visit_call(self, expr):
        expr = super().visit_call(expr)
        args = [arg.checked_type for arg in expr.args]
        if isinstance(expr.checked_type, Tuple):
            func = expr.op.get_attr("compute", expr.get_device())(args, expr.checked_type.tensors, expr.attrs)
        elif isinstance(expr.checked_type, Tensor):
            func = expr.op.get_attr("compute", expr.get_device())(args, [expr.checked_type], expr.attrs)
        else:
            raise RuntimeError("GraphModule: infer_type first!")
        if isinstance(func, list):
            for func_member in func:
                if func_member != ir.Empty:
                    func_member.name = expr.ir_name
                    func_ir = self.opt_pass(func_member)
                    self.model_run += ir.Call(func_ir)
                    self.model_run.update_args(func_ir.args)
        else:    
            if func != ir.Empty:
                func.name = expr.ir_name
                func_ir = self.opt_pass(func)
                self.model_run += ir.Call(func_ir)
                self.model_run.update_args(func_ir.args)
        return expr
