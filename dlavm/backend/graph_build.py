# Created by hanjunyi
# Copied compiler source; original authorship retained.
from ..adr import Functor, VM, Tensor, Tuple, DataEnum, TupleItem
from .plan_memory import Storage
from ..utils import LOG_WITH_PREFIX


class GraphBuild(Functor):

    def __init__(self, debug=True, onchip=False, align=0x10, output_name="output", **kwargs):
        super().__init__()
        self.output_name = output_name
        self.align = align
        self.debug = debug
        self.onchip = onchip

    def build(self, expr):
        self.graphs = []
        self.vm_step = 0
        self.call_step = 0
        self.storage = Storage()
        self.tuple_pinned_storage = set()

        # first depth-first traversal to check if result of node could be free after computing 
        info = Functor()
        info.visit(expr)
        self.info_memo = info.memo

        expr = self.visit(expr)
        self.storage.finalize_capacity()
        self.wrap_output(expr)

        return self.graphs

    def wrap_output(self, expr):
        tensor = expr.checked_type
        if isinstance(tensor, Tensor):
            self.graphs.append({
                "args": expr.ir_name,
                "type": "output",
                "name": self.output_name,
                "tensor": tensor,
            })
        elif isinstance(tensor, Tuple):
            for num, t in enumerate(tensor.tensors):
                self.graphs.append({
                    "args": expr.ir_name + f"_{num}",
                    "type": "output",
                    "name": f"{self.output_name}_{num}",
                    "tensor": t,
                })

    def _step_name(self):
        self.call_step += 1
        return f"step_{self.call_step}"

    def _vm_name(self):
        self.vm_step += 1
        return f"step_{self.vm_step}"

    def _link_storage(self, arg, expr):
        if not hasattr(self, "linked"):
            self.linked = [[arg, expr]]
            return
        for index in range(len(self.linked)):
            if arg in self.linked[index]:
                self.linked[index].append(expr)
                return
        self.linked.append([arg, expr])

    def _free_storage(self, checked_type):
        tensors = (
            checked_type.tensors
            if isinstance(checked_type, Tuple)
            else [checked_type]
        )

        released = set()

        for tensor in tensors:
            if getattr(tensor, "storage_alias", False):
                continue

            for storage_id in (
                getattr(tensor, "storage_id", None),
                getattr(tensor, "onchip", None),
            ):
                if (
                    storage_id is not None
                    and storage_id not in self.tuple_pinned_storage
                    and storage_id not in released
                ):
                    self.storage.free(storage_id)
                    released.add(storage_id)

    def _check_free(self, arg):
        if hasattr(self, "linked"):
            for index, ll in enumerate(self.linked):
                if arg in ll:
                    is_free = False
                    for a in ll:
                        if self.info_memo[a][1] != 1:
                            is_free = True
                            if arg == a:
                                self.info_memo[a][1] -= 1
                            return
                    if is_free:
                        return
                    self._free_storage(arg.checked_type)      # Tuple/Tensor free 块（含 storage_alias 跳过与 onchip）
                    del self.linked[index]
                    return
        if self.info_memo[arg][1] == 1:
            self._free_storage(arg.checked_type)              # Tuple/Tensor free 块（含 storage_alias 跳过与 onchip）
        else:
            self.info_memo[arg][1] -= 1
            
    # def _check_free(self, arg):
    #     if hasattr(self, "linked"):
    #         for index, ll in enumerate(self.linked):
    #             if arg in ll:
    #                 is_free = False
    #                 for a in ll:
    #                     if self.info_memo[a][1] != 1:
    #                         is_free = True
    #                         if arg == a:
    #                             self.info_memo[a][1] -= 1
    #                             return
    #                 if is_free:
    #                     return
    #                 if isinstance(arg.checked_type, Tuple):
    #                     for tensor in arg.checked_type.tensors:
    #                         self.storage.free(tensor.storage_id)
    #                 else:
    #                     self.storage.free(arg.checked_type.storage_id)
    #                 if hasattr(arg.checked_type, "onchip"):
    #                     self.storage.free(arg.checked_type.onchip)
    #                 del self.linked[index]
    #                 return
    #     if self.info_memo[arg][1] == 1:
    #         if isinstance(arg.checked_type, Tuple):
    #             for tensor in arg.checked_type.tensors:
    #                 self.storage.free(tensor.storage_id)
    #         else:
    #             self.storage.free(arg.checked_type.storage_id)
    #         if hasattr(arg.checked_type, "onchip"):
    #             self.storage.free(arg.checked_type.onchip)
    #     else:
    #         self.info_memo[arg][1] -= 1

    def _malloc(self, tensor, prefix, kvcache=0):
        bytesize = tensor.get_bytesize()
        if bytesize % self.align:
            bytesize = (bytesize // self.align + 1) * self.align
        if kvcache:
            return self.storage.malloc(prefix, tensor.get_bytesize({"token":1}))
        elif tensor.dtype.mapped == DataEnum.ddr:
            return self.storage.malloc(prefix, bytesize)
        elif tensor.dtype.mapped == DataEnum.hbm:
            return self.storage.malloc(prefix, bytesize)
        else:
            print("unknown device, please check!")
            exit(-1)

    def visit_var(self, expr):
        storage_id = self._malloc(expr.checked_type, expr.prefix)
        expr.checked_type.storage_id = storage_id
        self.graphs.append({
            "type": "variable",
            "name": expr.name,
            "ir_name": expr.name,
            "tensor": expr.checked_type,
        })
        setattr(expr, "ir_name", expr.name)
        return expr

    def visit_constant(self, expr):
        storage_id = self._malloc(expr.checked_type, expr.prefix)
        expr.checked_type.storage_id = storage_id
        self.info_memo[expr][1] = 0
        setattr(expr, "ir_name", f"{expr.name}_load_param")
        self.graphs.append({
            "type": "constant",
            "name": expr.name,
            "ir_name": expr.ir_name,
            "tensor": expr.checked_type,
        })
        return expr

    def visit_call(self, expr):
        new_args = [self.visit(arg) for arg in expr.args]
        expr.args = new_args


        not_last_op = True
        onchip = self.onchip and "kvcache" in expr.attrs and not_last_op and "runtime" == expr.prefix and expr.attrs.get("onchip", 1)
        if isinstance(expr.checked_type, Tuple):
            for i in range(len(expr.checked_type.tensors)):
                storage_id = self._malloc(expr.checked_type.tensors[i], expr.prefix)
                expr.checked_type.tensors[i].storage_id = storage_id
            if self.debug:
                # tp_args = ", ".join([i.checked_type.storage_id for i in new_args])
                for i in new_args:
                    if isinstance(i.checked_type, Tuple):
                        tp_args = ", ".join(i.checked_type.tensors[0].storage_id)
                    else:
                        tp_args = ", ".join(i.checked_type.storage_id)
                tp_outs = ", ".join([i.storage_id for i in expr.checked_type.tensors])
                log = f"{expr.op.name} [{tp_args}] -> [{tp_outs}]"
                LOG_WITH_PREFIX("graph", log)
        # elif isinstance(expr.checked_type, Tensor):
        #     if expr.outs is not None:
        #         expr.outs = self.visit(expr.outs)
        #         self._link_storage(expr.outs, expr)
        #         storage_id = expr.outs.checked_type.storage_id
        #     else:
        #         storage_id = self._malloc(expr.checked_type, expr.prefix)
        elif isinstance(expr.checked_type, Tensor):
            if expr.outs is not None:
                expr.outs = self.visit(expr.outs)
                self._link_storage(expr.outs, expr)
                storage_id = expr.outs.checked_type.storage_id
            elif len(new_args) == 3 and expr.attrs.get("out_offset", 0):
                # 3 参 + out_offset 的 MVM(见 tasks_0323.py len(args)==3 分支)实际把
                # 输出写入 args[2] 的 buffer + out_offset(feature_out_addr =
                # input.get_address() + out_offset),直接别名复用,不产生独立 storage。
                # 注意 4 参 + in_offset(down mvm)的输出仍写 outputs[0],必须 malloc。
                storage_id = new_args[2].checked_type.storage_id
                self.storage.reserve(storage_id, expr.attrs.get("out_offset")
                    + expr.checked_type.get_bytesize())
                # 别名张量不拥有 storage,free 时必须跳过,否则同一 id 会被
                # free 多次,free_ 列表出现重复项 → 同一块内存被二次分配
                setattr(expr.checked_type, "storage_alias", True)
            else:
                storage_id = self._malloc(expr.checked_type, expr.prefix)
            expr.checked_type.storage_id = storage_id

            capacity = expr.attrs.get("storage_capacity")
            if capacity is not None:
                self.storage.reserve(storage_id, capacity)   

            extern_debug = ""
            if onchip:
                onchip_id = self._malloc(expr.checked_type, "onchip", kvcache=1)
                setattr(expr.checked_type, "onchip", onchip_id)
                setattr(expr.checked_type, "onchip_offset", 0)
                extern_debug = f"/{onchip_id}"
            if self.debug:
                for i in new_args:
                    if isinstance(i.checked_type, Tuple):
                        tp_args = ", ".join([j.storage_id for j in i.checked_type.tensors])
                    else:
                        tp_args = ", ".join(i.checked_type.storage_id)
                # tp_args = ", ".join([i.checked_type.storage_id for i in new_args])
                log = f"{expr.op.name} [{tp_args}] -> {expr.checked_type.storage_id}{extern_debug}"
                LOG_WITH_PREFIX("graph", log)
        else:
            raise RuntimeError("GraphModule: infer_type first!")
        for arg in new_args:
            self._check_free(arg)
        setattr(expr, "ir_name", ("." + expr.op.name).split(".")[-1] + f"_{self._step_name()}")
        self.graphs.append({
            "type": "accelop",
            "op_name": expr.op.name,
            "args": [arg.ir_name for arg in expr.args],
            "ir_name": expr.ir_name,
            "tensor": expr.checked_type,
            "attrs": expr.attrs,
        })
        return expr

    # TODO: if tupleitem node should be check free, because the info_memo has these visit info
    def visit_tupleitem(self, expr):
        arg = self.visit(expr.expr)
        expr.expr = arg
        expr.checked_type = arg.checked_type.tensors[expr.index]
        if self.info_memo[expr.expr][1] != 1:
            self.info_memo[expr.expr][1] -= 1
        if isinstance(expr.expr, VM):
            self._link_storage(expr.expr, expr)
        setattr(expr, "ir_name", expr.expr.ir_name + f"_{expr.index}")
        return expr

    def visit_vm(self, expr):
        new_args = [self.visit(arg) for arg in expr.args]
        expr.args = new_args
                # accel.tuple 的各成员分别引用自己的输入存储。
        if expr.op.name == "accel.tuple":
            if (
                not isinstance(expr.checked_type, Tuple)
                or len(expr.checked_type.tensors) != len(new_args)
            ):
                raise RuntimeError("Invalid accel.tuple checked_type")

            for dst, arg in zip(expr.checked_type.tensors, new_args):
                src = arg.checked_type

                if not isinstance(src, Tensor):
                    raise RuntimeError("Only flat tensor tuples are supported here")

                dst.storage_id = src.storage_id
                dst.offset = src.offset

                for attr in (
                    "strides",
                    "heads",
                    "onchip",
                    "onchip_offset",
                    "storage_alias",
                ):
                    if hasattr(src, attr):
                        setattr(dst, attr, getattr(src, attr))

                self.tuple_pinned_storage.add(src.storage_id)

                if hasattr(src, "onchip"):
                    self.tuple_pinned_storage.add(src.onchip)

            # 已保留的存储不能留在可复用列表中。
            self.storage.free_ = [
                storage_id
                for storage_id in self.storage.free_
                if storage_id not in self.tuple_pinned_storage
            ]

            setattr(expr, "ir_name", "tuple_" + self._vm_name())

            self.graphs.append({
                "type": "virtualop",
                "op_name": expr.op.name,
                "args": [arg.ir_name for arg in new_args],
                "ir_name": expr.ir_name,
                "tensor": expr.checked_type,
                "attrs": expr.attrs,
            })

            return expr
        if isinstance(new_args[0].checked_type, Tuple):
            storage_id = [tensor.storage_id for tensor in new_args[0].checked_type.tensors]
        elif isinstance(new_args[0].checked_type, TupleItem):
            storage_id = new_args[0].checked_type.expr.storage_id
        else:
            storage_id = new_args[0].checked_type.storage_id
        if isinstance(expr.checked_type, Tuple):
            for i in range(len(expr.checked_type.tensors)):
                expr.checked_type.tensors[i].storage_id = storage_id
                if hasattr(new_args[0].checked_type, "onchip"):
                    setattr(expr.checked_type.tensors[i], "onchip", new_args[0].checked_type.onchip)
                    setattr(expr.checked_type.tensors[i], "onchip_offset", 0)
        elif isinstance(expr.checked_type, Tensor):
            expr.checked_type.storage_id = storage_id
            if hasattr(new_args[0].checked_type, "onchip"):
                setattr(expr.checked_type, "onchip", new_args[0].checked_type.onchip)
                setattr(expr.checked_type, "onchip_offset", 0)
        else:
            print("infer_type first!")
            exit(-1)
        self._link_storage(new_args[0], expr)
        tensors = [arg.checked_type for arg in expr.args]
        if isinstance(tensors[0], Tuple):
            func = expr.op.get_attr("driver", tensors[0].tensors[0].device)
        elif isinstance(tensors[0], TupleItem):
            func = expr.op.get_attr("driver", tensors[0].expr.device)
        else:
            func = expr.op.get_attr("driver", tensors[0].device)
        if func is None:
            if isinstance(tensors[0], Tuple):
                func = expr.op.get_attr("compute", tensors[0].tensors[0].device)
            elif isinstance(tensors[0], TupleItem):
                func = expr.op.get_attr("compute", tensors[0].expr.device)
            else:
                func = expr.op.get_attr("compute", tensors[0].device)
        new_checked_type = func(tensors, expr.checked_type, expr.attrs)
        if isinstance(new_checked_type, TupleItem):
            expr.checked_type = new_checked_type.expr
        else:
            expr.checked_type = new_checked_type

        if expr.attrs.get("external_write", False):
            if expr.op.name != "repeat":
                raise RuntimeError("external_write is only supported for the Host sequence view")
            self.storage.reserve(expr.checked_type.storage_id, expr.checked_type.get_bytesize())

        setattr(expr, "ir_name", ("." + expr.op.name).split(".")[-1] + f"_{self._vm_name()}")
        self.graphs.append({
            "type": "virtualop",
            "op_name": expr.op.name,
            "args": [arg.ir_name for arg in expr.args],
            "ir_name": expr.ir_name,
            "tensor": expr.checked_type,
            "attrs": expr.attrs
        })
        return expr

