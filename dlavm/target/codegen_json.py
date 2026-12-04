# Created by hanjunyi
# Copied compiler source; original authorship retained.
import json

from dlavm import ne
from dlavm.ne.expr import InpOp
from dlavm.driver import ir, transform
from . import targets
from .codegen_base import CodeGenBase, CodeGenEngine


# ne.Op / ne.InpOp 的 op dict 以身份反查 op 名（add/sub/...），用于 JSON 序列化
_NE_OP_NAMES = {id(op): name for name, op in vars(ne.Op).items() if isinstance(op, dict)}
for _name, _op in vars(InpOp).items():
    if isinstance(_op, dict):
        _NE_OP_NAMES[id(_op)] = _name
    if isinstance(_op, type):
        for _sub_name, _sub_op in vars(_op).items():
            if isinstance(_sub_op, dict):
                _NE_OP_NAMES[id(_sub_op)] = _sub_name


@CodeGenEngine.Register(targets.json)
class CodeGenJson(CodeGenBase):
    """JSON 命令流后端：与 targets.hpp 并列，产出与 .h 等价的 JSON 结构。

    覆盖 .h 的全部有效信息：
    - storage 表（id → 地址 + 大小，按前缀分组）
    - 主函数（模型入口，含参数与 body 命令流）
    - 全部被调用 step / load_param 函数（调用关系按 .h 展开顺序）
    - 命令流语句：assign/for/if/while/csb_write/csb_read/call/
      ddr_write_bin（bin 权重外置，file 为路径模板）/sprintf 等
    表达式统一为结构化节点：常量 → 数字；变量 → {"var": name}；
    运算 → {"op": "add"/..., "args": [...]}；lpu_sim/pylpu 运行时直接消费。
    """

    data_type = {
        "int32": "int",
        "int64": "int64_t",
    }

    def __init__(self) -> None:
        super().__init__()
        self._func_defs = []
        self._memo_lib = []
        self._storage = None

    def set_storage(self, storage):
        """由 BuildModule 注入 Storage 对象，用于导出地址 + 字节大小。"""
        self._storage = storage

    def main(self, stmt: ir.Function):
        stmt = transform.InferArgs(handle=True).Visit(stmt)
        self._func_defs = []
        self._memo_lib = []
        if isinstance(stmt, ir.Function):
            # 直接传入单个主函数的形态
            result = self._visit_function_dict(stmt)
        else:
            # regs_build 的 lib 是 BlockSplit：body 内含 storage/inputs/outputs
            # Block 与 load_params / model_run 等 Function，逐项序列化，
            # Function 节点单列标注（.h 中即为各 static void 函数）
            result = {
                "body": [self._top_item(b) for b in stmt.body],
            }
        return self._sanitize({
            "model": result,
            "functions": self._func_defs,
            "storage": self._storage_json(),
        })

    def _sanitize(self, obj):
        """兜底清洗：残余的 ne/ir 节点统一转为 JSON 可编码结构，不丢信息。"""
        if isinstance(obj, dict):
            return {k: self._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._sanitize(v) for v in obj]
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, ne.Var):
            return {"var": obj.name}
        if isinstance(obj, ne.Numb):
            return obj.data
        if isinstance(obj, ne.If):
            return {
                "op": "select",
                "args": [
                    self._sanitize(obj.judge_expr),
                    self._sanitize(obj.then_expr),
                    self._sanitize(obj.else_expr),
                ],
            }
        if isinstance(obj, ne.Expr):
            return {
                "op": self._op_name(obj.op),
                "args": [self._sanitize(a) for a in obj.args],
            }
        # 其余 ir 节点等未知对象：保留其字符串形式，保证可编码
        return str(obj)

    def _top_item(self, stmt):
        if isinstance(stmt, ir.Function):
            return {"stmt": "function", **self._visit_function_dict(stmt)}
        return self.Visit(stmt)

    def BriefAnnotation(self, text):
        # JSON 输出不带注释行，信息并入 "meta"（见 BuildModule.get_source）
        return text

    # ---------- Storage 表 ----------

    def _storage_json(self):
        if self._storage is None:
            return {}
        storage = self._storage
        prefixes = getattr(storage, "sort_keys", None) or list(storage.memo_.keys())
        out = {}
        for prefix in prefixes:
            memo = storage.memo_.get(prefix, {})
            out[prefix] = [
                {
                    "id": id_,
                    "address": "0x%09x" % (node.address),
                    "byte_size": node.byte_size,
                }
                for id_, node in memo.items()
            ]
        return out

    # ---------- 函数 ----------

    def _visit_function_dict(self, stmt: ir.Function):
        def_args = [
            {
                "var": arg.name,
                "dtype": arg.dtype,
                "max_data": getattr(arg, "max_data", None),
            }
            for arg in stmt.args
        ]
        return {
            "name": stmt.name,
            "ret": stmt.ret,
            "args": def_args,
            "body": [self.Visit(b) for b in stmt.body],
        }

    def VisitFunction(self, stmt: ir.Function):
        return self._visit_function_dict(stmt)

    def VisitCall(self, stmt: ir.Call):
        if isinstance(stmt.func, ir.Function):
            # 复用 codegen_h 的展开约定：被调函数按首次出现顺序收入函数表
            if stmt.func.name not in self._memo_lib:
                self._memo_lib.append(stmt.func.name)
                self._func_defs.append(self._visit_function_dict(stmt.func))
            node = {
                "stmt": "call",
                "func": stmt.func.name,
                "args": [self.Visit(i) for i in stmt.args.values()],
            }
            if stmt.ret is not None:
                node["ret"] = self.Visit(stmt.ret)
            return node
        print("Warning! CodeGenJson Visit Call!")
        print(stmt)
        return {}

    def VisitExternCall(self, stmt: ir.ExternCall):
        node = {
            "stmt": "call",
            "func": stmt.name,
            "args": [self.Visit(i) for i in stmt.args],
        }
        if stmt.ret is not None:
            node["ret"] = self.Visit(stmt.ret)
        return node

    def VisitReturn(self, stmt: ir.Return):
        return {"stmt": "return", "value": self.Visit(stmt.data)}

    # ---------- 控制流 ----------

    def VisitIf(self, stmt: ir.If):
        return {
            "stmt": "if",
            "judge": self.Visit(stmt.judge),
            "then": [self.Visit(b) for b in stmt.then_block.body],
            "else": [self.Visit(b) for b in stmt.else_block.body],
        }

    def VisitFor(self, stmt: ir.For):
        return {
            "stmt": "for",
            "var": {
                "var": stmt.var.name,
                "dtype": stmt.var.dtype,
                "max_data": getattr(stmt.var, "max_data", None),
            },
            "init": self.Visit(stmt.init),
            "extent": self.Visit(stmt.extent),
            "stride": self.Visit(stmt.stride),
            "body": [self.Visit(b) for b in stmt.body],
        }

    def VisitWhile(self, stmt: ir.While):
        return {
            "stmt": "while",
            "judge": self.Visit(stmt.judge),
            "body": [self.Visit(b) for b in (stmt.body or [])],
        }

    def VisitBlock(self, stmt: ir.Block):
        return {"stmt": "block", "body": [self.Visit(b) for b in stmt.body]}

    def VisitBlockSplit(self, stmt: ir.BlockSplit):
        return {
            "stmt": "block",
            "namespace": str(stmt.namespace) if stmt.namespace is not None else None,
            "body": [self.Visit(b) for b in stmt.body],
        }

    def VisitMacroDefine(self, stmt: ir.MacroDefine):
        return {
            "stmt": "macro",
            "name": stmt.name,
            "body": [self.Visit(b) for b in stmt.body],
        }

    def VisitAnnotation(self, stmt: ir.Annotation):
        return {"stmt": "comment", "text": stmt.text}

    # ---------- 赋值 / CSB / DDR ----------

    def VisitAssign(self, stmt: ir.Assign):
        dtype = stmt.dtype
        if dtype in self.data_type.keys():
            dtype = self.data_type[dtype]
        return {
            "stmt": "assign",
            "var": stmt.var.name,
            "dtype": dtype,
            "value": self.Visit(stmt.value),
        }

    def VisitAssignVar(self, stmt: ir.AssignVar):
        return {
            "stmt": "assign_var",
            "var": stmt.var.name,
            "value": self.Visit(stmt.value),
        }

    def VisitInplace(self, stmt: ir.Inplace):
        op = stmt.op.get("inplace", "+=")
        return {
            "stmt": "inplace",
            "var": stmt.var.name,
            "op": op,
            "value": self.Visit(stmt.data),
        }

    def VisitCSBWrite(self, stmt: ir.CSB_Write):
        return {
            "stmt": "csb_write",
            "reg": self.Visit(stmt.addr),
            "value": self.Visit(stmt.data),
        }

    def VisitCSBRead(self, expr: ir.CSB_Read):
        return {"op": "csb_read", "args": [self.Visit(expr.addr)]}

    def VisitMemWrite(self, stmt: ir.MemWrite):
        return {
            "stmt": "ddr_update",
            "addr": self.Visit(stmt.addr),
            "value": self.Visit(stmt.data),
        }

    def VisitMemWriteFile(self, stmt: ir.MemWriteFile):
        # bin 权重外置：file 为路径模板（含 %s / %02llu 占位符），
        # JSON 内保存去引号的模板，由运行时相对化解析
        file = stmt.file
        if isinstance(file, str) and len(file) >= 2 and file[0] == '"' and file[-1] == '"':
            file = file[1:-1]
        return {
            "stmt": "ddr_write_bin",
            "file": file,
            "addr": self.Visit(stmt.addr),
            "size": self.Visit(stmt.size),
        }

    def VisitMemInit(self, stmt: ir.MemInit):
        return {
            "stmt": "init",
            "addr": self.Visit(stmt.addr),
            "size": self.Visit(stmt.size),
        }

    def VisitStrFormat(self, stmt: ir.StrFormat):
        return {
            "stmt": "sprintf",
            "var": stmt.var.name,
            "fmt": stmt.target,
            "args": [self.Visit(i) for i in stmt.args],
        }

    # ---------- 表达式 ----------

    def VisitData(self, data):
        return data

    def VisitVar(self, expr: ir.Var):
        return self.Visit(expr.var)

    def VisitOp(self, expr: ir.Op):
        return {
            "op": self._op_name(expr.op_type),
            "args": [self.Visit(expr.arg0), self.Visit(expr.arg1)],
        }

    def VisitCast(self, expr: ir.Cast):
        return {
            "op": "cast",
            "dtype": expr.dtype,
            "args": [self.Visit(expr.var)],
        }

    def VisitNe(self, expr: ne.Expr):
        return self._ne_to_json(expr.simplify())

    def _ne_to_json(self, e):
        if isinstance(e, ne.Numb):
            return e.data
        if isinstance(e, ne.Var):
            return {"var": e.name}
        if isinstance(e, ne.If):
            # 三目表达式（.h 中的 cond ? a : b）
            return {
                "op": "select",
                "args": [
                    self._ne_to_json(e.judge_expr),
                    self._ne_to_json(e.then_expr),
                    self._ne_to_json(e.else_expr),
                ],
            }
        if isinstance(e, ne.Expr):
            return {
                "op": self._op_name(e.op),
                "args": [self._ne_to_json(a) for a in e.args],
            }
        # 兜底：int/float/str 等裸值
        return e

    @staticmethod
    def _op_name(op):
        name = _NE_OP_NAMES.get(id(op))
        if name is not None:
            return name
        if isinstance(op, dict):
            if op.get("inpop"):
                # 未登记的一元 op，退化为 cpp 模板名
                return str(op.get("cpp", op))
            return str(op.get("cpp", op)).strip()
        return str(op)
