<!-- Created by hanjunyi -->
# Qwen3.6-35B-A3B：dlavm 算子图编译器（方案A）

## 已回归旧编译主线

正式编译链是：

```text
adr.var_hbm / adr.const_hbm
    → dlavm.nn.mvm_f16xi4 / adr.tuple
    → transform.infer_type
    → backend.build
    → mod.get_source / mod.get_prototxt
    → output/*.h、*.prototxt、model_manifest.json
```

**没有 LayerGraph、自定义节点解释器或整网 JSON callback 调度。** 旧原型已归档到 `archive/`，不参与构建。底层 dlavm 源码在本工程中，四个旧工程保持只读。

## 直接编译

```bash
cd Qwen3.6-35B-A3B-Compiler
python3 script/only_hbm/qwen36_moe_gdn_scheme_a.py
```

从本工程 `configs/qwen36_config.json` 读取配置，不依赖原模型目录、权重或 FPGA Demo。首次执行从本工程 native 源码构建支持库到 `build/`。

默认输出目录现在是熟悉的 **`output/`**。

## 模型脚本与Python推理对照

主脚本 `script/only_hbm/qwen36_moe_gdn_scheme_a.py` 的函数：

- `projection()`：声明真实INT4权重、FP16 BN常量，构造 MVM 算子。
- `qwen36_gdn_projection()`：同一输入产生 QKV、Z、a、b 四个图输出。
- `qwen36_full_attention_projection()`：同一输入产生 Q/gate、K、V。
- `qwen36_moe_gate_up()`：一个专家的 gate/up 两个图输出；实际top8和shared expert复用该子图。
- `qwen36_linear()`：out projection、router、down、LM head tile等。

`compiler/backend_build.py` 只封装相同的 infer_type/backend.build流程，**不直接调用底层Tasks拼CSR**。

## 为什么是多个NPU子图，而不是一个全NPU图？

方案A保留CPU：普通norm、GDN conv/L2/gates/FP32状态/gated norm、full attention core和MoE routing/激活/合并。

因此沿用旧上板工程CPU协作的方式：

```text
CPU norm
  → NPU GDN projection.model_run
  → CPU GDN核心
  → NPU out projection.model_run
  → CPU residual/norm
  → NPU router.model_run
  → CPU top8
  → NPU expert gate_up.model_run
  → CPU SiLU乘法
  → NPU expert down.model_run
  → CPU weighted merge / shared expert / residual
```

CPU段在Demo的可读host流程中显式连接，不把它伪装成dlavm已支持的NPU算子。该方案当前生成13个真实子图，不声称已完成一个全NPU40层图。

## 头文件结构

每个子图头由 backend.build 生成，含：

- `hbm0、hbm1...` 权重/BN地址；
- `runtime0、runtime1...` 中间张量地址；
- 输入输出地址别名；
- 权重和BN逐port文件装载函数、`load_params()`；
- `mvm_f16xi4_step_*()` CSR和完成轮询；
- `model_run()` 子图入口。

子图用 C++ namespace 隔离地址名称。FPGA板为32port×256MiB，子类将参数装载地址步长设为28，避免继承旧默认1GiB步长。

主要产物：

```text
output/
├── qwen36_gdn_projection.h
├── qwen36_full_attention_projection.h
├── qwen36_moe_gate_up.h
├── qwen36_linear_<chin>_<chout>.h
├── qwen36_scheme_a.h           # 子图头汇总，不是callback模型
├── runtime_bindings.h          # 只绑定动态权重/输入/输出地址并调用model_run
├── *.prototxt                  # backend图可视化文本
└── model_manifest.json         # backend分配的边界/常量/存储参数
```

动态专家cache需要运行时绑定权重地址；`runtime_bindings.h`只修改已生成的地址变量，不生成另一套算子调度/CSR。当前token=1，prefill在host串行推进；批量prefill待后续实现。

## 导出到Demo（仅开发时）

```bash
python3 compiler/export_demo.py --demo /path/to/Qwen3.6-35B-A3B-FPGA-Demo
```

复制头文件和manifest进Demo自己的 `generated/`。**部署Demo不需要本编译器工程**，Demo的build也不会重新调用编译器。

## 迁移与依赖

Compiler目录本身独立。复制时可以排除 `archive/`、`build/`、`output/`、`evidence/`。

依赖：Linux、Python>=3.10、NumPy、支持C++17的g++。保留 `LICENSE.dlavm` 和源代码，遵循原GPLv3许可。复制来源见 `VENDORED_SOURCES.json`。

## 验证

```bash
python3 -I tests/test_standalone.py
```

测试把工程复制到干净路径，不带已有build/output，禁止访问旧工程、模型和Demo；验证本地导入、backend.build产物和C++头编译。

Demo已完成新头的三组FPGA合成MVM、真实GDN+MoE单层和40层短聊天对接。**此前四层精度门槛仍失败，未放宽阈值，也未启动方案B/C。**
