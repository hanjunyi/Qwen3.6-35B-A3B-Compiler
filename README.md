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

Demo已完成方案A子图对接；此前四层CPU/FPGA精度门槛仍有失败，不放宽阈值。

## 方案A优化子图（用户已验证提交）

```bash
python3 script/only_hbm/qwen36_scheme_a_optimized.py
```

输出 `output_opt/` 的硬件LM-head argmax图、可选SiLU/mul/down fused专家图，同样经adr/infer_type/backend.build。运行 `compiler/export_demo.py` 会复制这些头到Demo/generated_opt；部署不需要Compiler。专家SiLU近似仅可选。

## MTP多token校验图（新增未提交）

```bash
python3 script/only_hbm/qwen36_mtp_verify.py
```

生成output_mtp的1..9token finalLN/LMhead共18个真实图，无gather，保留全部hidden/logits行。仍adr/infer_type/backend.build，export_demo复制到Demo/generated_mtp。每行Argmax通过host流式读取计算，不只读取单个R40；参考用户qwen3-8b.py/多token读取函数，但不修改这两份用户参考文件。

Demo新增实际MTP量化FC＋fullattention/MoE层、主模型speculative验证和state回退。默认2草稿，可1..8、可--no-mtp关闭；MTP运行只用本地资产/头。1/2/3/9行deviceLN/LMheadArgmax与单行对拍通过，默认串行target校验保持greedy语义，batch校验仍实验。详情见Demo/MTP_DEVELOPMENT_LOG.md；目前MTP没有提速，不自动提交/push。

`python3 -I tests/test_mtp_standalone.py`验证干净路径重建18图和C++头编译。

## 工程5 GDN对齐：K-narrow staged图（新增未提交）

```bash
python3 script/only_hbm/qwen36_gdn_kn_stage.py
```

输出output_gdn_kn的6图、bindings_gdn_kn.h和manifest_gdn_kn.json；图表达式与qwen36_gdn_stage_batch.py相同，命名空间改为q36_kn_*避免静态符号冲突，仍走adr/infer_type/backend.build/get_source。export_demo复制到Demo/generated_gdn_kn；新project.py和导出脚本拒绝向工程5/拷贝decode目录写产物。

这是按工程5“冷步供零、暖步窄K搬运”模式做的架构对齐，不导入其冻结AUX二进制/ELF/PDI，也不复现13.733TPS。`manifest_gdn_kn.json`记录active_ports=8、warm_k_carrying_ports=1、expected recurrent START=196、bit_exact_engineering5_port=false、production_promoted=false。Demo的native控制DMA桥实现冷/暖搬运及正零witness，详见Demo/GDN_KN_ALIGNMENT.md。干净路径重建/C++头编译测试：`python3 -I tests/test_gdn_kn_standalone.py`。

后续对齐（新增未提交）：`q36_kn_read`/`q36_kn_outer` 的 `vcache2hbm` 使用 `csb_burst=True`，把F2W的130..145共16个CSR寄存器写合成生成头里一次 `CSB_Write_Burst_16(130,...)`，图形状、启动数和100us guard不变。部署时Demo HAL必须提供该extern（当前`runtime/fpga_hal.cpp`已实现，并有`--gdn-kn-expand-burst`诊断展开与同板A/B工具）；旧HAL不带此符号会编译失败，不会静默回退。standalone测试校验这两张图的burst/prototxt契约。

## 多head GDN F2W试验（新增未提交，失败保留）

```bash
python3 script/only_hbm/qwen36_gdn_km_stage.py
```

生成output_gdn_km的多head read图和两张F2W layout probe图，export_demo复制到Demo/generated_gdn_km。仍走adr/infer_type/backend.build。干净目录重建/C++头编译：`python3 -I tests/test_gdn_km_standalone.py`。

同板对拍显示一次32head F2W写入的dynamic-weight layout与现有MVM期待不一致，hidden/state不等；该后端不可用于验收，详见Demo/GDN_KM_FAILURE_LOG.md。不替换c-k-narrow，不设默认，不自动提交/push。

## Full attention NPU 编译探针（新增未提交，PROBE_ONLY）

```bash
python3 script/only_hbm/qwen36_full_attention_probe.py
python3 -I tests/test_fa_probe_standalone.py
```

`compiler/backend_build.py` 新增 `compile_symbolic_graph`（不改 `compile_graph`），处理 `ne.Var` 符号形状。探针用本地 dlavm 的 `rope_qwen`/`kcache2hbm`/`mvm_f16xf16(w_trp=True)`/`softmax` 生成 `output_fa_probe/q36_fa_symbolic.h`：`model_run(HANDLE&, int token, int last_token)` 把位置作为运行时参数，一张动态图覆盖不同 cache 长度；同板/地址尚未接入 Demo，探针形状仍是8b式 head_dim128，Qwen3.6 的 head_dim256/partial RoPE64/输出门/GQA/地址冲突是正式接入前要解决的。详见 Demo/FULL_ATTENTION_NPU_ALIGNMENT.md。未commit/push。

## GDN阶段合批图（用户已提交）

```bash
python3 script/only_hbm/qwen36_gdn_stage_batch.py
```

输出output_gdn_fast的6图：全32headdecay、单headread、全head delta、单headouter、全headupdate、conv→SiLU消费者。全部仍adr/infer_type/backend.build；compile_graph新增可选init_addr，A默认不变，dynamicweight临时显式0x0ef00000。

export_demo复制到Demo/generated_gdn_fast。本轮不改变GDN方程/FP16运算边界，不强制多headF2W（旧源码有索引/锁死问题记录）；通过按阶段合并EW减少START。完整C339→215START，32step输出/state与原Cexact，整网decode0.422→0.592TPS，31ID一致；CPU严格精度门槛原有失败保留，不替换A。

测试 `python3 -I tests/test_gdn_stage_standalone.py`在干净目录重建/编译头；Demo本地头和native源码独立部署。逻辑差异/参考Native16限制见Demo/GDN_SPEEDUP_LOG.md。新代码不commit/push。

## MoE旧版设备累加对照图（用户已提交）

```bash
python3 script/only_hbm/qwen36_moe_device_sum.py
```

输出 `output_moe/` 的add2048图、bindings和manifest，同样通过adr/infer_type/backend.build。两个external input用不复用hbm符号，输出独立，runtime按Top8rank顺序重绑定执行。Demo通过residentFP16 BN路由表及本地down图组合调用，不新增模型IR/手写CSR。

`compiler/export_demo.py`同步复制到Demo/generated_moe。Demo必须带generated_moe重建HAL，运行不读Compiler。测试 `python3 -I tests/test_moe_standalone.py`验证干净路径重建及C++头编译。FP16sum不是CPUFP32逐位等价，当前速度不明确胜过batch，保持实验模式；精确prefill合批在Demohost/cache中实现，不需新图。详见Demo/MOE_REMAINING_ALIGNMENT.md。所有新代码不commit/push。

## 方案C完整GDN算术图（用户已提交，精度/速度升级未验收）

```bash
python3 script/only_hbm/qwen36_gdn_scheme_c.py
```

输出 `output_c/` 的6个真实NPU图：因果conv4、SiLU(sigmoid乘输入)、Q/K L2Norm、beta/decay门控、完整state recurrence、输出gatednorm。每个图明确调用 `transform.infer_type`、`backend.build`，输出旧式hbm/runtime地址、load_params/CSR/model_run。CPU仅负责layout/广播/head对应/幂次范围调整和调度，图之间仍有host传输；不称为单一全设备融合内核。

state/history在HBM双buffer/ring持久维护；32head控制一次/port上传，C++在设备端顺序执行head图，不逐headPythonDMA。NPU仍使用FP16状态和16段激活近似。新增norm `logical_channels`属性默认行为不变，原A图未使用；用常量epsilon通道和幂次范围调整，不使用C1的CPUepsilon修正。

`compiler/export_demo.py`会同时复制output_c到Demo/generated_c。清单包含header指纹、各图真实边界与state区域。Demo构建/运行不需要Compiler。干净路径C编译和C++header检查：

```bash
python3 -I tests/test_c_standalone.py
```

完整C功能已接通，长生成正常EOS；真实输入严格精度门槛失败，速度比A慢，不默认启用、不宣称生产验收。详情见Demo/C_DEVELOPMENT_LOG.md。C1早期输出消费者仍可由 `qwen36_gdn_scheme_c1.py`单独生成到output_c1，保留作实验对照。

所有新代码未commit/push，用户统一验证后自行提交。

## Compiler 图地址驱动的专家链特征复用（新增未提交）

`script/only_hbm/qwen36_feature_reuse.py` 从 `output/model_manifest.json` 的 `qwen36_linear_2048_256` 输入符号导出 `output_feature_reuse/q36_feature_reuse.h` 与 manifest；`compiler/export_demo.py` 导出到 Demo `generated_feature_reuse/`。主线仍是 adr -> infer_type -> backend.build -> get_source，无新 IR/手写 CSR。Demo 侧实测 decode +4.6%，详见 Demo 的 WAVE29_FEATURE_REUSE.md；契约 `tests/test_feature_reuse_standalone.py`。
