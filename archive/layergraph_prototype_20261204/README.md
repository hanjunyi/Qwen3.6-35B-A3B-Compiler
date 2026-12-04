<!-- Created by hanjunyi -->
# Qwen3.6-35B-A3B 独立编译器

**本工程已包含所需 dlavm 源码、native 支持库源码和默认模型配置。编译不再依赖旧 `/home/metachip/dlavm_simtool/`、模型下载目录或 FPGA Demo。**

## 直接编译

```bash
cd Qwen3.6-35B-A3B-Compiler
python3 script/only_hbm/qwen36_moe_gdn_scheme_a.py
```

默认生成到本工程 `generated/`：

- `qwen36_scheme_a.h`：40层整网方案A调度、LM head、单token入口。
- `qwen36_layer00.h`～`qwen36_layer39.h`：逐层调度头。
- `mvm_kernels.h`：21种实际 NPU MVM CSR、分块循环和完成轮询。
- `model_schedule.json`：模型节点、CPU/NPU分工、状态和地址合同。
- `mvm_kernels.json`：内核参数和本地源码指纹；路径为工程相对路径。

不访问FPGA，不加载权重，不启动Demo。可以从任意工作目录使用脚本绝对路径。

可选配置与输出：

```bash
python3 script/only_hbm/qwen36_moe_gdn_scheme_a.py \
  --config configs/qwen36_config.json --output /tmp/qwen36-headers
```

也支持 `--model /path/to/Qwen3.6-35B-A3B`，只读取该目录的 `config.json`，不是默认依赖。已有输出文件会重新生成并覆盖；旧工程和本工程源码目录禁止作为输出位置。`--dlavm`/`--compiler`外部源码参数已移除。

## 迁移到其他服务器

复制整个 `Qwen3.6-35B-A3B-Compiler/` 目录即可；可以不复制 `build/`、`generated/`、`__pycache__/`。

依赖：

- Linux，Python 3.10或以上。
- NumPy（见 `requirements.txt`）。
- 支持C++17的g++，或用 `CXX` 指定兼容编译器。

例如在目标服务器已有Python环境内：

```bash
python3 -m pip install -r requirements.txt
python3 script/only_hbm/qwen36_moe_gdn_scheme_a.py
```

首次执行自动从本工程 `dlavm/clib/process.cc`、`process.h` 构建 `build/dlavm_support.so`。源码/架构变化时重建；不依赖复制来的旧机器二进制库。**迁移时建议不复制 `build/`，保证在目标机器重建。**

## 代码结构与学习入口

```text
Qwen3.6-35B-A3B-Compiler/
├── script/only_hbm/qwen36_moe_gdn_scheme_a.py  # 模型构图主入口
├── dlavm/                                    # 本地编译器源码
│   ├── adr/                                  # Tensor、类型与图表示
│   ├── op/                                   # 算子及形状/属性
│   ├── driver/op/nn/ohbm/                     # 实际NPU lowering
│   ├── driver/ir/                            # CSR与控制流IR
│   ├── target/                               # C++ codegen
│   ├── device/                               # OHBM几何参数
│   ├── ne/                                   # 符号表达式
│   ├── backend/、transform/、utils/            # 编译基础设施
│   └── clib/                                 # 本地native源代码与FFI
├── compiler/
│   ├── generate_mvm.py                       # 本地dlavm内核编译，无模块注入
│   ├── emit_schedule.py                      # .h格式化，和模型构图分离
│   ├── project.py                            # 工程路径与输出保护
│   └── build_model.py                        # 兼容入口
├── configs/qwen36_config.json                # 默认模型配置，无外部绝对路径
├── generated/                                # 44个编译产物
├── build/                                    # 自动构建库
├── tests/                                    # .h检查与干净迁移测试
├── VENDORED_SOURCES.json                      # 复制源码范围、来源与指纹
├── LICENSE.dlavm                             # 原工程GPLv3许可证，原文保留
├── requirements.txt
└── run.txt
```

模型脚本按Python推理顺序拆分，建议依次阅读：

1. `qwen36_gdn_attention()`：QKV/Z/a/b投影 → CPU GDN递推/gated norm → out projection。
2. `qwen36_full_attention()`：Q/gate、K、V投影 → Q/K norm、partial RoPE、KV、attention → output projection。
3. `qwen36_expert_body()`：gate/up → SiLU乘法 → down → 加权累加。
4. `qwen36_moe_sparse_block()`：router/top8 → routed experts + gated shared expert。
5. `qwen36_decoder_block()`：norm → attention → residual → norm → MoE → residual。
6. `qwen36_text_model()`：40层串联和最后norm/LM head。

`LayerGraph`只记录有序算子、命名张量和执行位置；复杂的C++格式化不在模型函数中。

## 方案A头文件的真实含义

方案A包含CPU执行的GDN状态、norm、非线性、full attention core和部分合并，不能虚构成全NPU图。

- `mvm_kernels.h`：由本地dlavm产生的真实硬件CSR函数。
- `qwen36_scheme_a.h`：有明确CPU/NPU节点的异构callback调度。
- FPGA Demo编译并调用这些实际`.h`，由callback provider执行CPU边界和NPU大投影。
- 不是完全脱离Python的原生C++文本运行器；prefill目前仍token串行。

本次独立化和代码整理不改变以上执行划分，不意味着新增NPU算子支持。方案B/C尚未开始。

## 本地源码范围

复制了所用编译器包及相关编译目录的Python源、FP20/权重转换native源，共145个来源文件，约0.9MB原始源码。没有复制旧权重、模型文件、输出、大模板、仿真运行器、Windows DLL或缓存。

所有新复制源码头包含 `Created by hanjunyi`，并保留原作者信息。许可证文件必须原文复制，创建说明记录在清单与本文，不改许可证内容。分发时保留 `LICENSE.dlavm` 和对应源码，按原工程GPLv3许可处理。

native FFI使用本地正常导入，已移除原先的 `sys.modules['dlavm.clib']` 注入和占位weight transform。MVM权重打包仍由Demo的明确signed-INT4 packer完成；复制来的通用FFI weight-transform接口并不是已验证的Qwen3.6打包后端。

## 验证

```bash
python3 -I tests/test_standalone.py
g++ -std=c++17 -O2 tests/header_check.cpp -o build/header_check
./build/header_check
```

干净迁移测试不带build或generated，禁止访问旧工程、原模型和Demo，检查只从迁移目录导入dlavm、重建native库、直接运行生成产物、重复编译一致性及C++头文件编译。

独立化前后生成的全部`.h`逐字节一致。模型配置清单增加创建信息、源码清单改为本地相对路径，因此JSON来源元数据允许变化，不伪称所有文件都未改变。

## 当前数值状态

方案A短聊天生成8个token与同量化CPU参考一致；四层精度用例仍有失败，不能把编译独立化/头文件检查通过等同于所有模型数值通过。详见Demo的 `PROGRESS.md`。

**四个旧工程全部只读；本次改动只在两个新工程中。**
