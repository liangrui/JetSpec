# JetSpec 代码深度解析文档集

> 本文档集对 [JetSpec](https://github.com/hao-ai-lab/JetSpec) 项目（论文 [arXiv:2606.18394](https://arxiv.org/abs/2606.18394)）进行系统性的代码深度解析，覆盖**代码结构、设计理念、原理、实现细节**四层，并单独成节深入剖析**实验复现**与论文对齐情况。

<p align="center">
  <img src="../assets/jetspec_logo.png" alt="JetSpec Logo" width="180">
</p>

## 阅读路径

| 角色 | 推荐顺序 |
|---|---|
| **研究者**（想读懂论文 + 复现实验） | 00 → 05 → 03 → 02 → 07 |
| **工程师**（想理解架构 + 改代码） | 00 → 02 → 01 → 03 → 04 → 07 |
| **用户**（想跑起来 + 自定义） | 00 → 06 → 01 → 03 |
| **全员**（系统学习） | 00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 |

## 文档总览

| # | 文件 | 类型 | 一句话 |
|---|---|---|---|
| 00 | [00_总览_项目与设计哲学.md](./00_总览_项目与设计哲学.md) | **总** | 项目定位、三层架构、N0→N3 里程碑、7 条设计哲学 |
| 01 | [01_核心架构_HF参考实现.md](./01_核心架构_HF参考实现.md) | 分 | `jetspec/core/`：HF + DynamicCache + SDPA 单流参考实现 |
| 02 | [02_推理引擎_优化底座.md](./02_推理引擎_优化底座.md) | 分 | `jetspec/inference_engine/`：分页 KV、Triton 核、CUDA graph |
| 03 | [03_树算法_构造与接受.md](./03_树算法_构造与接受.md) | 分 | `jetspec/tree/`：6 个已注册算法 + 接受机制 + budget 设计 |
| 04 | [04_模型与草稿器.md](./04_模型与草稿器.md) | 分 | `jetspec/models/` + `draft*.py`：DFlash 头 + 3 级 drafter |
| 05 | [05_基准与实验_论文复现.md](./05_基准与实验_论文复现.md) | 分**★** | 7 个实验 × 流程图 + 论文对齐 + 残差分析 |
| 06 | [06_使用指南_案例集.md](./06_使用指南_案例集.md) | 分 | 5 个基础案例 + 3 个进阶案例 + 选型决策树 |
| 07 | [07_总结_设计哲学与展望.md](./07_总结_设计哲学与展望.md) | **总** | 全链路串联 + 损失不变量证明 + 路线图 + 同类对比 |

★ = 用户要求重点关注的实验篇

## 文档间关系

```mermaid
graph LR
    Index[README<br/>索引]
    subgraph 总 [总览与总结]
        Z00[00 总览<br/>项目与设计哲学]
        Z07[07 总结<br/>设计哲学与展望]
    end
    subgraph 分 [分论：5 大子系统 + 指南]
        F01[01 核心架构<br/>HF 参考实现]
        F02[02 推理引擎<br/>优化底座]
        F03[03 树算法<br/>构造与接受]
        F04[04 模型与草稿器]
        F05[05 基准与实验<br/>论文复现★]
        F06[06 使用指南<br/>案例集]
    end
    Index --> Z00
    Z00 --> F01
    Z00 --> F02
    Z00 --> F03
    Z00 --> F04
    Z00 --> F05
    Z00 --> F06
    F01 -.契约.-> F02
    F02 -.单向依赖.-> F03
    F04 -.drafter.-> F01
    F04 -.drafter.-> F02
    F05 -.bench.-> F01
    F05 -.bench.-> F02
    F06 -.examples.-> F01
    F06 -.examples.-> F02
    F06 -.examples.-> F03
    F01 --> Z07
    F02 --> Z07
    F03 --> Z07
    F04 --> Z07
    F05 --> Z07
    F06 --> Z07
    classDef total fill:#ffe4b5,stroke:#333,stroke-width:2px
    classDef partial fill:#e6f3ff,stroke:#333,stroke-width:1px
    classDef focus fill:#ffd6d6,stroke:#c00,stroke-width:2px
    class Z00,Z07 total
    class F05 focus
    class F01,F02,F03,F04,F06 partial
```

**图 0-1：文档集导航图**。橙色为「总」篇（首尾呼应 7 条设计哲学），蓝色为「分」篇（每篇聚焦一个子系统），红色★为用户重点关注的实验篇。虚线表示契约/依赖关系。

## 全文约定

- **代码引用**：所有源码引用使用可点击链接 + 行号锚点，例如 [llm.py:189](../jetspec/core/llm.py#L189)。
- **图表**：Mermaid 流程图/架构图/时序图为主，辅以 ASCII 图与对 `assets/` 下 PNG/GIF 的引用。每图均带「图 N-M：标题」+ 文字说明。
- **写作风格**：每篇严格遵循「总—分—总」——开头一段总览，中间分论小节，结尾一段回扣。
- **语言**：简体中文；代码注释保留英文原样。
