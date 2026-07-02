# JetSpec 代码深度解析文档规划

## 摘要 (Summary)

为 JetSpec 项目（`/workspace`，arXiv:2606.18394 — *JetSpec: Breaking the Scaling Ceiling of Speculative Decoding with Parallel Tree Drafting*）生成一套中文深度代码解析文档，保存到 `/workspace/ReadCode/` 目录。

文档采用「总—分—总」结构：
- **首篇总览**项目全貌、设计哲学、论文对应关系
- **5 篇分论**逐一剖析每个核心子系统（core / inference_engine / tree / models+drafters / bench+实验）
- **1 篇使用指南**配完整可运行案例
- **末篇总结**回扣设计哲学、串联全链路、展望路线图

每篇文档配 Mermaid 流程图/架构图/时序图 + 文字说明；可复用 `assets/` 下已有 PNG/GIF；实验篇单独成节、详细到「论文指标 → 复现脚本 → 流程图 → 输出示例」全链路。

---

## 当前状态分析 (Current State Analysis)

通过 4 个并行 search agent 已完整读完下列 35 个核心源文件（含 `file:line` 引用），对项目架构、设计哲学、实现细节、实验脚本均已掌握：

### 项目本质
- **JetSpec** 是 LLM 推测解码（speculative decoding）的高速实现，核心创新是 *causal parallel tree drafting*：草稿头一次性并行提出一棵 token 树，冻结的目标模型在 *tree-causal mask* 下用一次前向验证整棵树，按目标自身 logits 选最长接受路径 → **构造上无损**。
- 论文（`arXiv:2606.18394`，hu2026jetspec，2026）报告 Qwen3-8B 在 MATH-500 上 **9.64× 端到端加速**、B200 上 **1150 tok/s**。
- README.md:14, 41 给出全部 benchmark 加速比（GSM8K 7.82×, AIME25 8.78×, HumanEval 7.12×, MBPP 6.73×, LCB 7.67×, MT-Bench 4.58×）。

### 代码结构（已通过 LS + Glob 验证）
```
/workspace/
├── README.md / CONTRIBUTING.md / pyproject.toml / LICENSE
├── .github/workflows/ci.yml                # CPU-only CI
├── assets/                                  # logo, demo.gif, speedup PNG
├── jetspec/
│   ├── __init__.py                          # PEP 562 懒加载顶层 API
│   ├── draft.py                             # Drafter/TreeDrafter 抽象 + 测试桩
│   ├── draft_head_adapter.py                # 真实草稿头适配器（含 Compiled/Graphed）
│   ├── core/                                # HF 参考实现（5 文件）
│   │   ├── llm.py / model_runner.py / sampler.py
│   │   └── tree_attention_kernel.py         # 非分页 Triton 树注意力 monkeypatch
│   ├── inference_engine/                    # 优化底座（10 文件，N0–N3 全部 shipped）
│   │   ├── engine.py (~1600 行，核心)
│   │   ├── scheduler.py / paged_kv_cache.py
│   │   ├── paged_attn_backend.py / paged_tree_attn.py / paged_tree_attn_op.py
│   │   ├── attn_metadata.py / compiled_verify_stack.py / graph_capture.py
│   │   ├── DESIGN.md / README.md
│   ├── models/                              # 目标加载 + DFlash 草稿头 + MoE 融合
│   │   ├── qwen3.py / draft_head.py / moe_fused.py
│   └── tree/                                # 引擎无关的树构造 + 接受（已注册 6 + 占位 3）
│       ├── _core/ (base/accept/ancestor/extend/fanout_cap_builder/registry/topk_build)
│       ├── baselines/accum_logp.py
│       ├── tree_to_chain/fanout_cap/top2gap.py
│       ├── semantic_aware/ (task_router/reasoning_router/class_histogram)
│       ├── profile_guided/ (depth_rank_histogram + 2 占位)
│       ├── layer_conditional/path_conditional_refresh.py (占位)
│       └── ROADMAP.md
├── examples/ (basic/engine/tree 共 4 个示例)
└── bench/
    ├── reference/  (benchmark.py / dflash_baseline.py / hf_fa2_decode_baseline.py)
    ├── engine/     (tps_walltime.py)
    └── profiling/  (5 个：含 compare_engine_with_vllm_integration.py / depth_rank 双版本 / tree_diagnostics / conditioned_draft_logits)
```

### 关键设计哲学（已从源码 + DESIGN.md + ROADMAP.md 提炼）
1. **单向依赖**：`engine → tree`，绝不允许反向（`jetspec/tree/` 不导入任何引擎；CONTRIBUTING.md:124）。
2. **双底座**：`jetspec/core/`（HF+SDPA，单流，正确性 oracle）↔ `jetspec/inference_engine/`（分页 KV + 自有 Triton 核 + CUDA graph，吞吐底座）。
3. **构造上无损**：每轮只 commit 验证前向自身的 greedy（llm.py:238-246, engine.py:873-875）；任意 drafter 都无损 → 测试桩先行。
4. **里程碑阶梯 N0→N3**：paged KV → 单流树 spec → 连续批处理 → Triton 树注意力核 + torch.compile + CUDA graph（N3 verify-only 7.31× vs fork 7.55×，DESIGN.md:62-84）。
5. **nano-vllm 教义**：用最少代码复现大引擎性能（DESIGN.md:18-19, README.md:22-24）。
6. **分桶稳定形状**：`_TREE_BUCKETS = (16,32,64,128,192,256)` + `reserve_capacity` 一次性扩容 → 编译图零重编译（engine.py:44, 92-102；paged_kv_cache.py:171-215）。
7. **算法可插拔**：`@register_tree_algo` 装饰器 + `get_algorithm(name, **kwargs)`（registry.py:18-35）；6 个已注册算法在身份参数下都退化为 `accum_logp` → **无损可换**（accum_logp.py:7-10）。
8. **预算 = 全局上限，cap = 形状**：heap 循环按累积 log-prob 保留最高概率节点（fanout_cap_builder.py:44, 50）。

### 论文与代码的对应关系（实验篇核心）
- 论文端到端加速比 ↔ README.md:41 + `assets/end_to_end_speedup_barplot_refined_v2_page.png`
- 引擎 TPS / accept_len 表 ↔ README.md:250-258
- verify-only 7.31× vs fork 7.55× ↔ DESIGN.md:71-84 + `bench/profiling/compare_engine_with_vllm_integration.py`
- 6 个树算法 ↔ README.md:264-274 + `jetspec/tree/ROADMAP.md:9-17`
- DFlash 草稿头（causal parallel drafting）↔ `jetspec/models/draft_head.py:1-12`（vendored from PTD）
- B2 lever（bf16 TILE_SIZE 16→32 for B200）↔ `paged_tree_attn.py:325`
- A3-BUCKET（分桶防重编译）↔ `engine.py:44, 465-496`
- A3-HIDDEN（编译栈带隐藏态抽头）↔ `compiled_verify_stack.py:127-130, 264-271`

---

## 拟创建文件 (Proposed Changes)

在 `/workspace/ReadCode/` 下创建 9 个文件（8 篇正文 + 1 索引）。所有文档使用简体中文、GitHub-flavored Markdown、Mermaid 图表。

### 文件 1：`/workspace/ReadCode/README.md`（索引）
- 目录、阅读路径建议（按角色：研究者 / 工程师 / 用户）
- 文档间关系 Mermaid 图
- 一句话提炼每篇

### 文件 2：`/workspace/ReadCode/00_总览_项目与设计哲学.md`（**总**）
**总分总结构**：先总（项目是什么、解决什么）→ 分（架构、依赖、里程碑）→ 总（一句话哲学）

内容：
- 1. 项目定位：JetSpec = causal parallel tree drafting 的工程实现
- 2. 核心问题：autoregressive drafter（每深度一次前向）vs block-diffusion（独立打分分支）的取舍；JetSpec 一次前向 + 因果分支条件化
- 3. 论文对应：arXiv:2606.18394 关键贡献、9.64× MATH-500、1150 tok/s
- 4. 仓库三层架构 Mermaid 图：`core` ↔ `inference_engine` ↔ `tree` 单向依赖
- 5. N0→N3 里程碑阶梯表（来源：DESIGN.md:46-84）
- 6. 性能结果表（README.md:250-258）
- 7. 设计哲学 7 条（来自上面分析）
- 8. 阅读路径

**配图**：
- Mermaid 架构图：三层模块依赖
- Mermaid 时间线：N0→N3 里程碑
- 引用 `assets/jetspec_logo.png` + `assets/end_to_end_speedup_barplot_refined_v2_page.png`

### 文件 3：`/workspace/ReadCode/01_核心架构_HF参考实现.md`（**分**）
**总分总**：先总（core 模块职责）→ 分（5 文件逐一剖析）→ 总（与引擎的契约）

内容：
- 1. 模块定位：HF + DynamicCache + SDPA 4D mask，单流，正确性 oracle
- 2. `__init__.py`：仅暴露 `LLM`、`SamplingParams`
- 3. `sampler.py:10-17`：greedy vs temperature 阈值 1e-5
- 4. `model_runner.py`：单一前向缝，`_capture_target_hidden` hook 模式，`_masked_verify_attention` FA2→SDPA 临时切换（model_runner.py:36-58, 61-87, 94-153）
- 5. `tree_attention_kernel.py`：非分页 Triton 树注意力，monkeypatch `ALL_ATTENTION_FUNCTIONS["sdpa"]`，`_tree_attn_fwd` flash-attention online-softmax + prefix/tree 分区掩码（tree_attention_kernel.py:91-179, 219-245）
- 6. `llm.py`（核心）：
  - `make_cache` / `make_static_cache` 防 recompile（llm.py:30-76）
  - `generate()` AR 基线（llm.py:189-227）
  - `generate_chain()` 线性 spec（llm.py:229-317）
  - `generate_tree()` → `_generate_tree_kv_cached()` 持久缓存路径（llm.py:319-613）
  - 持久缓存不变量：`cache.get_seq_length() == committed.shape[1] - 1`（llm.py:279, 380-387）
  - `_select_kv_cache` 接受路径 KV 紧凑化（llm.py:86-112）
  - 深度型 RoPE：兄弟节点共享位置（llm.py:507）
  - 接受：`gpu_tree_accept`（greedy）/ `tree_accept`（采样）（llm.py:568-586）
- 7. 与 inference_engine 的契约：相同 tree contract，相同不变量，仅替换 KV 存储

**配图**：
- Mermaid 时序图：一次 tree round 的 prefill → draft → build → verify → accept → KV-gather
- Mermaid 流程图：`_generate_tree_kv_cached` 主循环
- ASCII 图：4D 加性掩码的 prefix | tree 分区
- Mermaid 类图：`LLM` / `ModelRunner` / `Drafter` 关系

### 文件 4：`/workspace/ReadCode/02_推理引擎_优化底座.md`（**分**，最大篇幅）
**总分总**：先总（N0–N3 设计目标 + 7.31× 战果）→ 分（10 文件 + 4 后端层）→ 总（无损性的多后端保证）

内容：
- 1. 为什么需要第二个底座（DESIGN.md:8-23）
- 2. 后端分层（engine.py:67-77）：
  - `_KERNEL_BACKENDS`（5）：paged tree-attn custom_op
  - `_COMPILED_BACKENDS`（4）：+ CompiledVerifyStack 替换验证前向
  - `_CUDAGRAPH_BACKENDS`（2）：+ 每桶 CUDA graph replay
  - `_LOGICAL_KV_BACKENDS`（2）：+ 逻辑槽位无 gather 路径
- 3. `paged_kv_cache.py`（核心存储）：
  - per-layer `(num_blocks, block_size, num_heads, head_dim)` 池 + per-seq 块表
  - `allocate / append / reserve_tree_slots / reserve_logical_slots / gather / free` 全生命周期
  - 引用计数 + LRU 时钟（paged_kv_cache.py:273-298, 635-711）
  - 向量化 scatter 替代 per-token DtoD（paged_kv_cache.py:352-358）
- 4. `scheduler.py`：FCFS 准入 + LRU 驱逐，状态机 `WAITING→PREFILL→DECODE→FINISHED` + `CHECKPOINTED`（scheduler.py:13-17, 122-168）
- 5. `paged_tree_attn.py` + `paged_tree_attn_op.py`（Triton 核）：
  - `@torch.library.custom_op` 作为 `torch.compile(fullgraph=True)` 的不透明融合边界（paged_tree_attn_op.py:28-79）
  - 2D online-softmax，GQA in-kernel，prefix vs query 节点分区（paged_tree_attn.py:54-272）
  - `qq_bias` 即树祖先掩码的加性偏置（paged_tree_attn.py:234-246）
  - 逻辑 KV 槽位重映射（L5 无 gather）（paged_tree_attn.py:165-193）
  - B200 调优：`TILE_SIZE=32`（paged_tree_attn.py:325）
- 6. `attn_metadata.py`：per-seq 状态 → 核输入张量打包
- 7. `compiled_verify_stack.py`（A3 编译栈）：
  - `torch.compile(self._stack, fullgraph=True, dynamic=False)`（compiled_verify_stack.py:168）
  - 精确复现 `Qwen3Attention.forward`：q/k-norm 在 transpose 前，`apply_rotary_pos_emb` on `(1,H,N,D)`
  - in-graph node-KV scatter（compiled_verify_stack.py:238-239）
  - `mark_dynamic` 防 recompile storm（compiled_verify_stack.py:307-320）
  - `need_hidden=False`（A3-INT，logits-only）vs `=True`（A3-HIDDEN，真实 DraftHead 路径）
  - `fuse_gemms=True` 融合 QKV + gate_up（compiled_verify_stack.py:138-161）
- 8. `graph_capture.py`（CUDA graph）：
  - `GraphedVerify`：每桶一张图，STAGED 输入 vs REUSED 池（graph_capture.py:48-237）
  - `GraphedTreeAccept`：接受 walk 也图化（graph_capture.py:240-323）
  - `_capture_bucket`：捕获前 warm twice + 共享 graph pool（graph_capture.py:151-178）
- 9. `engine.py` 主循环（`generate_tree`，engine.py:591-1183）：
  - 6 步循环：draft → build → reserve slots → verify (3 路径) → accept → commit (gather / logical)
  - `_pad_tree_to_bucket` 桶填充无损性论证（engine.py:465-496）
  - `_maybe_extend_tree` P1 ceiling raise（engine.py:109-146）
- 10. 损失不变量的多后端保证（每个后端如何 oracle 等价 SDPA）

**配图**：
- Mermaid 架构图：4 后端分层叠加
- Mermaid 状态图：序列在 scheduler 中的生命周期
- Mermaid 流程图：`generate_tree` 一轮 6 步循环（含 3 路径分支）
- Mermaid 时序图：CUDA graph capture + replay
- ASCII 图：paged KV 池 + 块表布局
- ASCII 图：qq_bias 块对角结构
- Mermaid 流程图：Triton 核 tile 循环

### 文件 5：`/workspace/ReadCode/03_树算法_构造与接受.md`（**分**）
**总分总**：先总（TreeAlgorithm 抽象 + 6 已注册 + 3 占位）→ 分（每个算法机制）→ 总（budget vs cap 二维设计空间）

内容：
- 1. `TreeAlgorithm` ABC + `DraftTree` 数据类（base.py:17-91）
- 2. 三个适配器上下文旋钮：`refresh_drafter_fn` / `profile_table` / `prompt_info`（base.py:60-90）
- 3. 注册机制 `@register_tree_algo`（registry.py:18-35）
- 4. 共享构造骨架 `build_with_per_depth_cap`（fanout_cap_builder.py:18-75）：best-first heap on cum-logprob
- 5. 祖先矩阵 `build_ancestor_matrix`：BFS 序保证 `O(N)` parent-before-child（ancestor.py:19-55）
- 6. 接受算法双形态：
  - `tree_accept` CPU 走 `child_maps`（accept.py:144-183）
  - `gpu_tree_accept` GPU 指针倍增 `O(log max_depth)`（accept.py:73-141）
- 7. 6 个已注册算法机制（每个含公式 + 机制 + 身份恢复 + niche）：
  - `accum_logp`（accum_logp.py:42-90）：全 fanout 基线
  - `top2gap_fanout`（top2gap.py:35-114）：`b_d = max(1, round(K·σ(−β·(g_d−g_0))))`
  - `task_router`（task_router.py:70-148）：3 类 prompt → 模板
  - `reasoning_router`（reasoning_router.py:63-140）：正则 + logit fingerprint
  - `class_histogram`（class_histogram.py:65-143）：task class → 直方图模板
  - `depth_rank_histogram`（depth_rank_histogram.py:38-107）：离线 `(d,r)` 概率表 + τ 阈值
- 8. 3 个占位算法机制（path_conditional_refresh / online_warmup / template_bandit）
- 9. `extend.py` P1 ceiling raise：`splice_chain` / `splice_subtree`
- 10. budget × cap 二维设计空间表 + Mermaid 决策树

**配图**：
- Mermaid 类图：TreeAlgorithm 继承体系
- Mermaid 流程图：`build_with_per_depth_cap` heap 循环
- ASCII 图：一棵示例 DraftTree（token/parent/depth/ancestor）
- Mermaid 流程图：`gpu_tree_accept` 指针倍增
- Mermaid 决策树：算法选择（按 budget / prompt 类型 / 是否有 profile）
- ASCII 图：6 算法的 cap 形态对比

### 文件 6：`/workspace/ReadCode/04_模型与草稿器.md`（**分**）
**总分总**：先总（DFlash 范式 + 测试桩先行）→ 分（target / draft head / adapter 三层）→ 总（一接口两实现：桩 vs 真头）

内容：
- 1. DFlash 范式：草稿头子类化 `Qwen3PreTrainedModel`，共享 target 的 `embed_tokens` + `lm_head`（draft_head.py:1-12）
- 2. `models/qwen3.py`：`load_target` + `resolve_attn_implementation`（qwen3.py:13-71）
- 3. `models/draft_head.py`（vendored from PTD）：
  - `DFlashDraftModel` 架构（draft_head.py:310-382）
  - `target_layer_ids` 选择规则 `build_target_layer_ids`（draft_head.py:41-50）
  - `extract_context_feature` 多层拼接（draft_head.py:53-63）
  - cross-conditioning attention：K/V 来自 target_hidden，Q 来自 noise embedding（draft_head.py:113-224）
  - block-causal mask（draft_head.py:97-110）
  - KV-cache `layer_idx` 修复（draft_head.py:170-182）
  - `HiddenDimAdapter` 仅 smoke 用（draft_head.py:271-302）
- 4. `models/moe_fused.py`：`torch._grouped_mm` 替换 HF MoE 块（moe_fused.py:16-115）
- 5. `draft.py` 测试桩（4 个）：
  - `RepeatDrafter` / `TargetEchoDrafter`（chain）→ 验证 verify/accept/rollback losslessness
  - `RandomTreeDrafter` / `TargetEchoTreeDrafter`（tree）→ 验证树 verify 路径
  - 设计意图：先验证管线，再上真头
- 6. `draft_head_adapter.py`（3 级真实 drafter）：
  - `_DraftHeadForward` 共享前向（draft_head_adapter.py:27-130），含 `draft_shift` 修复
  - `DraftHeadDrafter`（chain，eager）
  - `DraftHeadTreeDrafter`（tree，eager）
  - `CompiledDraftHead`：分桶 `torch.compile`（draft_head_adapter.py:208-443）
  - `GraphedDraftHead`：CUDA graph replay，**生产 headline 配置**（draft_head_adapter.py:446-602）

**配图**：
- Mermaid 架构图：target + draft head + adapter 三层关系
- Mermaid 时序图：DFlash 草稿头一次 forward 的数据流
- ASCII 图：block-causal mask（ctx | block 因果）
- Mermaid 类图：Drafter / TreeDrafter / DraftHeadDrafter / CompiledDraftHead / GraphedDraftHead 继承
- Mermaid 流程图：3 级 drafter 的性能阶梯

### 文件 7：`/workspace/ReadCode/05_基准与实验_论文复现.md`（**分**，**重点独立一节**）
**总分总**：先总（论文指标 + 复现矩阵）→ 分（每个 bench 脚本 + 论文实验）→ 总（实验结论 + 与论文对齐情况）

> **用户明确要求**：实验要详细、单独一节、结合论文、配流程图 + 文字说明。本文档是该要求的承载者。

内容：
- 1. 论文实验总览（arXiv:2606.18394）：
  - 端到端加速比表（README.md:41）：MATH-500 9.64× / GSM8K 7.82× / AIME25 8.78× / HumanEval 7.12× / MBPP 6.73× / LCB 7.67× / MT-Bench 4.58×
  - 引擎 TPS 表（README.md:250-258）：MATH-500 1150 tok/s / accept_len 9.56 / ...
  - 配图：引用 `assets/end_to_end_speedup_barplot_refined_v2_page.png` + 文字解读
- 2. 复现矩阵（论文指标 ↔ 代码脚本 ↔ 运行命令）大表
- 3. **实验 1：HF 参考基准**（`bench/reference/benchmark.py`）
  - 7 个指标定义（accept_len / d0..d3 / tree / ar_tps / spec_tps / speedup）（benchmark.py:8-14）
  - 数据集 chat-template 格式化（benchmark.py:44-73）
  - `_direct_target_ar_decode` AR 基线（benchmark.py:147-225）
  - DFlash block baseline 对照（dflash_baseline.py）
  - 流程图：warmup → AR leg → (DFlash leg) → per-algo tree leg → 输出 JSONL + 表
  - 完整运行命令（README.md:162-177）+ 期望输出示例
- 4. **实验 2：引擎 wall-clock TPS**（`bench/engine/tps_walltime.py`）
  - `--drafter graphed` 是 headline 配置（README.md:184-187）
  - `JETSPEC_BACKEND=triton_paged_tree_cudagraph_nogather` + `--session`
  - 流程图：load prompt bank → warm-all → AR leg → tree leg → speedup
  - 完整运行命令（README.md:189-203）+ 期望输出示例
- 5. **实验 3：verify-only 7.31× vs fork 7.55×**（`bench/profiling/compare_engine_with_vllm_integration.py`）
  - CUDA event 分割：drafter 单独计时并排除（compare_engine_with_vllm_integration.py:124-177）
  - cudagraph 路径的 capture vs verify 计时分离（compare_engine_with_vllm_integration.py:154-173）
  - 流程图：event-split wiring 全图
  - 输出 `RESULT JetSpec verify-only decode_cuda_speedup = X.XXx [fork=7.55x]`
- 6. **实验 4：vLLM 集成 MATH-500 / HumanEval**（README.md:205-240）
  - `vllm-jetspec` fork + `jetspec_profiling_math500_tree_budget_bsz_sweep.sh`
  - TP=4, BATCH=1, MAX_TREE_BUDGET=128, MAX_TOKENS=512
  - 流程图：vLLM fork + JetSpec 集成路径
- 7. **实验 5：B2 离线 profile 构建**（`bench/profiling/collect_depth_rank_stats.py` + `depth_rank_profile.py`）
  - 两版差异：纯 HF recompute vs 引擎上 bench-side 重建树
  - 输出 `{"depth_rank_accept": [[...]], "meta": {...}}` JSON
  - 流程图：profile → JSON → `depth_rank_histogram` 算法消费
- 8. **实验 6：P3 path-conditioning 探针**（`bench/profiling/compare_conditioned_draft_logits.py`）
  - 决策：`P3_BUILD` if `lift >= 0.15` else `P3_KILL`
  - 流程图：marginal vs conditioned logits 对比
- 9. **实验 7：树诊断指纹**（`bench/profiling/collect_tree_diagnostics.py`）
  - `metrics_report.txt` key=value 块，与 fork 直接 diff
- 10. 实验结论 + 与论文对齐情况表 + 残差分析（accept_len 6.96 vs fork 7.16）

**配图**（重点）：
- 引用 `assets/end_to_end_speedup_barplot_refined_v2_page.png` + 文字
- 引用 `assets/engine_demo_light.gif` + 文字
- Mermaid 流程图：每个实验的端到端流程（共 7 张）
- Mermaid 时序图：CUDA event 分割
- Mermaid 流程图：profile → JSON → 算法消费闭环
- 表格：论文指标 ↔ 脚本 ↔ 命令 ↔ 期望输出
- 表格：实验结论 vs 论文（含残差分析）

### 文件 8：`/workspace/ReadCode/06_使用指南_案例集.md`（**分**）
**总分总**：先总（两条执行路径 + 安装）→ 分（4 个 example 全剖析 + 3 个进阶 case）→ 总（选型决策树）

内容：
- 1. 安装：`pip install -e '.[bench,kernel]'` + 可选 extras（README.md:49-64, CONTRIBUTING.md:8-26）
- 2. 模型权重表（README.md:70-83）：6 个 draft head
- 3. 两条执行路径：`jetspec.core.LLM` vs `jetspec.inference_engine.JetSpecEngine`
- 4. **案例 1**：最简生成（`examples/basic/simple_generate.py`）
  - 完整代码 + 运行命令 + 期望输出
- 5. **案例 2**：HF 参考树 spec（README.md:108-118 + `examples/tree/jetspec_tree_generate.py`）
  - `LLM.generate_tree` API + `DraftHeadTreeDrafter`
  - 参数解释：`block_size / tree_depth / tree_width / budget / algo`
- 6. **案例 3**：优化引擎树 spec（README.md:122-153）
  - `JetSpecEngine(attn_backend="triton_paged_tree_compiled")`
  - `--drafter graphed` 配置
- 7. **案例 4**：算法 sweep（`examples/tree/jetspec_tree_algo_sweep.py`）
  - 多 budget × 多 algo 网格，TPF + exact-prefix 双指标
- 8. **案例 5**：引擎后端 A/B（`examples/engine/jetspec_engine_generate.py`）
  - SDPA vs triton_paged_tree，TPS 对比
- 9. **进阶案例 A**：自定义 drafter（继承 `TreeDrafter`，实现 `propose_logits`）
- 10. **进阶案例 B**：注册自定义树算法（`@register_tree_algo`）
- 11. **进阶案例 C**：使用 profile-guided `depth_rank_histogram`（先跑 profiler 再消费）
- 12. 选型决策树（按场景：demo / 复现论文 / 生产 / 自定义算法）

**配图**：
- Mermaid 决策树：选型（demo / 复现 / 生产 / 自定义）
- Mermaid 流程图：profile-guided 完整闭环
- 代码块：每个案例完整可运行代码

### 文件 9：`/workspace/ReadCode/07_总结_设计哲学与展望.md`（**总**）
**总分总**：先总（回扣 7 条设计哲学）→ 分（全链路一图串 + 损失不变量证明链）→ 总（路线图 + 个人评价）

内容：
- 1. 设计哲学 7 条回扣（与 00 篇呼应）
- 2. 全链路一图：prompt → token → draft → tree → verify → accept → commit → output
- 3. 损失不变量的传递链：每个后端如何 oracle 等价 SDPA
- 4. 性能杠杆清单（A3-BUCKET / A3-HIDDEN / B2 TILE_SIZE / L5 no-gather / CUDA graph / fused GEMM）
- 5. 路线图（ROADMAP.md 占位算法 + vLLM phase）
- 6. 与同类系统对比（vLLM fork / SpecDec / Medusa / EAGLE）
- 7. 个人评价：工程亮点 + 可改进点

**配图**：
- Mermaid 全链路图（端到端）
- Mermaid 损失不变量传递链
- 表格：JetSpec vs 同类系统

---

## 假设与决策 (Assumptions & Decisions)

### 决策
1. **语言**：简体中文（用户用中文提问）。
2. **图表方案**：使用 **Mermaid** 图表（GitHub/VS Code/Typora 原生渲染，纯文本可版本控制，适合代码文档），辅以 ASCII 图与对 `assets/*.png`/`*.gif` 的引用。**不使用** `text_to_image` URL（按系统约束，该 URL 仅用于 web 页面，不适用于 markdown 文档）。
3. **文档数量**：8 篇正文 + 1 篇索引 = 9 个文件，对应「总—分—分—分—分—分(实验)—分(指南)—总」结构。
4. **实验篇独立成节**：作为 `05_基准与实验_论文复现.md`，承载用户「实验要详细、单独一节、结合论文、配流程图 + 文字说明」的全部要求。
5. **代码引用**：所有引用使用 clickable `file:///` 链接 + 行号锚点（如 [llm.py:189](file:///workspace/jetspec/core/llm.py#L189)），符合系统 Code Reference 规范。
6. **写作风格**：每篇严格遵循「总—分—总」：开头 1 段总览，中间分论小节，结尾 1 段回扣。
7. **配图密度**：每篇至少 3 张图（Mermaid/ASCII/引用），每张图都有「图 N：标题」+ 1-2 句文字说明。
8. **案例代码**：使用 markdown fenced code block + 语言标签，可复制即运行。

### 假设
1. 用户希望文档保存到 `/workspace/ReadCode/`（用户原话「最后把文件保存在ReadCode文件夹中」）。
2. 用户希望文档深度覆盖「代码结构、设计理念、原理、实现细节」四层（用户原话）。
3. 用户希望实验篇结合论文 arXiv:2606.18394（README.md:9 已链接）。
4. 用户允许文档引用 `assets/` 下已有的 PNG/GIF（README.md 已用）。
5. `tests/` 目录在此 snapshot 不存在（CI yml 引用但实际未提交），文档中提及测试约定但不依赖具体测试文件路径。

---

## 验证步骤 (Verification Steps)

执行阶段完成后，按下列步骤验证：

1. **结构验证**：
   - `ls /workspace/ReadCode/` 应见 9 个文件
   - 每个文件首段为「总」（总览），末段为「总」（回扣），中段为「分」
2. **配图验证**：
   - 每篇至少 3 张图（Mermaid 块 / ASCII 块 / `![]()` 引用之一）
   - 每张图配「图 N：标题」+ 文字说明
3. **代码引用验证**：
   - 所有 `file:///` 链接可点击
   - 行号锚点格式 `#L123` 或 `#L123-145`
4. **实验篇验证**（重点）：
   - `05_基准与实验_论文复现.md` 至少 7 张流程图
   - 至少 7 个实验各含：流程图 + 运行命令 + 期望输出
   - 论文指标表 + 复现矩阵 + 残差分析表齐全
5. **使用指南验证**：
   - `06_使用指南_案例集.md` 至少 5 个可运行案例 + 3 个进阶案例
   - 选型决策树 Mermaid 图
6. **总—分—总验证**：
   - `00_总览` 与 `07_总结` 首尾呼应 7 条设计哲学
   - 中间 5 篇「分」各聚焦一个子系统
7. **markdown 渲染验证**：
   - Mermaid 块语法正确（用 ```mermaid 围栏）
   - 代码块带语言标签
   - 表格对齐
8. **行号引用抽检**：随机抽 10 个 `file:line` 引用，对照源文件确认行号准确
