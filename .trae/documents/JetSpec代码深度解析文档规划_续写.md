# JetSpec 代码深度解析文档规划 · 续写（04–07 + 验证）

> 本规划承接已完成的 5 个文件（README + 00–03），聚焦剩余 4 篇文档的撰写与最终验证。规划严格遵循用户已批准的"总—分—总"写作风格、每篇配图、关注实验、结合论文的要求。

---

## 一、当前状态分析

### 1.1 已完成文件（5 / 9）

| 文件 | 篇章定位 | 内容覆盖 |
|---|---|---|
| `ReadCode/README.md` | 索引 | 阅读路径导航 + Mermaid 关系图 |
| `ReadCode/00_总览_项目与设计哲学.md` | 总 | 项目定位、3 层架构、N0→N3 时间线、7 条设计哲学 |
| `ReadCode/01_核心架构_HF参考实现.md` | 分 | `jetspec/core/` 全部 5 文件 |
| `ReadCode/02_推理引擎_优化底座.md` | 分 | `jetspec/inference_engine/` 全部 10 文件 |
| `ReadCode/03_树算法_构造与接受.md` | 分 | `jetspec/tree/` 全部子包 |

### 1.2 待完成文件（4 篇 + 验证）

| 文件 | 篇章定位 | 优先级 | 核心源文件 |
|---|---|---|---|
| `04_模型与草稿器.md` | 分 | 中 | `jetspec/models/{qwen3,draft_head,moe_fused}.py`、`jetspec/draft.py`、`jetspec/draft_head_adapter.py` |
| `05_基准与实验_论文复现.md` | 分（★重点） | 高 | `bench/reference/*`、`bench/engine/tps_walltime.py`、`bench/profiling/*` |
| `06_使用指南_案例集.md` | 分 | 中 | `examples/{basic,engine,tree}/*` |
| `07_总结_设计哲学与展望.md` | 总（回扣） | 高 | 综合前 6 篇 + ROADMAP |
| 验证 9 文件结构与配图 | — | 必做 | — |

### 1.3 关键事实已通过源码确认

- **7.55× 来源**：`bench/profiling/compare_engine_with_vllm_integration.py:53` 的 `FORK = dict(decode_cuda_speedup=7.546, ...)`，即 vLLM DFlash fork 在 gsm8k（tp1、bs1、Qwen3-8B、budget 255、width 7、epoch6 distill head、bf16）下的 verify-only `decode_cuda_speedup`。JetSpec 同口径达到 7.31×（cudagraph）/ 6.27×（compiled）。
- **三套 metric 口径差异**（易混淆点，05 文档须明确区分）：
  - `benchmark.py` `speedup`：decode-only 墙钟，含 drafter。
  - `tps_walltime.py` `speedup`：端到端墙钟 `SUM(tok)/MAX(time)`，含 host 开销。
  - `compare_engine_with_vllm_integration.py` `decode_cuda_speedup`：verify-only GPU self-time，**drafter 排除**。
- **两套 depth-rank profile 口径**（均被 `depth_rank_histogram` 消费）：
  - `collect_depth_rank_stats.py`：`P(target pick at depth-d parent == drafter rank-r)`，分母 `totals[d]`，纯 HF 侧。
  - `depth_rank_profile.py`：`P(node accepted | rank-r node existed at depth d+1)`，分母 `presence[d][r]`，引擎侧 + skip 率守护（>5% 报错）。
- **`examples/tree/jetspec_tree_algo_sweep.py` 当前 bug**：`ALGO_KWARGS` 字典缺少 `depth_rank_histogram` 项，而第 93–96 行有显式校验 `missing = [a for a in algos if a not in ALGO_KWARGS]; if missing: raise SystemExit(...)`。运行会立即 `SystemExit("no sweep knobs configured for: ['depth_rank_histogram']")`。06 文档须提示读者补齐 `"depth_rank_histogram": {}`。
- **示例均未使用 argparse**：B1/B5 用 `sys.argv` 位置参数，A1/A2 用环境变量。文档须如实呈现。
- **chat template 不可省**：`tree_generate` 与 `algo_sweep` 强调 draft head 在 chat 格式分布上训练，必须 `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`，否则 accept-len 减半。

---

## 二、文档 04：`04_模型与草稿器.md`（分篇）

### 2.1 定位

覆盖 `jetspec/models/`（目标加载 + DFlash draft head + MoE 融合）与 `jetspec/draft.py`（4 个测试 stub）+ `jetspec/draft_head_adapter.py`（3 层真实 drafter）。这是"草稿从哪来"的完整答案。

### 2.2 总—分—总结构

**总**：DFlash 范式一句话——draft head 子类化 `Qwen3PreTrainedModel`、共享 target 的 `embed_tokens` + `lm_head`、条件化于 `target_hidden`（抽取自 target 选定层）。Mermaid 架构图展示 target ↔ draft head 的权重共享与隐状态抽取关系。

**分**（按文件）：

1. **`models/qwen3.py`：目标加载器**
   - `resolve_attn_implementation(attn_implementation)`：`auto` → 优先 flash-attn，缺失则 SDPA；显式 `flash_attention_2` 缺包则 `RuntimeError`（保证基准不静默变更）。
   - `load_target(model_name_or_path, device, dtype, attn_implementation, torch_compile)`：`AutoModelForCausalLM.from_pretrained` → `.to(device).eval()`；`torch_compile=True` 时抬高 Dynamo `recompile_limit`/`cache_size_limit`/`accumulated_recompile_limit` 到 512/512/2048，`dynamic=True`。
   - 配图：目标加载流程图（Mermaid flowchart）。

2. **`models/draft_head.py`：DFlash draft head 核心**（最大子节）
   - `build_target_layer_ids(num_target_layers, num_draft_layers)`：单层取中点 `num_target_layers//2`；多层在 `[1, num_target_layers-3]` 等距分布。
   - `extract_context_feature(hidden_states, layer_ids)`：`offset=1`（HF 返回 embedding 在 index 0），按 `layer_id+1` 抽取并 `cat(dim=-1)` → `(B, T, len(layer_ids)*H)`。
   - `Qwen3DFlashAttention`：cross-conditioning 注意力——`k_ctx/v_ctx` 来自 `target_hidden`，`k_noise/v_noise` 来自 `noise_embedding`，`cat([k_ctx, k_noise], dim=1)`。**KV-cache layer_idx fix**（lines 170-182）：`get_seq_length(self.layer_idx)` 而非默认 `layer_idx=0`，否则 layer 1..N 首轮读到 layer 0 post-update 长度，mask 退化为全零（非因果），与训练分布不符。
   - `_build_dflash_causal_attention_mask`：`query_positions = cached_kv_len + ctx_len + arange(q_len)`，`can_attend = key_positions <= query_positions`，block-causal 形态。
   - `Qwen3DFlashDecoderLayer`：标准 pre-norm 残差，`self_attn` 用 DFlash 版。
   - `HiddenDimAdapter`：单共享线性投影 `in_dim → out_dim`，所有 L 个 target-layer slice 共享同一权重（非 L 个独立 linear）；**random-init，仅 Path A smoke**，warn 提示 acceptance 数字会是垃圾。
   - `DFlashDraftModel`：`fc = Linear(len(target_layer_ids)*H, H)`，`hidden_norm = RMSNorm`；`forward(position_ids, noise_embedding, target_hidden, ...)` → `target_hidden = hidden_norm(fc(hidden_dim_adapter(target_hidden)))` → 逐层 DFlash decoder → `norm` → hidden（caller 应用 target `lm_head`）。
   - `resolve_causal_head(head_type)`：`auto/bidirectional/causal` 三态。
   - `load_draft_head(repo_or_path, ...)`：支持 `'repo::subfolder'` 多 cell sweep 形式 → HF `subfolder=`。
   - 配图：DFlash forward 序列图（Mermaid sequenceDiagram，target prefill → extract target_hidden → draft head forward → lm_head）、block-causal mask ASCII 示意、类继承图（`Qwen3PreTrainedModel ← DFlashDraftModel`，组合 `Qwen3DFlashDecoderLayer`/`HiddenDimAdapter`/`Qwen3RMSNorm`/`Qwen3RotaryEmbedding`）。

3. **`models/moe_fused.py`：Qwen3-MoE grouped GEMM 融合**
   - `patch_qwen3_moe_with_grouped_mm(model, free_original_experts=True) -> int`：dense Qwen3 返回 0；MoE 模型栈叠 `gate_proj/up_proj/down_proj` 权重为 `_w_gate_up`/`_w_down` buffer，`module.forward = _fused_forward`。
   - `_fused_forward`：`torch._grouped_mm(sorted_x, _w_gate_up, offs=offsets)` 替代逐 expert 循环；`sort_perm = expanded_idx.argsort()` 重排，`unsort_perm = argsort(sort_perm)` 还原。
   - 缺 `torch._grouped_mm` 时 `RuntimeError`（保证 `--fused-moe` 配置错误可见）。
   - 配图：MoE expert 循环 vs grouped GEMM 对比图（ASCII/flowchart）。

4. **`draft.py`：4 个测试 stub + 2 个 ABC**
   - `Drafter` ABC：`propose(context_ids, k, target_hidden=None) -> (k,)`。
   - `RepeatDrafter`：重复最后 token k 次（验证 verify/accept/rollback 管道，accept 通常低）。
   - `TargetEchoDrafter`：跑 target 自身 greedy（无真实加速，但每 draft 全接受，验证 accept==k 路径 + 损失lessness）。
   - `TreeDrafter` ABC：`propose_logits(context_ids, depth, target_hidden=None) -> (1, depth, V)`。
   - `RandomTreeDrafter`：随机 logits → 随机树，无损。
   - `TargetEchoTreeDrafter`：per-depth logits = target 自身 greedy，accum_logp top-1 路径即 greedy 链 → verify 全接受（验证多节点接受路径）。
   - 设计哲学：任何 drafter（含平凡 stub）都无损，所以链/树管道可在真实 head checkpoint 存在前验证。
   - 配图：4 stub 的 accept 长度预期表 + 用途矩阵。

5. **`draft_head_adapter.py`：3 层真实 drafter**
   - `_DraftHeadForward`：共享 head-forward 助手。`block_output_ids = [anchor, mask_id*(block-1)]`，`noise_embedding = target.model.embed_tokens(block_output_ids)`。`_forward_head(context_ids, target_hidden, depth, fill_tokens=None)`：维护 `DynamicCache`，`target_hidden_step = target_hidden[:, cached_len:, :]`（只喂未缓存后缀），`position_ids = arange(cached_len, ctx_len+block_size)`，head forward 后 `cache.crop(ctx_len)`。**draft_slice gated on draft_shift**：`False` → `slice(-block_size+1, None)`（in-place），`True` → `slice(0, block_size-1)`（shift，I-DLM 约定，不可硬编码）。
   - `DraftHeadDrafter(Drafter)`：chain，`propose` 调 `_forward_head` 后 `argmax`。
   - `DraftHeadTreeDrafter(TreeDrafter)`：tree，`propose_logits` 返回 raw `(1, depth, V)`；`propose_logits_conditioned` 用 `fill_tokens=path_tokens`（path-conditioning 探针用）。
   - `_DRAFT_HEAD_CTX_BUCKETS = (512,1024,2048,4096,8192,16384,32768)`：上下文容量分桶。
   - `CompiledDraftHead`：桶化 `torch.compile` 包装。`pad_target_hidden` 补零到桶容量；`_position_ids` 真实 ctx 位置 + pad 位置（用 `max(real_ctx_len-1,0)` 占位）+ block 位置；`_attention_mask` 4D `(1,1,block_size,capacity+block_size)`，pad 区填 `finfo.min`，block 内 block-causal。`_forward_fixed` 用 `past_key_values=None, use_cache=False, is_causal=False`（mask 已显式构造）。`_call_for_capacity(capacity)`：per-bucket 编译缓存 `torch.compile(fullgraph=True, dynamic=False)`。
   - `GraphedDraftHead`：CUDA graph replay 包装。per-bucket 持久 buffer（`noise_embedding/target_hidden/position_ids/attention_mask`），`_stage_inputs` copy-in，`_capture_bucket` 跑两次预热后 `torch.cuda.CUDAGraph()` capture（首次 capture 后 `self._pool = graph.pool()` 供后续 bucket 共享 pool），`replay()` 重放。**生产 headline 配置**。
   - 配图：3 层 drafter 性能阶梯图（Mermaid flowchart：eager → compiled → graphed，标注 bs=1 下 graphed ≈ 2× eager）、CompiledDraftHead 桶化 + mask 构造示意（ASCII）。

**总**：从 stub（管道验证）→ 真实 head（checkpoint-gated）→ compiled（桶化稳定形状）→ graphed（CUDA graph replay）的性能演进链；DFlash 范式的核心是"权重共享 + 隐状态条件化 + block-causal 一致性"。

### 2.3 配图清单（≥6 图）

1. Mermaid 架构图：target ↔ draft head 权重共享 + target_hidden 抽取
2. Mermaid sequenceDiagram：DFlash forward 完整流程
3. ASCII：block-causal attention mask 形态
4. Mermaid classDiagram：DFlashDraftModel 组合关系
5. Mermaid flowchart：3 层 drafter 性能阶梯
6. ASCII：CompiledDraftHead 桶化 + 4D mask 构造

---

## 三、文档 05：`05_基准与实验_论文复现.md`（★重点分篇）

### 3.1 定位

用户明确要求"关注实验，这个要详细，要单独一节。如果有相关论文要结合相关论文，把实验过程输出来，配上流程并加上文字说明"。本篇是整部文档的实验核心，结合论文 arXiv:2606.18394（JetSpec），复现 7 组实验，每组配流程图 + 文字说明 + 残差分析。

### 3.2 总—分—总结构

**总**：`bench/` 三层脚手架定位——`reference/`（与参考实现逐行对齐）+ `engine/`（JetSpec 引擎墙钟）+ `profiling/`（离线 profile + 诊断探针 + 与 vLLM fork 核对比）。全局约定：目标 `Qwen/Qwen3-8B`、dtype bf16、gsm8k chat 模板 `enable_thinking=False`、draft head `JetSpec/jetspec-qwen3-8b`（epoch6 causal distill）。配图：`bench/` 三层架构 Mermaid 图 + 论文实验矩阵速查表。

**分**（7 组实验，每组 = 流程图 + 文字说明 + 命令 + 预期输出 + 论文对应）：

#### 实验 1：AR-greedy 基线 + Tree spec 多算法对比（`bench/reference/benchmark.py`）
- **流程图**：Mermaid flowchart——参数解析 → 分布式初始化 → 加载 target + draft head → GPU 时钟预热 → warmup rounds → AR-greedy 基线（`_direct_target_ar_decode`）→ 可选 DFlash 基线 → 各 algo `generate_tree` → 汇总表 + JSONL。
- **文字说明**：`_timed_samples` 串行逐 prompt，每条 `cuda.synchronize()` 后 `perf_counter`；多卡 `all_reduce SUM` per-sample 延迟。metric 定义逐项解释：`accept_len`/`d0..d3`/`tree`/`ar_tps`/`spec_tps`/`speedup`/`e2e_speedup`。
- **命令**：`torchrun --nproc-per-node=1 bench/reference/benchmark.py --model Qwen/Qwen3-8B --draft-head JetSpec/jetspec-qwen3-8b --width 7 --depth 16 --budget 255 --max-new 256 --dataset gsm8k --tree-attn-implementation triton`
- **预期输出**：stdout 表 `algorithm accept_len d0 d1 d2 d3 tree decode_tps e2e_tps speedup e2e_spdup`；JSONL `bench/outputs/<ts>_<model>/{ar,dflash,<algo>}.jsonl`。
- **论文对应**：V0 `accum_logp` = 论文 §3 独立 marginal 累积 logprob 树；`top2gap_fanout`/`class_histogram`/`task_router`/`reasoning_router` = 论文 §3 不确定性/语义感知变体。

#### 实验 2：DFlash 线性块基线（`bench/reference/dflash_baseline.py` + `benchmark.py --include-dflash-baseline`）
- **流程图**：Mermaid flowchart——prefill 取首 token + target_hidden → 主循环：drafter `propose_logits(k=block_size-1)` → argmax drafts → target 单次 forward 验证 → 逐位比较累计 acc → correction = greedy[acc] → KV cache crop → target_hidden 追加 → 写入 drafts[:acc]+correction。
- **文字说明**：`temperature=0.0` only；`acceptance_lengths` 每轮记 `acc+1`（含 correction，与参考定义一致）；KV cache 优先 `cache.crop(keep_len)` 否则手动截 `layer.keys/values`。
- **命令**：`benchmark.py --include-dflash-baseline`。
- **预期输出**：`DFlash blocksize=N: decode=X.X tok/s/gpu e2e=Y.Y tok/s/gpu (Z tok, accept_len=A.AA, speedup=S.SS e2e_speedup=T.TT)`。
- **论文对应**：DFlash 线性 speculative 基线（非树参照）。

#### 实验 3：HF FA2 纯 decode 上限核对（`bench/reference/hf_fa2_decode_baseline.py`）
- **流程图**：Mermaid flowchart——强制 CUDA + flash_attn 检查 → `AutoModelForCausalLM.from_pretrained(attn_implementation="flash_attention_2")` → 可选 `torch.compile(dynamic=True)` → `generate_one`：DynamicCache prefill（`logits_to_keep=1`）→ 逐 token greedy decode → prefill/decode 分段计时。
- **文字说明**：刻意绕过 JetSpec 任何 wrapper，独立核对 AR decode TPS 上限；`ignore_eos` 时跳过 per-token `.item()` 同步，生成恰好 `max_new` 个 token。
- **命令**：`python bench/reference/hf_fa2_decode_baseline.py --model Qwen/Qwen3-8B --max-new 256 --dtype bfloat16 --ignore-eos`。
- **预期输出**：`prompt_tokens=... output_tokens=... prefill_ms=... decode_ms=... decode_tps=... tok/s` + 解码文本。
- **论文对应**：AR greedy 1× 基线硬件上限核对（独立于 JetSpec `_direct_target_ar_decode`）。

#### 实验 4：JetSpec 引擎端到端墙钟吞吐（`bench/engine/tps_walltime.py`）★生产配置
- **流程图**：Mermaid flowchart——读 `JETSPEC_BACKEND`（默认 `triton_paged_tree_cudagraph`）→ 构建 `JetSpecEngine` + `load_draft_head` → `_build_drafter(drafter=graphed)` → 加载 prompt bank 分片 → 可选 `--session`（`session_prompt_capacity = ((max_len+255)//256)*256`）→ warmup（`--warm-all` 预捕获所有 ctx bucket）→ AR leg `_walltime(eng.generate)` → tree leg `_walltime(eng.generate_tree)` → 汇总。
- **文字说明**：`_walltime` 用 `time.perf_counter` 含 host/Python 开销；多卡 `SUM(tok)/MAX(time)`；`_build_drafter` 三档：`eager`=`DraftHeadTreeDrafter`、`compiled`=`CompiledDraftHead`、`graphed`=`GraphedDraftHead`（生产 headline，bs=1 下约 2× eager）。
- **命令（生产）**：`JETSPEC_FUSE_GEMMS=1 JETSPEC_BACKEND=triton_paged_tree_cudagraph_nogather python bench/engine/tps_walltime.py --samples 64 --max-tokens 2048 --tree-depth 15 --budget 127 --session --prompt-set gsm8k --drafter graphed`
- **预期输出**：`AR : N tok T.TTTs -> X.X tok/s (1x baseline)` / `tree : M tok S.SSSs -> Y.Y tok/s accept_len=A.AA` / `WALL-CLOCK spec speedup = Z.ZZx`。
- **论文对应**：论文"端到端墙钟吞吐"实验（README Results 表）。

#### 实验 5：N3 verify-only 核对比 — 7.55× 来源（`bench/profiling/compare_engine_with_vllm_integration.py`）★
- **流程图**（详细）：Mermaid flowchart——构建 `JetSpecEngine(backend=triton_paged_tree_compiled)` → 加载 gsm8k fork-exact 格式 → **verify-only event split 装配**：`drafter.propose_logits = draft.wrap(...)`（drafter 计入 draft timer，排除出 speedup）；对 compiled/cudagraph 后端 `eng.runner.forward = prefill.wrap(...)` + `CompiledVerifyStack.__call__ = verify.wrap(...)`；对 cudagraph 额外 patch `GraphedVerify.replay` 为 `_timed_replay`（capture 轮计入 `capture` timer，不计入 `verify`）→ warmup（与计时相同 sp，确保 `reserve_capacity` 一致）→ AR leg → tree leg → `speedup = ar_per_tok / tree_per_tok`。
- **文字说明**：`FORK = dict(decode_cuda_speedup=7.546, ...)` 是 fork `gains_report.txt`/`metrics_summary.txt` 数字；`tree_per_tok = tree_per_round / accept_len`（**刻意不除以全部 rounds**，因为 cudagraph capture 轮路由到 capture timer，`verify.n` 才是 `verify.ms` 一致分母）。匹配条件清单：prompt_set/format/fmt、target=Qwen3-8B、dtype=bf16、block_size=16、width=7、budget=255、tree_draft=accum_logp、head=epoch6 causal distill、bs=1、samples=4、~208 tok/sample。
- **命令**：`python bench/profiling/compare_engine_with_vllm_integration.py --samples 4 --max-tokens 210 --tree-width 7 --budget 255 --algo accum_logp`
- **预期输出**：`AR : verify_gpu=X.XXXs ntok=N verify/tok=Y.YYms` / `tree : verify_gpu=... ntok=... rounds=... verify_rounds=... verify/round=... verify/tok=...ms` / `drafter_gpu=... (...% of draft+verify, EXCLUDED)` / `accept_len=... tree-N: min/mean/max=...` / `RESULT JetSpec verify-only decode_cuda_speedup = X.XXx [fork=7.55x]`。
- **论文对应**：论文 N3 里程碑 verify-only 引擎核对比。**残差分析**：JetSpec 7.31×（cudagraph）/ 6.27×（compiled）vs fork 7.55×，gap 来自 `accept_len`（7.155）而非引擎效率。

#### 实验 6：B2 depth-rank 离线 profile（两套口径）
- **6a 纯 HF 侧**（`bench/profiling/collect_depth_rank_stats.py`）：
  - **流程图**：Mermaid flowchart——prefill 取首 token + target_hidden → 主循环：drafter `propose_logits` → 计算 per-depth top-k rank 映射 `rank_of[d]={token:r}` → `accum_logp.build(tree)` → 构造验证序列 + ancestor mask → `runner.forward` 得 target_logits → `posterior = target_logits.argmax(-1)` → 对每节点 `totals[d]+=1`，若 `posterior[i]` 在 `rank_of[d]` 则 `counts[d][r]+=1` → `tree_accept` 得 accepted_path + correction → 更新 target_hidden + committed。
  - **文字说明**：profile 定义 `P(target pick at depth-d parent == drafter rank-r)`，分母 `totals[d]`。
  - **命令**：`python bench/profiling/collect_depth_rank_stats.py --dataset gsm8k --samples 20 --width 7 --budget 255 --max-new 256 --out profile_hf.json`
- **6b 引擎侧**（`bench/profiling/depth_rank_profile.py`）：
  - **流程图**：Mermaid flowchart——`DraftRoundTreeRecorder` 包 drafter 跑 `eng.generate_tree` → `accumulate_generation_profile` 后处理：每轮 `rebuild_recorded_tree`（`accum_logp.build`）→ `accepted_path_from_committed_tokens`（从 committed draft token 还原 root-inclusive 接受节点 id 路径）→ `accumulate_round_profile`：对每节点 `node_idx>=1`，`presence[row][rank]+=1`，若在 `accepted_path[1:]` 则 `accepted[row][rank]+=1` → `fail_if_skip_rate_too_high`（>5% 报错）→ `build_profile_table`。
  - **文字说明**：profile 定义 `P(node accepted | rank-r node existed at depth d+1)`，分母 `presence[d][r]`；不改引擎、可复用生产 cudagraph 后端；skip 率守护。
  - **命令**：`python bench/profiling/depth_rank_profile.py --prompt-set gsm8k --samples 64 --max-tokens 256 --tree-width 7 --budget 255 --session --out profile_engine.json`
- **预期输出**：两套均输出 `{"depth_rank_accept": [[...]], "meta": {...}}` JSON；stdout 打印 `d<depth>: p0 p1 ... pK` 每行。
- **论文对应**：B2 `depth_rank_histogram` 的离线 profile 阶段；`depth_rank_histogram.py` cap 规则 `b_per_depth[d] = #{r : depth_rank_accept[d][r] >= tau}`（默认 `tau=0.02`）消费此表。

#### 实验 7：P3 path-conditioning 可行性探针（`bench/profiling/compare_conditioned_draft_logits.py`）
- **流程图**：Mermaid flowchart——`ReseedRoundRecorder` 包 drafter 跑 `eng.generate_tree` 捕获每轮 `{root_token, draft_logits, context_ids, target_hidden}`（marginal 状态）→ `reconstruct_rounds`：用 `rebuild_recorded_tree` + `accepted_path_from_committed_tokens` 还原接受路径与 correction token → 对每个可重建轮：取 marginal `draft_logits[0]` 第 `accepted_length` 行；`conditioned_logits(fwd, context_ids, path_tokens=accepted_tokens, target_hidden)` 跑一次 conditioned head forward 取同深度行 → `score_round_logits` 计算 cond/marg 的 rank 与 top-7 命中 → `summarise_scores` 按 `shallow(L<=4)/mid(5<=L<=9)/deep(L>=10)` bucket 汇总 → `top7_lift>=0.15` 判 `P3_BUILD` 否则 `P3_KILL`。
- **文字说明**：`conditioned_logits` 构造 `[anchor, accepted_path, mask_fill...]`（长度 block_size，不足用 mask_token_id 填），correction 永不喂入；`path_conditional_refresh.py` docstring 明确"raw path-conditioning 不敌 accum_logp，其价值在于与 top2gap_fanout 组合"——本探针的 `top7_lift` 量化该组合潜力。
- **命令**：`python bench/profiling/compare_conditioned_draft_logits.py --rounds 50 --samples 4 --max-tokens 1024 --budget 127 --tree-width 7 --prompt-set gsm8k`
- **预期输出**：`rounds scored: N` / `overall: cond_top1=... marg_top1=... cond_top7=... marg_top7=...` / 按 bucket / `P3_VERDICT: P3_BUILD|P3_KILL (cond_top7 - marg_top7 = X.XXX)`。
- **论文对应**：设计 id A6/P3（`path_conditional_refresh`，PLANNED 占位）的前置可行性实验。

#### 附加诊断实验：acceptance/tree shape 指纹（`bench/profiling/collect_tree_diagnostics.py`）
- 简述：`summarize_tree_diag` 计算 `acceptance_length_histogram`（`accepted_draft_len = accept_len - 1`）/ `per_depth_acceptance_rate`（`accept_len-1 > depth` 的比例）/ `avg_tree_nodes_per_depth`；`format_metrics_report` 输出 fork 风格 `key=value` 块便于 diff；支持 `--extend-budget`/`--extend-gap`（P1 extension chain）。
- 配图：acceptance length histogram 示意 + per-depth acceptance rate 曲线示意。

**总**（回扣）：
- **7.55× 数字溯源链**：`compare_engine_with_vllm_integration.py:53` `FORK["decode_cuda_speedup"]=7.546` ← fork `gains_report.txt`/`metrics_summary.txt`（gsm8k, tp1, bs1, Qwen3-8B, budget 255, width 7, epoch6 distill head, bf16）→ `DESIGN.md`/`inference_engine/README.md` 记录 JetSpec 7.31×（cudagraph）/ 6.27×（compiled）。
- **三套 metric 口径差异表**（必出）：`benchmark.py speedup`（decode-only 墙钟，含 drafter）vs `tps_walltime.py speedup`（端到端墙钟 `SUM(tok)/MAX(time)`，含 host）vs `compare_engine_with_vllm_integration.py decode_cuda_speedup`（verify-only GPU self-time，drafter 排除）。
- **两套 profile 口径差异表**（必出）：`collect_depth_rank_stats.py`（`P(target pick == rank-r)`，分母 `totals`，纯 HF）vs `depth_rank_profile.py`（`P(accepted | rank-r existed)`，分母 `presence`，引擎 + skip 守护）。
- **残差分析**：7.31× vs 7.55× 的 0.24× gap 归因于 `accept_len`（7.155）而非引擎效率——JetSpec Triton paged tree-attn 已与 fork FLASH_ATTN flash-varlen 同档。
- **论文实验矩阵速查表**（必出）：论文概念/设计 id → bench 文件 → 输出表/数字。

### 3.3 配图清单（≥9 图）

1. Mermaid：`bench/` 三层架构 + 论文实验矩阵
2. Mermaid flowchart：实验 1 benchmark.py 主流程
3. Mermaid flowchart：实验 2 DFlash 线性块主循环
4. Mermaid flowchart：实验 3 HF FA2 decode 流程
5. Mermaid flowchart：实验 4 tps_walltime.py 生产配置流程
6. Mermaid flowchart（详细）：实验 5 verify-only event split 装配
7. Mermaid flowchart：实验 6a 纯 HF 侧 profile
8. Mermaid flowchart：实验 6b 引擎侧 profile
9. Mermaid flowchart：实验 7 P3 path-conditioning 探针
10. ASCII：acceptance length histogram + per-depth acceptance rate 示意
11. 表格：7.55× 数字溯源链
12. 表格：三套 metric 口径差异
13. 表格：两套 profile 口径差异
14. 表格：论文实验矩阵速查

---

## 四、文档 06：`06_使用指南_案例集.md`（分篇）

### 4.1 定位

用户要求"把使用指南加上，也有相关案例"。基于 4 个实际示例文件 + 包内可调用 API，构造 5 基础 + 3 进阶案例导航，附决策树与跨案例对照表。

### 4.2 总—分—总结构

**总**：JetSpec 的两套入口（`jetspec.core.llm.LLM` HF 参考实现 vs `jetspec.inference_engine.JetSpecEngine` 自研分页引擎）+ 两套生成模式（AR `generate`/`generate_batch` vs 投机 `generate_chain`/`generate_tree`/`generate_tree_batch`）+ 6 个已注册 tree 算法。Mermaid 决策树：根据"是否要加速 / 是否有 draft head / 是否要多序列 / 是否要最高吞吐"选择路径。

**分**（8 案例，每案例 = 文件锚点 + 命令 + 代码片段 + 环境变量 + 预期输出 + 进阶路径 + 读者角色）：

#### 基础案例 B1：最简离线贪心生成（`examples/basic/simple_generate.py`）
- 入口：`LLM(model)` + `llm.generate(prompt, SamplingParams(0.0, 64))`。
- 参数：`sys.argv[1]`（默认 `Qwen/Qwen3-8B`）。
- 命令：`python examples/basic/simple_generate.py Qwen/Qwen3-8B`
- 读者：初学者（冒烟测试）。

#### 基础案例 B2：多 drafter 抽象与 stub 对照（API 锚点，无示例文件，文档补写）
- 入口：`from jetspec import RepeatDrafter, TargetEchoDrafter` + `LLM.generate_chain`。
- 用途：验证 verify/accept/rollback 管道 + 损失lessness（TargetEcho 全接受）。
- 读者：初学者→工程师。

#### 基础案例 B3：链式（线性）投机解码（API 锚点 `LLM.generate_chain`，文档补写）
- 入口：`llm.generate_chain(prompt, drafter, k=block_size-1, target_layer_ids=..., sampling_params=...)`。
- 读者：工程师。

#### 基础案例 B4：Tree 投机解码（无训练头 stub）（API 锚点 `RandomTreeDrafter`/`TargetEchoTreeDrafter` + `LLM.generate_tree`，文档补写）
- 入口：`RandomTreeDrafter(vocab_size)` + `llm.generate_tree(prompt, tree_drafter, block_size, tree_width, budget, algo="accum_logp", ...)`。
- 用途：验证 tree verify 路径（无 checkpoint 依赖）。
- 读者：工程师。

#### 基础案例 B5：引擎后端 A/B 吞吐（`examples/engine/jetspec_engine_generate.py`）
- 入口：`JetSpecEngine(model, attn_backend="sdpa"|"triton_paged_tree")` + `engine.generate_batch(prompts, sp)`。
- 参数：环境变量 `JETSPEC_TEST_MODEL`（默认 `Qwen/Qwen3-8B`）。
- 命令：`JETSPEC_TEST_MODEL=Qwen/Qwen3-8B python examples/engine/jetspec_engine_generate.py`
- 输出：`sdpa : X tok/s` / `triton_paged_tree: Y tok/s` / `speedup (kernel / sdpa): N.NNNx`。
- 读者：工程师（N3 吞吐 A/B）。

#### 进阶案例 A1：训练头 Tree 端到端（编译内核）（`examples/tree/jetspec_tree_generate.py`）
- 入口：`JetSpecEngine(MODEL, attn_backend="triton_paged_tree_compiled")` + `load_draft_head(DRAFT_HEAD)` + `DraftHeadTreeDrafter(...)` + `engine.generate_tree(prompt, drafter, block_size=head.block_size, tree_width=7, budget=63, algo="accum_logp", target_layer_ids=head.target_layer_ids, sampling_params=SamplingParams(0.0, 64))`。
- 参数：`sys.argv[1]`（默认 `Qwen/Qwen3-8B`）、`sys.argv[2]`（默认 `JetSpec/jetspec-qwen3-8b`）。
- **关键**：`engine.tokenizer.apply_chat_template(..., enable_thinking=False)`（head 在 chat 格式训练，否则 accept-len 减半）。
- 命令：`python examples/tree/jetspec_tree_generate.py Qwen/Qwen3-8B JetSpec/jetspec-qwen3-8b`
- 输出：生成文本 + `tokens-per-forward: X.XX`。
- 读者：研究者/高级工程师。

#### 进阶案例 A2：Tree 算法 × 预算 sweep + 无损性量化（`examples/tree/jetspec_tree_algo_sweep.py`）
- 入口：`LLM(MODEL)`（注意用 core 而非 engine，隔离算法贡献）+ `DraftHeadTreeDrafter(...)` + `sorted(list_algorithms())` + 双层循环 `algo × budget` 调 `llm.generate_tree(..., algo_kwargs=ALGO_KWARGS[algo], ...)`，记录 `tpf` 与 `_exact_prefix(ref, out["token_ids"])`。
- 参数：环境变量 `JETSPEC_DRAFT_HEAD`（必填）、`JETSPEC_SWEEP_BUDGETS`（默认 `15,63,127`）、`JETSPEC_SWEEP_WIDTH`（默认 7）、`JETSPEC_SWEEP_MAXNEW`（默认 128）。
- **⚠️ 当前 bug 提示**：`ALGO_KWARGS` 缺 `depth_rank_histogram`，运行会 `SystemExit("no sweep knobs configured for: ['depth_rank_histogram']")`。文档须提示读者补 `"depth_rank_histogram": {}`。
- 命令：`CUDA_VISIBLE_DEVICES=0 JETSPEC_TEST_MODEL=Qwen/Qwen3-8B JETSPEC_DRAFT_HEAD="JetSpec/jetspec-qwen3-8b" python examples/tree/jetspec_tree_algo_sweep.py`
- 输出：`algorithm × B=budget` 表，每格 `tpf (pN)`。
- 读者：研究者。

#### 进阶案例 A3：多序列 Tree 批处理 / CUDA Graph 后端（API 锚点 `JetSpecEngine.generate_tree_batch` + `triton_paged_tree_cudagraph`，文档补写）
- 入口：`JetSpecEngine(MODEL, attn_backend="triton_paged_tree_cudagraph")` + `engine.generate_tree_batch(prompts, drafter, ...)`。
- 读者：高级工程师。

**总**（回扣）：
- **跨案例对照表**（必出）：维度（入口类/底座/调用方法/drafter/参数机制/chat template/核心指标/无损性/读者）× 4 实际案例。
- **后端选择决策树**（必出 Mermaid）：`是否要 tree?` → 否 → `是否多序列?` → 否 `LLM.generate` / 是 `JetSpecEngine.generate_batch`；是 → `是否有 draft head?` → 否 stub（`RandomTreeDrafter`）+ `LLM.generate_tree` / 是 → `是否要最高吞吐?` → 否 `triton_paged_tree_compiled` + `generate_tree` / 是 `triton_paged_tree_cudagraph[_nogather]` + `generate_tree[_batch]`。
- **8 条关键提示**（必出）：chat template 不可省 / `block_size == tree_depth + 1` / `target_layer_ids` 来自 head / 后端选择 / `algo_sweep` bug / `LLM` vs `JetSpecEngine` 的 `generate_tree` 都存在 / `SamplingParams` 极简 / 顶层 `jetspec` PEP 562 懒加载。

### 4.3 配图清单（≥5 图）

1. Mermaid flowchart：两套入口 × 两套模式决策树
2. Mermaid sequenceDiagram：B1 最简生成流程
3. Mermaid sequenceDiagram：A1 训练头 tree 端到端流程
4. Mermaid flowchart：后端选择决策树
5. 表格：跨案例对照表

---

## 五、文档 07：`07_总结_设计哲学与展望.md`（总篇·回扣）

### 5.1 定位

整部文档的"总—分—总"的最后一个"总"。回扣 00 总览，综合 01–06，给出设计哲学证明链、性能诚实评估、路线图与展望。

### 5.2 结构

1. **完整架构链回扣**（Mermaid 全景图）：`models/`（target + draft head）→ `draft.py`/`draft_head_adapter.py`（drafter）→ `core/`（HF 参考）+ `inference_engine/`（优化底座）→ `tree/`（算法层，引擎无关）→ `bench/`（实验）+ `examples/`（使用）。单向依赖 `engine → tree`。

2. **无损性证明链**（必出，串联 01–05）：
   - 构造无损：每轮提交 verify forward 自身的 greedy（`tree_accept` 取最长贪心一致根到叶路径 + correction）。
   - 引擎无关：`engine → tree` 单向依赖，算法层纯 torch/numpy，不导入引擎。
   - 多后端无损链：`_KERNEL_BACKENDS`(5) → `_COMPILED_BACKENDS`(4) → `_CUDAGRAPH_BACKENDS`(2) → `_LOGICAL_KV_BACKENDS`(2)，每层只改吞吐不改接受结果。
   - 实验守护：`tests/inference_engine/test_jetspec_*.py` 引擎与 HF core 的 parity；`examples/tree/jetspec_tree_algo_sweep.py` 的 `_exact_prefix` 量化。
   - bf16 caveat：bf16 SDPA 在精确前缀之后会因归约顺序翻转 argmax，但构造无损；fp32 gate token-identical。

3. **7 条设计哲学综合**（回扣 00，每条配 01–06 的实证）：
   - 引擎无关算法层 / 构造无损 / 单一前向接缝 / 桶化形状稳定 / 单向依赖 / nano-vllm 极简 / stub-first 验证。

4. **性能诚实评估**：
   - 7.31×（cudagraph）vs fork 7.55×，gap 0.24× 归因 `accept_len`（7.155）非引擎效率。
   - 三套 metric 口径再强调（避免读者误读）。
   - Mermaid 柱状对比图（ASCII/Mermaid）。

5. **路线图与展望**（基于 `jetspec/tree/ROADMAP.md`）：
   - 已 shipped 6 算法 + 3 占位（`path_conditional_refresh`/`online_warmup`/`template_bandit`，需 vLLM serving-loop hooks）。
   - 未来：vLLM 集成阶段 / path-conditioning + top2gap 组合 / online profile 反馈。

6. **阅读路径结论**：研究者路径（00→03→05→07）/ 工程师路径（00→02→06→07）/ 用户路径（00→06）/ 全读路径（顺序）。

### 5.3 配图清单（≥4 图）

1. Mermaid 全景图：完整架构链
2. Mermaid flowchart：无损性证明链
3. Mermaid/ASCII：7.31× vs 7.55× 性能对比 + 残差归因
4. Mermaid mindmap：7 条设计哲学 + 实证锚点
5. Mermaid timeline：路线图（shipped → planned → future）

---

## 六、验证步骤（必做）

### 6.1 文件结构验证

```bash
ls -la /workspace/ReadCode/
# 预期：README.md + 00–07 共 9 个 .md 文件
```

预期文件列表：
- `README.md`
- `00_总览_项目与设计哲学.md`
- `01_核心架构_HF参考实现.md`
- `02_推理引擎_优化底座.md`
- `03_树算法_构造与接受.md`
- `04_模型与草稿器.md`
- `05_基准与实验_论文复现.md`
- `06_使用指南_案例集.md`
- `07_总结_设计哲学与展望.md`

### 6.2 配图验证

对每个文件用 Grep 统计 Mermaid 代码块数量，确认每篇 ≥ 配图清单要求：

```bash
# 用 Grep 工具（非 bash grep）统计 ```mermaid 出现次数
```

预期：00 ≥3、01 ≥8、02 ≥9、03 ≥9、04 ≥6、05 ≥9、06 ≥5、07 ≥4。

### 6.3 代码引用验证

确认所有 `file:///` 链接指向真实存在的文件（基于已 LS 的目录结构）。

### 6.4 风格一致性验证

确认每篇开头有"总—分—总"结构说明引用块，结尾有回扣段。

---

## 七、假设与决策

### 7.1 假设

1. `tests/` 目录在本快照不存在（CI yml 引用但未提交）——已在 00 总览假设中记录，05 实验章节引用 CI 时注明"CPU 子集见 CONTRIBUTING.md"。
2. 配图采用 Mermaid + ASCII + 表格（不使用 `text_to_image` URL，因系统约束仅限 web 生成；技术文档配图用 Mermaid 在 GitHub/IDE 均可渲染）。
3. 论文 arXiv:2606.18394 为 JetSpec 论文（基于 README/DESIGN.md 引用）；本快照无论文 PDF，实验复现基于 `bench/` 代码与 `FORK` 常量等可溯源数字。
4. `examples/tree/jetspec_tree_algo_sweep.py` 的 `depth_rank_histogram` 缺失是 bug 而非有意——文档如实呈现并提示修复。

### 7.2 决策

1. **04 在 05 之前**：草稿器是实验的 drafter 来源（`_build_drafter` 三档），逻辑上先讲。
2. **05 作为独立重点章节**：用户明确"要单独一节"，7 组实验各配流程图 + 文字说明，符合"结合论文把实验过程输出来"。
3. **06 包含 4 个 API 锚点补写案例**（B2/B3/B4/A3）：实际示例文件仅 4 个，不足以覆盖 5 基础 + 3 进阶；API 已就绪，文档补写代码片段并标注"无示例文件，API 锚点"。
4. **07 不重复 01–06 细节**：只做综合 + 证明链 + 展望，避免冗余。
5. **所有代码引用用 `file:///` 可点击链接 + 行号锚点**（延续 00–03 风格）。
6. **每篇文档自包含**：可独立阅读，但通过 07 回扣形成闭环。

---

## 八、执行顺序

1. 写 `04_模型与草稿器.md`（中优先，分篇）
2. 写 `05_基准与实验_论文复现.md`（高优先，★重点分篇）
3. 写 `06_使用指南_案例集.md`（中优先，分篇）
4. 写 `07_总结_设计哲学与展望.md`（高优先，总篇回扣）
5. 验证 9 文件结构 + 配图数量 + 代码引用 + 风格一致性
6. 最终回复用户（不调用 NotifyUser）

每篇写完后立即用 TodoWrite 标记 completed，保持单 in_progress。

---

## 九、每篇文档的"总—分—总"自检清单

每篇文档完成时须满足：

- [ ] 开头有"总—分—总"结构说明引用块（`> **总—分—总**：...`）
- [ ] 第 1 节为"总"（定位 + 全景图）
- [ ] 中间节为"分"（按文件/实验/案例分论）
- [ ] 结尾节为"总"（回扣 + 设计哲学/性能/路径）
- [ ] 配图数 ≥ 清单要求
- [ ] 所有代码引用为 `file:///` 可点击链接
- [ ] 与前序文档无内容重复（交叉引用代替重复）
- [ ] 简体中文写作（代码/英文注释保留原文）
