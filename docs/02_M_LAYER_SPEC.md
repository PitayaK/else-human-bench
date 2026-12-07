# M 层（宏观物理画像层）工程规范

> 本文档定义 **M1–M5 全部纯程序化遥测指标的精确计算口径**和底层与对外展示的映射关系。
> 铁律：**M 层全程 100% 确定性代码，零 LLM 调用。**

---

## 1. 数据范围与入口口径（L1 → M 层）

- **默认时间窗口**：`2026-01-01T00:00:00` 至 `2026-12-31T23:59:59`（支持 CLI 参数配置）。
- **核心数据源路径（macOS 默认发现）**：
  - Codex：`~/.codex/sessions`、`~/.codex/archived_sessions`、`~/.codex/state_5.sqlite`、`~/.codex/thread_history_1.sqlite`（必须 `mode=ro&immutable=1`）
  - Claude Code：`~/.claude/projects/**/*.jsonl`（排除子代理文件，按 `message.id` 去重 usage）
  - Kimi Code：`~/.kimi-code/sessions/**`
- **两层分母口径（关键）**：
  1. **`all_human_sessions`（全部真实人类会话）**：经 L1 剔除机器后台、重复副本、空消息/系统崩断后的全部真实人类会话（**包含单轮会话**）。用于统计总盘子与 M1 四档轮数分布。
  2. **`substantive_sessions`（实质干活会话）**：满足以下任一条件即纳入——（a）`human_turn_count >= 2` 且有实质工具调用；或（b）`human_turn_count == 1` 且自主执行 `>= 3` 次工具调用或发生真实文件写入。用于计算自主步数杠杆、项目广度、并发质量与复用率，防止纯问答稀释均值。

---

## 2. M1–M5 精确指标定义

### M1：投入规模与持续强度
- **`active_days`**：至少发生 1 次 `all_human_sessions`（并同步记录 `substantive_sessions`）的去重自然日天数。
- **`session_counts`**：
  - `all_human_sessions_count`（全部真实人类会话数）
  - `substantive_sessions_count`（实质干活会话数）
  - `deep_collab_ratio` = `substantive_sessions_count / all_human_sessions_count`（直接暴露“当劳动力用”还是“当搜索框用”）
- **`session_depth_distribution`（会话轮数四档分布，基于 `all_human_sessions`）**：
  - 依据重尾幂律对数分箱与任务生命周期拐点，固定切为 4 档（每档输出数量与占比）：
    - `turn_1`：1 轮（单发指令/快问快答）
    - `turn_2_5`：2–5 轮（标准单任务闭环）
    - `turn_6_20`：6–20 轮（复杂多阶段协作或迭代排错）
    - `turn_21_plus`：21 轮及以上（超长程项目级会话）
- **`token_usage` 与 `equivalent_compute_usd`（等价算力估算）**：
  - 分客户端与总量分别统计：`total_tokens`、以及可观测到的 `input` / `cache_read` / `cache_write` / `output` 精确分项与占比。
  - **换算透明度**：
    - 有精确分项的客户端（如 Claude Code 去重后）：按统一参考公开单价表计算（如 Opus 参考价 `$15 / $1.5 / $18.75 / $75` per 1M tokens，价格表抽离为独立配置文件，方便更新）。
    - 仅暴露聚合总量的客户端（如 Codex 仅见 aggregate tokens）：明确标记 `is_estimated: true`，按可配置的行业缓存拆分代理比例（默认 `90% cache / 8% input / 2% output`）估算，并在输出 JSON 中显式记录估算假设。
- **`total_successful_steps`**：全部有效会话中成功的原子工具调用总次数。

### M2：异步委托杠杆
- **计算分母**：`tool_active_turns`（所有触发了至少 1 次工具调用的人类轮次）。
- **核心遥测**：
  - `steps_per_turn_median`（中位数，对外主打“通常发 1 条指令 AI 自主推进 X 步”）
  - `steps_per_turn_p90`（仅留底层遥测，不对普通用户直接展示“P90”术语）
  - `high_leverage_turn_ratio`：单轮推进 `>= 8` 步且该轮工具报错率 `< 15%` 的轮次占比。
  - `max_autonomous_turn`：单轮最高连续推进步数与自主运行分钟数（`max_steps`、`max_duration_min`、`session_id`）。
    - **防死循环/挂机过滤**：计算最大值时，必须剔除明显失控的死循环轮次（例如该轮工具报错率 `> 40%`、或连续重复调用同一报错命令 `>= 5` 次、或单步间隔挂起超过 15 分钟的异常等待）。

### M3：任务广度与迁移跨度
- **`active_workspaces_count`**：在时间窗口内至少包含 `>= 3` 次 `substantive_sessions` 的独立项目目录数（归一化路径，排除临时 `/tmp` 或 home 根目录杂项）。
- **`file_ops_domain_distribution`**：统计全部真实文件修改/创建操作（`Write`/`Edit`/`apply_patch` 等）按文件类型归类的次数与占比：
  - `backend_code`（`.py`, `.ts` 后端路由/服务, `.go`, `.sql` 等）
  - `frontend_ui`（`.tsx`, `.jsx`, `.css`, `.html`, 前端组件等）
  - `docs_content`（`.md`, `.txt`, `.docx`, `.pptx` 等）
  - `config_scripts`（`.json`, `.yaml`, `.toml`, `.sh`, `Dockerfile`, `.env*` 等）
  - `data_tables`（`.csv`, `.xlsx`, `.parquet` 等）
  - `media_design`（图片、音视频、设计稿资产等）
  - （**明确排除**：不再统计“工具族多样性”，该项已判定为客户端 Harness 噪音。）

### M4：并发与注意力带宽
- **交错并发判定规则**：在时间轴上，若会话 A 发生交互后，**30 分钟内**切换到另一独立会话 B 交互，随后再切回 A（`A → B → A`），则 A、B 均记为参与交错并发。
- **核心遥测**：
  - `interleaved_session_ratio`：参与交错并发的会话占 `substantive_sessions` 的比例。
  - `concurrent_10min_buckets`：按 10 分钟时间桶统计，同时有 `>= 2` 个独立会话处于活跃状态的桶数。
  - `typical_concurrent_agents` 与 `peak_concurrent_agents`（典型并发数与峰值并发数）。
  - `error_rate_comparison`：单线工作时的工具报错率 vs. 多线并发时的工具报错率（衡量并行切换是否导致控制力下降）。

### M5：沉淀与复用（100% 纯脚本、4 项硬遥测）
> 严格剔除系统自动注入的 `AGENTS.md` / `CLAUDE.md` 启动读取行为。

1. **`asset_maintenance_count`（规范/记忆/模板文件维护频次）**：
   - 统计会话中发生真实写操作（新增/修改）的规范、进度、记忆、技能或模板类文件次数及涉及会话数（匹配路径如 `SKILL.md`、`README.md`、`STATUS.md`、`CLAUDE.md`、`AGENTS.md`、`docs/**/*.md`、`memories/**`、`templates/**` 等，排除项目脚手架一次性初始化生成）。
2. **`skill_and_script_reuse`（自定义 Skill 与本地脚本复用率）**：
   - 统计 `substantive_sessions` 中显式触发自定义 Skill、斜杠命令或本地复用脚本的会话占比，以及 Top 复用清单与各自重复调用次数（区分“写完吃灰”与“高频复用”）。
3. **`cross_session_handoff_ratio`（跨会话显式接力率）**：
   - 统计新会话前 2 轮中，显式引用前序 `session_id`/会话名、读取其他客户端会话日志、或主动读取项目交接进度文档（如 `README.md`/`STATUS.md`/交接摘要）的次数与占比（排除限流中断后的被迫续跑）。
4. **`codify_to_reuse_conversion`（沉淀→复用闭环率）**：
   - 纯时间戳集合交集：记会话 `T` 中新建或修改过的资产文件路径集合为 `A`，检查时间晚于 `T` 的其他独立会话中，集合 `A` 内有多少比例的文件被再次实际读取或调用（排除系统自动注入）。

---

## 3. 底层遥测 vs. 对外展示映射约束

代码输出至少应分两层对象：`raw_telemetry`（完整科学指标）与 `card_summary`（面向普通人类的精简展示字段）：
- **M1 对外**：活跃天数、有效会话数、总 Token、等价算力估算（外加可选的四档深度占比）。
- **M2 对外**：通常 1 条指令自主推进 X 步 + 单次最高推进 X 步 / 自主运行 X 分钟。
- **M3 对外**：活跃项目数 + 文件领域构成占比。
- **M4 对外**：并行协作占比、典型/峰值并发数、单线 vs 并行报错率。
- **M5 对外**：按产品展示需要从上述 4 项纯脚本遥测中择优呈现。

---

## 4. 给 Phase 2（S 层）的接口预留提醒

Phase 1 **不要实现 S 层评测逻辑**，但 L1 产出的 `CanonicalSession` 缓存必须完整保留以下信息，以便 Phase 2 直接接入：
- 每轮完整人类原文 `user_text`、图片数量 `image_count`、附件路径 `attached_files[]`；
- 每轮 AI 回复文本（或前 2000 字）与每步工具调用摘要；
- 精确时间戳与客户端/模型标识。
