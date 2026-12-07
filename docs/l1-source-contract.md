# L1 v2 来源和证据

L1 解析修订 4 在内存中以原始记录完成身份归属与去重，再以规则遮蔽可识别的明文凭据。落盘后的会话字段和大载荷包含类型占位符。原生 ID 已含凭据时，会话和相关引用使用确定性的本地不透明身份；普通 UUID、内容摘要和原有签名继续用于核对。内容寻址证据库的 SHA-256 和字节数对应实际存储的脱敏载荷。

从项目根目录运行 `./else-human-bench`。每次运行的 `coverage_report.json` 记录实际发现的入口、解析失败、无时间或未知归属等缺口；`measurement.evidence_by_client` 按客户端列出本轮正文和工具历史的覆盖情况。仓库中的格式样本用于回归，安装目录存在只表示可以检查该入口。

| 解析器或来源 | 可用的原生证据与限制 |
|---|---|
| Codex | 从 rollout 或 SQLite 投影取会话、消息、调用与轮次 ID。保留分卷及行或数据库行的定位。异步事件优先跟随原生关联，无法归轮的事件另存。SQLite 以只读不可变方式打开，原日志能补充数据库投影尚未反映的事件。 |
| Claude Code、Cowork | 原生 JSONL 可提供 UUID、父消息、工具调用/结果、用量消息 ID。Claude Code 的运行按同一会话内真人提交与工具结果上可核对的 `promptId` 归组，用 `tool_use_id` 核对调用，有 `sourceToolAssistantUUID` 时同时校验。一次运行可含多次模型请求。原始 Claude Code 用量按消息 ID 合并。Cowork 的原生转录与 SDK 审计按 UUID 对照，终止回执和报错单列。已配置工具清单及 SDK 总耗时本身都不构成工具执行。 |
| Claude 网页/桌面对话 (`claude_chat`) | 对原生会话 JSON 的 `project_uuid` 或 `project.uuid` 核对归属；镜像缺字段可互补，明确空值或身份冲突独立记录。标准会话只保留归属和指令可见性状态。资料正文、消息里提到 Project、或后来修改提示词都不能确证首轮设置。 |
| Kimi Code | wire 或替代格式保留可识别的输入、实际回答、提问与选项、调用及结束事件。能配对的机器派单与独立发言分别归属。 |
| Claude Chat、ChatGPT 导出及浏览器缓存 | ChatGPT 从原生消息的 `working_turn_id` 连接真人、工具声明及可匹配的回执；父链缺失时只把有额外来源印证的调用归到运行。Claude Chat 仅将单一直接真人父节点、唯一终止回复和回复中的具名调用配成一次生成；同一输入有多个备选回复时保留各分支并单列计步缺口。 |
| Gemini 聊天端、已有导出、Gemini CLI | 聊天端只有角色和时间时，保留真人活动和正文缺口。导出的日期与原始发言日期分别处理。CLI 识别其原生记录与可观察的调用。 |
| Antigravity App、CLI、IDE | 独立发现各自 brain 目录下的 JSONL，对两种 transcript 中可核对的步骤保留完整版本。保留可读发言、媒体元数据和可配对调用；只有索引或应用目录时报告入口覆盖。已用独立格式样例回归。入口位置见 [Google 文档](https://antigravity.google/docs/hooks)。 |
| OpenCode、OpenClaw 系、DeepSeek DSH、GitHub Copilot CLI、Qwen Code | OpenCode 以同会话输入、助手 `parentID`、`part.message_id`、工具 ID 和唯一终止阶段核验一次运行。OpenClaw/QClaw 的 Pi journal 可沿 `parentId` 串起声明、配对的工具结果和终止回复；分叉、并发冲突、无终点单列。DSH、Copilot CLI 和 Qwen Code 按各自原生事件解码。各客户端的可见字段和核验范围独立报告。 |
| 豆包工作、WorkBuddy、Qoder、千问办公 | 通过各自的数据目录、会话日志及桌面数据库取证。千问协作记录须有个人归属依据。源端未提供的用量、结果、分支或终点保持未知。 |
| Manus、Cue 等桌面应用，VS Code 存储、IndexedDB、网页应用 | Manus/Cue 的已开启任务时钟可以用 `taskId` 明确指向一条真人 chat 事件。实际动作还需要到同一运行的独立关联；计划节点或会话缓存键可能被多个任务共用。各入口分别处理正文、索引和元数据。 |
| 其他原生或通用 JSON、JSONL、Markdown、SQLite、压缩包 | 采用可验证的消息结构或专用表结构。仅有发言角色和示例文件名不能建立个人归属；同一内容装在 ZIP 或普通文件中使用相同的来源规则。 |

## 读取快照

- 对象的稳定事件 ID、原生来源与父消息共同用于定位。只有按源顺序定位的记录会保留该序号。当原格式没有原生 ID 时，不能依据相似文风判断作者或合并记录。
- 窗口内的统计主体在 `turns` 中。路径引用及可复用的窗外前文分别存放在 `context_path` 和 `context_only_turns`。读取某个决定当时的前文，应调用 `pipeline.context.branch_context`；能查到某条后台回执与当时向人呈现该回执，是两种证据。
- 标准会话保留可见原文。较大工具参数或结果的引用保存在 `arguments_ref`、`result_ref`，由同一快照的 `tool_evidence.sqlite` 提供完整 JSON。工具没有返回值、只收到启动回执、回执对人的可见时间未知分别按日志证据解释。快照包含私人对话，移动或备份时应连同 manifest 中列出的文件一起处理。
- `tool_history_status` 为 complete、partial 或 unknown。完整表示该适配器在对应原生记录上有完整性依据。可读字段仍须与来源范围搭配理解；程序无法推断客户端从未写进日志的消息、工具或工作。
- 私有标准会话的 `source_home` 记录原机逻辑主目录。M3、M5 据此解释本机路径。早期快照重算时可显式提供原机主目录。
- `run_tool_history_status` 记录原生日志能否证明整次运行的工具记录完整；单条输入的工具归属继续由 `tool_history_status` 表示。
- M2 用同一客户端会话的 `native_turn_id` 或有原生证据的 `run_boundary` 连接真人提交、已归轮工具和仅能归于原生运行的工具。窗口截去了部分提交的运行另列在 `window_partial_native_runs`。缺乏运行标识的客户端仍保留其会话与已观测事实。
- `human_gates` 保留提问或审批请求及其可核对的后续处理。M4 从 L1 的执行和工具起止记录计算跨会话重叠。
