# else human bench

从本机已有的 Agent 会话看自己怎样与 AI 协作，得到五维个人报告。

Measure how you collaborate with AI agents from your existing local session history and get a five-dimension report.

<p align="center">
  <img src="docs/assets/poster-sample-zh.png" width="280" alt="中文官方海报样张，使用虚构数据">
  <img src="docs/assets/poster-sample-en.png" width="280" alt="English poster sample, using fictional data">
</p>

## 一句话开始

把这句话发给 Claude Code、Codex、Cursor 或 Antigravity。

```text
帮我按 https://github.com/elsewhere-news/else-human-bench 跑一下 else human bench
```

Bench 在本机只读原始日志，并在写入快照前遮蔽可识别的凭据。经你同意，已登录的 AI 宿主会处理复检后的对话片段来完成语义评测。你可以选择是否向「elsewhere」回传统计。选择领取官方海报时，项目方只接收经过审计的匿名汇总统计，统计包不含聊天原文或摘录。保留本地回执即可匿名撤回。

默认使用已登录的宿主订阅，不自动调用付费 API Key。耗时和订阅额度消耗取决于模型、会话长度、可评决策点、缓存与限流，无法保证在一个 5 小时额度窗口内完成。早期版本已在 macOS 走通端到端流程，本版采用虚构记录验证。Windows 及更多客户端持续完善中，欢迎提 Issue 反馈。

[官方网站](https://elsewhere.news/bench) · [回传与撤回说明](docs/RESEARCH_SUBMISSION.md)

## 项目说明

[项目顶层设计与待决问题](docs/00_PROJECT_DESIGN.md)记录测量目标、L/M/S/C 的分工、现行统计口径和 Phase 2 的审查入口。

[版本与发布规则](VERSIONING.md)说明发行版本和报告中的抽样口径版本。

从本机保存的人与 AI 的会话记录，测量人怎样把工作交给 Agent。入口按实际存储和数据结构发现来源。Phase 1 输出可以从事件复算的次数、用量、时长和分布。日志解析、去重与指标计算都在本机离线执行。默认用请求发生时生效的模型原厂全球标准在线 API 美元价估算。每次在线运行独立查询各厂商当前公价，报告附上当次采用的历史价表、生效区间及来源。

## 完整个人评测

通过仓库提供的 [else-human-bench Skill](skills/else-human-bench/SKILL.md) 或 CLI 运行。预检优先推荐已登录的本地订阅 CLI。没有可用 CLI 时，Skill 使用 GUI 宿主的原生子 Agent。程序只读原始日志。新快照在本机写入前会自动遮蔽规则能识别的凭据，语义判分将经过出站复检的片段交给当前宿主订阅处理。开始读日志或运行评测前，用户须按 Skill 开头所列选项明确选择是否回传匿名统计。

L1/M 全量。L2 默认最多切分 140 场可读会话，按月份和四档真人轮数加权抽样，适合合包的短会话最多三场一包。L2 利用可核查的跨会话线索帮助识别复用与交接，线索不影响入样概率。L3 从这些工作弧中抽取最多 555 个决策点，在每个维度内尽量均分题型名额，分散到不同会话。同一决策点的全部候选一并判定。使用 `--max-decisions` 调整决策点上限，显式使用 `--max-episodes` 仍按工作弧抽取，`--full` 取消两层限额。[分层、计分与覆盖口径](docs/00_PROJECT_DESIGN.md) · [上线计划](docs/DECISION_BUDGET_ROLLOUT.md)

## 明文凭据怎样处理

L1 先在内存中完成会话归属和去重，再对正文、批注、工具命令、参数和回执做本地规则匹配。写入 JSONL、诊断和 SQLite 证据库时，匹配值变为带类型的占位符，例如 `Authorization: Bearer [REDACTED:bearer_token]`。键名、消息上下文和正常的标识符保留。极少数原生 ID 自身含凭据时，程序为其生成可区分的本地替身，以便在父子会话之间保持引用。证据库校验的是脱敏后的存储内容。L1 审计中的分类次数按会话字段的实际出现计，同一值在多个字段可能重复计数。

L2/L3 在 CLI 或 HTTP 发出请求前复检模型输入，GUI 在写分片前复检，旧快照也经过这道检查。规则覆盖认证头和会话 Cookie、私钥块、带密码的连接串、JWT、明确的密钥赋值和命令行参数。厂商前缀包括 OpenAI、Anthropic、Google、Vercel、GitHub、GitLab、AWS、Stripe、Slack、Hugging Face、OpenRouter、Notion、Supabase、npm、PyPI、Telegram、Linear 和 Groq。没有上下文的任意口令可能无法识别；个人材料、普通正文和路径也可能仍包含敏感信息。源日志和已经生成的旧快照、缓存与分片仍需按私有文件保管。重新导出 GUI 分片后再派发；宿主自行生成的日志受宿主自身的留存设置管理。

检查一份已有快照可以运行 `python3 -B scripts/audit_snapshot_credentials.py 快照目录`。它只读扫描顶层 JSON/JSONL、文本和证据库中解压并校验的载荷，只打印分类次数，不生成脱敏副本、不调用模型。

## 在自己的电脑上运行

单独试用 L1 时，使用 Python 3.10 或更高版本运行 `python3 else-human-bench --l1-only`。这个入口只解析本地日志、去重、保留证据并执行 L1 校验，全程离线。默认结果在 `outputs/l1/`，先打开 `source_coverage.md` 查看覆盖情况。

给其他人试用 M1–M5 时，运行 `python3 scripts/build_trial_kit.py` 生成 `outputs/share/else-human-bench-trial.zip`。解压后运行 `python3 else-human-bench.pyz`，结果摘要在解压目录下的 `outputs/local/card_summary.json`。ZIP 包含独立程序、公开价表和[运行说明](docs/trial.md)。只测试日志解析时，仍可用 `python3 scripts/build_l1_kit.py` 构建[纯 L1 包](docs/l1-trial.md)。

在仓库根目录执行：

```sh
./else-human-bench
python3 -m unittest discover -v
```

Python 3.10 及以上，无第三方 Python 依赖。Python 3.14 能直接读取 Codex 的 Zstandard 压缩日志。旧版 Python 使用系统已有的 `zstd`，缺少解码器时会尝试只读 SQLite 投影，在覆盖报告中记录降级。部分网页缓存采用 Brotli 压缩，有可用的本地解码器时读取，否则在覆盖报告记录。默认读取当前用户主目录。运行机器需要安装指定时区的 IANA 数据。

默认起点为上海时间 2026 年 1 月 1 日零点，终点开放。需要分析其他用户或期间时可指定本地目录、时区和边界。结束时间如有给定，采用左闭右开区间。

```sh
./else-human-bench --home /path/to/home --timezone Asia/Shanghai --since 2026-01-01 --output ./outputs/local
```

对于外置磁盘、自定义数据目录、单个日志或导出文件，可重复传入 `--source`。默认发现和额外位置一起进入处理。当前用户配置在主目录外的 Codex、Claude、OpenClaw 和 XDG 存储根目录也自动加入发现。输出请选专用空目录或本项目之前生成的结果目录。

```sh
./else-human-bench --source /path/to/agent-history --source /path/to/conversations.json
```

每轮连同该轮发起的工作按人类发言时间归属窗口。窗口只覆盖会话的一部分时，无法分配到单轮的会话级用量单独记入审计。可把冻结副本作为 `--home`，另以 `--logical-home` 指定日志中的原始主目录，让路径统计沿用原位置。默认在线核验使用固定的厂商公开价目网址，不携带本机模型清单、日志、账户或凭据。核验失败时沿用可证的历史区间并记录缺口。使用 `--offline` 读取项目价表及本机已存的官方观测，使用 `--pricing /path/to/pricing_catalog.json` 固定一份快照、跳过联网。

## 怎么读输出

默认输出在 `outputs/local/`。每个人的核验依据都是计数关系、证据和输入覆盖。

| 文件 | 内容 |
|---|---|
| `card_summary.json` | 可直接阅读的使用规模、工作步数、文件类型、并发和复用摘要 |
| `pricing_catalog.json` | 这次实际使用的完整模型价表，可用于将来离线复算 |
| `raw_telemetry.json` | 完整指标、分母、各模型挂牌价小计、已定价及未定价的原生 token、数据缺口与复用证据 |
| `canonical_sessions.jsonl` | v2 标准会话，含经过凭据遮蔽的可读消息、作者、附件元数据、原生记录定位、分支引用、工具回执、时间和用量 |
| `tool_evidence.sqlite` | 大型可见工具参数及回执按内容存储；标准记录里的 SHA-256 可以回读并校验落盘的脱敏载荷 |
| `source_coverage.md`、`coverage_report.json` | 本机来源清单，区分窗口内会话、时间或归属待确认的记录、纯索引、不可读存储和未识别候选 |
| `unplaced_sessions.jsonl` | 能确认有人类发言但缺少时间的会话，保留可观测内容 |
| `unattributed_sessions.jsonl` | 本地存在但无法确认由本机用户发起的会话，例如可公开阅读的网页缓存 |
| `l1_audit.json` | 候选分母、分叉与导入的归属明细、共享/独有轮数、内容指纹和输出校验值 |
| `validation.json`、`reconciliation.md` | 可复算的核验项，以及这次运行的个人结果和四项沉淀复用统计 |
| `manifest.json` | 发布完成的各个结果文件字节数与 SHA-256 |

标准会话含私人原文，原始遥测与审计也可能含本地路径。所有运行结果默认不进入 Git，文件以仅当前用户可读写的权限创建。程序只从客户端目录读取文件。Codex 的两个 SQLite 连接使用 `mode=ro&immutable=1`，尚在 WAL 中的内容不会出现在不可变连接里。解析器还会读取原生 rollout、压缩及轮转分卷。

## 自愿回传研究统计

评测完成后，Bench 在本机生成可核查的 `anonymous_submission.json`。选择分享后，程序会在评测完成后把统计包发给授权时确认的接收端并自动领取官方海报。发行版已配置默认接收端，正常运行无需填写地址。发送成功后可凭本地私有回执发起匿名撤回。[授权、回传、撤回步骤与字段协议](docs/RESEARCH_SUBMISSION.md)

## 统计单位和可观测边界

- **全部人类会话**包括单轮、未继续的请求与纯附件输入。同一次对话提交可含多个附件。选择答案与键入答案等价；停止、重新生成和纯运行权限批准是控制事件。旧版的执行门槛保留为兼容字段；M2–M5 按各自的可观测证据取数。
- 步数以可归属的工具调用为单位。同时出现代理包装和原生子动作时去掉重复表示。调用结果分为成功、失败、未知。缺少回执的调用可以计入尝试步数；写入、读取及调用复用证据均要求可确认的结果。
- Claude 的流式用量按消息 ID 去重，Codex 的普通输入扣除已计入的缓存，Kimi 使用原生用量记录。各客户端统一输出普通输入、缓存读取、缓存写入和输出四个互斥分项。
- M2 的均值用工具调用与真人输入均可完整归属的运行计算，确认零步的运行也进入分母。多条输入可以共同推进一次运行。总步数可归运行时，逐句归属可以未知。记录不全但已见调用的运行保留步数下限，缺少证据的运行单列。空输入轮询属于状态查询。[M2 数据合同](docs/L1_REVISION_PLAN.md)
- M3 计量可定位的工作目录或客户端原生工作区，并按材料类型统计发生修改的独立会话。同一个项目可以有多个目录。私有 L1 会话保存原机路径基准，跨机器复算沿用原机基准。
- M4 对各会话的已观测执行区间求交集。摘要给出并行期间按时间加权的典型并行会话数，以及具备执行区间的会话数。真人交错使用取 30 分钟内 A → B → A 的发言顺序。
- M5 按独立材料和会话记录写入、后来在另一会话被读取或调用、后续可见但未见再用、观察不足。另记录人明确指定某个方法并能匹配到同轮实际调用的会话，以及调用发起者未知的会话。

摘要包含实际观测首末日期、Codex 的读取方式和解析、统计口径版本。私人快照保留原始证据，以支持逐项复核。早期快照没有解析口径版本时，字段为 null。

- Codex 无界面运行（exec）也可能由人直接发起。可核实的定时心跳、与父 Agent 启动命令及时刻吻合的后台调用单列在审计中，其余带人类输入的无界面记录保留。
- 纯副本在审计中标明归属。明确分叉的共享历史计一次，有独立后续人类交互的分支保留独有部分。导入来源缺失时保留可观测的人类记录。相同提示词需要独立佐证才能作为跨会话重复。
- 发现器结合原生存储适配器和文件格式识别。除了客户端数据目录，还探查主目录、桌面、文稿、下载及应用数据目录中的结构化会话，支持带角色的 JSON / JSONL、带角色标题的 Markdown 导出、ChatGPT 对话树、会话 ZIP 和带有明确角色及会话字段的 SQLite。已有专用解析器优先处理，保留原始协议里的工具回执、去重线索和计量字段。
- 客户端与协议分别记录。比如 OpenCode 数据库可以嵌在另一款桌面应用里，同一份对话也可能同时出现在本地日志、浏览器缓存和导出文件中。识别过的来源共用去重和统计管道。新增格式可在 `parsers/` 提供 `parse(home, audit)`，并通过 `matches_discovered(path, head)` 与 `read_discovered(path, audit)` 接受任意位置的同格式文件。
- 本机验证过的存储例子包括 Codex、Claude Code、Kimi Code、Claude 桌面对话与 Cowork、OpenClaw 系会话、DeepSeek DSH、Gemini、OpenCode、Manus、Cue 及部分网页应用的本地缓存。没有登记过名字的客户端也可以通过上述通用格式进入。
- 默认发现会在进入仓库的 `outputs/` 前剪枝，并按评测结果、语义缓存或探针缓存等标记跳过其他位置的评测产物目录，即使目录没有顶层 manifest。无关项目单独的 `eval/` 文件夹仍按普通目录处理。需要读取这些位置的合法会话材料时可显式指定 `--source`。凭据、系统隐私目录、依赖、构建产物和一般缓存沿用原有发现限制。专用解析器可针对有会话证据的缓存、浏览器来源与数据库读取。覆盖报告记录实际范围，访问不到的目录、未知格式、仅有标题或密文的内容各自列明。正文字段或执行日志缺失时，以可证实的部分计量。

## 跨报告比较原生 token 和金额

**Token 沿用原生计数。** 普通输入、缓存读取、缓存写入和输出分别保留。计价覆盖不足不改变原生用量总数。

**M1 的金额表示调用当时的原厂 API 价等值。** 所有用户采用厂商第一方、全球、美元、标准在线档。模型版本、请求时的生效费率、长上下文档、缓存读写及适用期限按日志能证明的粒度确定。个人订阅、折扣与路由商账单另有计费口径。适用请求时间区间跨过变价时，仍可确定单价的分项继续计价。其余分项及原因进入未定价 token。

[原厂历史价表](config/native-prices)为每个已核实的模型存储价格、生效时间及来源。价格单位是美元/原生 token。价表核验日期描述数据的新鲜度。各笔交易使用的费率时期及费率在 `M1.token_usage.by_model` 中可查；`priced_subtotal_usd` 是已定价部分的小计。正用量全部未知时金额为 `null`。

当前默认会查询 OpenAI、Anthropic、Moonshot 和 DeepSeek 的官方公开页。仅采纳可核对的标准档及计费条件。同价观测可补充连续观测之间的时段，新发现的费率从观测时刻起留证；缺少历史公告或连续观测的空档保留未知。完整价表随报告发布，已有的旧版 OpenRouter 快照仍可用 `--pricing` 显式复算。

## 办公与开发客户端

正常扫描会发现 GitHub Copilot CLI、Qwen Code、Qoder IDE，以及豆包工作、腾讯 WorkBuddy 和千问办公的兼容本地记录。豆包独立工作端和豆包 App 的工作模式分别标明来源；WorkBuddy 按响应 ID 核对重复用量；千问办公可读取桌面 UI 库、Flash 引擎库、旧版项目日志和已确认属于当前账号的协作回复。支持的文件布局、验证样本和各来源可观察的字段见[六项适配说明](docs/agent-market-coverage-2026-11-25.md#本轮六项新增适配)。

## 如何看待样本不足

通过采集和执行质量检查、至少有一道有效题后，计分 v4.1 将五维各按 20% 计入总分。**单维有效样本量满 5 足额计入总分，满 8 才单独显示分数。** 有效样本量为 2 时计入该维观测分的 40%，没有有效题时贡献为 0。即使某个客户端没有导出相关记录，也保留该维度的 20% 权重。海报中的 7/8 表示距离独立展示还差约一个有效样本，该维已经足额计入。缺少材料不会记成具体题目失败。启动探针用来筛查明显异常，跨模型的可比性仍需单独验证。

本版调整了评测证据、判定和计分。与历史结果比较时，请先核对[版本与规则](VERSIONING.md)。这些调整经过合成记录和程序测试，尚未通过多人真实历史的独立验证。

## 核对本次评测用量

CLI 在本地 `score_report.json` 的 `performance.token_usage` 下分列校准、L2、L3 及合计。每次尝试按一次请求记账，包含重试。合包只计一次，直接复用本地缓存不产生请求。`observations.total_tokens` 为收到总用量的请求数，`observed_tokens.total_tokens` 为这些请求的小计。用量回执不完整时，小计无法代表全部消耗。GUI 子 Agent 未提供相同口径的计量。M1 描述历史活动，订阅剩余额度以宿主显示为准。

开发对照可给 `scripts/run_semantic_eval.py` 加 `--codex-judge-only`。它只使用已登录的 Codex CLI，在评测子进程中关闭命令和搜索工具，将通用工作指令换成简短的评测指令，保留完整的适用题规、证据和结构化输出要求。启动探针和正式请求使用同一配置，缓存与默认模式隔离，本地报告的 `routing.codex_worker_profile` 标记该模式。默认关闭。在同模型、同样本下比较用量、失败率和判定差异后，再决定是否启用。参考 [Codex 配置说明](https://learn.chatgpt.com/docs/config-file/config-reference)。

## 市场日志覆盖

本仓库另有按厂商格式、运行入口及验证方法整理的[主流 Agent 日志审计](docs/agent-market-coverage-2026-11-25.md)。用户机器上当次实际读取的来源、未识别记录和其他缺口则列入输出目录的 `source_coverage.md` 与 `coverage_report.json`。

## 代码结构

```text
else-human-bench           命令行入口
parsers/                   客户端插件、工具与事件解码
pipeline/l1_clean.py       人类会话、共享历史归属和 CanonicalSession
pipeline/validate.py       数据核验和本次运行对账表
metrics/m_layer.py         五组遥测与普通读者摘要
metrics/activity.py        步骤杠杆、文件类型和并发
metrics/assets.py          资产写入、调用、接力和后续复用
metrics/usage.py           原生用量、覆盖率和模型归属
metrics/model_prices.py    每个模型的费率匹配与金额小计
config/native-prices/          按厂商保存的标准 API 历史费率、生效区间和出处
config/submission.json         匿名回传接收端配置（须先授权分享）
metrics/native_refresh.py      当前原厂价格核验和历史观测缓存
semantic/                      默认最多切分 140 场会话并判 555 个决策点，含三档判分、20 题纯虚构探针、模型路由、宿主桥接与隐私审计
scripts/                       语义评估、宿主 Subagent 桥接、通用 HTML/PDF 报告与匿名回传脚本
skills/else-human-bench/       面向 GUI Agent（Antigravity / Claude Code / Codex App / Cursor）的单交互门 Skill
tests/                         人工构造的协议样本、边界、路由探针、隐私审计与端到端测试
docs/                          顶层设计、现行规范与归档资料
```

标准会话的机器可读字段合同见 [canonical-session.schema.json](docs/canonical-session.schema.json)。扩展插件可添加来源专有字段。

快照版本记录在 `manifest.json` 和标准会话中。缺少版本标识的历史快照按 [v1 字段合同](docs/canonical-session.v1.schema.json) 解释。旧回复尾部需要从原始日志重建。真人轮数按 `turns` 计。只能归属到会话的工具调用仍进入会话总数，并单列未归轮数量。读取某轮实际所属分支请调用 `pipeline.context.branch_context(sessions, client, session_id, event_id)`。工具载荷可用 `pipeline.evidence_store.open_store(snapshot_dir)` 与 `read_field(step, "result", db)` 读取；字段未观测时返回 `None`。各客户端的证据范围见 [L1 来源说明](docs/l1-source-contract.md)。

版本对账可在同一份输入和价表上分别运行两版 CLI，再运行 `python3 scripts/compare_l1_snapshots.py 旧快照目录 新快照目录 --output 对账目录`。对账工具输出 Markdown 和 JSON，提供变化会话与事件的定位，保留各来源的未知数量。

会话层保留 `workspace → session → turn → step` 的可观测数据。任务片段 `episode` 和判定项 `check` 由后续阶段使用。


进入 L2 前可运行 `python3 scripts/check_l2_inputs.py 快照目录`。它逐个读取已计数的真人输入及其分支前文，核对目标、唯一性、快照指纹，并按客户端列出正文、附件、仅元数据和上下文缺口。运行计步覆盖见同一快照的 `source_coverage.md`；一个客户端缺少 M2 运行边界，也可以提供 L2 所需的可读对话。
