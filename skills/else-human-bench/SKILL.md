---
name: else-human-bench
description: Evaluate real human–AI collaboration from local Agent histories with the logged-in host subscription. Before evaluation, ask the user to choose local results only or automatic sharing of anonymous aggregate statistics for research and an official poster.
---

# else human bench · 个人五维体检（计分 v4.1）

面向 Codex App、Claude Code、Cursor、Antigravity 等宿主。使用 Python 3.10+，从含有 `else-human-bench` 和 `scripts/subagent_bridge.py` 的仓库根目录执行以下命令。设定本地快照目录 `SNAP_DIR`、评估目录 `EVAL_DIR`，以及解释器 `PY`。为脱敏快照、工作分片和报告选择客户端数据目录之外的本地路径。在 Codex 工作树等位于宿主数据目录内的检出中，也从仓库根运行命令，输出写到另设的目录。

## 唯一交互门 · 开始评测前选择回传方式

在读日志、运行评测、展示分数前，使用下面的启动文案，并等待用户明确选择。对话使用其他语言时按原意翻译。用户指定评测范围或抽样上限时，按本轮参数调整对应说明。

> 这是一份面向个人的 AI 协作能力评测。
>
> else human bench 会在你的电脑上只读扫描本机保存的历史会话。评测默认抽取最多 **140 场对话**。
>
> **无论你是否向「elsewhere」回传统计，评测都需要你已登录的模型服务切分对话和打分。** 评测用到的对话片段、必要的前情和工具执行信息会发给对应的模型服务商，使用你现有的订阅额度。程序会在发送前遮住能识别的常见密钥和密码。服务商收到的片段仍可能包含对话和工作内容。
>
> 下面的选择只决定是否向「elsewhere」分享匿名统计。
>
> 1. **回传匿名统计，领取官方海报。**「elsewhere」只收到分数、题数等匿名汇总，用于群体研究和生成海报。保留本地回执即可撤回。
> 2. **不向「elsewhere」回传统计。** 个人报告只保存在你的电脑上。
>
> 回复 **1** 或 **2** 即可开始。

两种选择都授权本机只读扫描与宿主订阅评测。未明确选择时暂停。

- 程序只读扫描本机可发现、可归属的协作记录，原始日志只读；新快照和证据库在本机落盘前按规则替换可识别的明文凭据。默认观测起点为 2026 年 1 月 1 日。
- 用户当前登录的 AI 宿主订阅将处理用于语义切分与判分的对话片段、相关前情和执行证据。CLI/HTTP 在请求发出前复检，GUI 在分片写盘前复检，读取旧快照同样适用。评测会消耗宿主额度。禁止静默使用付费 API Key。
- 本地生成个人报告及经过隐私自检的 `anonymous_submission.json`。项目方只接收授权的汇总统计，用于群体研究和生成官方海报。统计包不含对话原文、摘录、文件内容、项目路径、会话标识或账号信息。匿名安装号是本机随机生成的 UUID，只有加盐哈希进入统计包，仅用于去重。删除 `~/.cache/else-human-bench/anon_install_id` 可重置。保留私有回执即可匿名撤回已提交的数据。

凭据遮蔽规则涵盖可识别的常见厂商密钥、认证头、私钥和明确的密码字段。未知形态或缺少上下文的自由文本口令可能漏检。已有旧快照仍可能含原值。本地只读检查可用 `scripts/audit_snapshot_credentials.py`，对外仅展示分类计数，勿粘贴匹配内容或上下文。

用户选定后立即在这次评测的新目录中执行对应命令。接收地址可来自配置，也可在分享授权命令上通过 `--endpoint` 指定。程序保存已选项及接收地址，同时报告接收地址是否已配置。选择模型、分片执行、校验与补跑由宿主完成。

```sh
# 选项 1
"$PY" -B scripts/submit_anonymous.py --eval-dir "$EVAL_DIR" --record-consent share_and_poster
# 选项 2
"$PY" -B scripts/submit_anonymous.py --eval-dir "$EVAL_DIR" --record-consent local_only
```

## 扫描与抽样

```sh
"$PY" -B else-human-bench --output "$SNAP_DIR"
"$PY" -B scripts/subagent_bridge.py preflight --snapshot "$SNAP_DIR" --output "$EVAL_DIR"
```

L1 和 M1–M5 对整个观测窗口全量处理。就绪状态为 `empty_or_web_only` 时，按 `stop_friendly_notice` 展示覆盖说明并结束。样本少或采集残缺时保留相应状态。

L2 默认最多切分 140 场可读会话。超出时先按各月可读会话数分配名额，再在月内按四档真人轮数（1–2、3–6、7–20、21+ 轮）以 **1、2、3.363585661、5.656854249** 加权分配。同一层内等概率抽取。复用或交接的线索只供核实，不改变入样概率。L3 默认最多抽评 555 个决策点，维内尽量均分题型名额，层内按会话分散选点。抽中一轮就判该轮的全部候选。使用 `--max-decisions` 调整点数，显式使用 `--max-episodes` 时按工作弧抽评。程序用两阶段纳入概率的倒数还原得分权重。有效题数始终计实际判定。用户要求全评时，在首次导出或 CLI 评测命令加 `--full`，取消两层限额。

## 首选轨 · 本地订阅 CLI

按预检结果执行。`recommended_track=local_cli` 时，将 `CLI_BACKEND` 设为 `local_cli_harnesses` 的首项，例如 `codex_cli` 或 `claude_cli`。预检优先列出当前宿主已登录的本地订阅 CLI。符合门槛的 L2 短会话最多三场一包，每场独立校验。其他 L2 窗口和各个 L3 决策点使用独立请求。主对话只需启动流水线、读取进度并交付报告。

```sh
"$PY" -B scripts/run_semantic_eval.py --backend "$CLI_BACKEND" --snapshot "$SNAP_DIR" --output "$EVAL_DIR" --workers 12 --continue-on-error
"$PY" -B scripts/build_report.py --eval-dir "$EVAL_DIR" --snapshot "$SNAP_DIR" --html-out "$EVAL_DIR/else-human-bench-report.html"
```

此流程使用预检确认的订阅 CLI。需要对比单条和合包时，单条组加 `--no-batch`，两组分别使用独立评估目录和语义缓存。如果校准时首选 CLI 的订阅已无法使用，按预检顺序尝试其他可用订阅 CLI。无可用 CLI 或预检直接给出 `host_subagent` 时，进入下面的 GUI 轨。

## 备选轨 · GUI 宿主原生子 Agent

1. 使用本宿主已登录的均衡主力模型，真实记录为 `JUDGE_MODEL`。禁止用 `flash_lite`、Hydrogen 等极轻档跑 L2。使用以下命令导出纯虚构的模型探针。

   ```sh
   "$PY" -B scripts/subagent_bridge.py export-canary --output "$EVAL_DIR" --judge-model "$JUDGE_MODEL"
   ```

   已校准且缓存命中时跳过探针派发。否则本轮 20 题探针共派两个子 Agent。L2 探针装载 [L2 worker 协议](references/l2_worker_prompt.md)。L3 探针仅读取该分片导出的 `worker_prompt_path` 作为判分指令，接续旧分片时沿用旧版协议。两者都读完整 `input_path`，将结果写入该分片的 `output_path`。长分片按字节翻页读到末尾。

   ```sh
   "$PY" -B scripts/subagent_bridge.py score-canary --output "$EVAL_DIR" --judge-model "$JUDGE_MODEL"
   ```

   探针未通过时更换合适的模型重新导出、执行与校准，最终展示真实校准状态。

2. 导出 L2。每个 item 是一场会话的一个窗口。符合门槛的短会话最多三条一包，其他窗口独立派发，输入 JSON 有约 38 KB 的软上限。每包只派一个 worker，使主对话只需管理分片和完成状态。做严格单条对照时，用独立评估目录并给下列命令加 `--max-items-per-shard 1`。L3 继承此设置，也可在 `import-l2-export-l3` 时显式覆写。

   ```sh
   "$PY" -B scripts/subagent_bridge.py export-l2 --snapshot "$SNAP_DIR" --output "$EVAL_DIR" --judge-model "$JUDGE_MODEL" --workers 12
   ```

   依照 L2 worker 协议派发 `shards[]`。worker 读取完整分片文件，为每个输入 `item_id` 写入一项结果，将分片的完整 `binding` 原样带回。回执示意为 `{"binding": <原对象>, "results": {"<item_id>": {"episodes": [...]}, ...}}`。绑定包含导出轮次、阶段、分片、快照摘要、裁判模型、规范版本、工作指令摘要和输入摘要。

3. 导入 L2 并导出 L3。

   ```sh
   "$PY" -B scripts/subagent_bridge.py import-l2-export-l3 --snapshot "$SNAP_DIR" --output "$EVAL_DIR" --judge-model "$JUDGE_MODEL" --workers 12
   ```

   退出码 2、状态 `needs_retry` 表示存在缺失或无效的回执。依次处理当前命令返回的 `retry_shards[]` 并重试同一导入命令。重试使用新任务的绑定。只采信当前 manifest 列出的回执；禁止把旧输出复制、重新贴标签或汇入本轮。遇 429 时停止新派发，执行当前阶段的导入以保存已验证结果，额度恢复后处理待补工作。确认存在无法恢复的缺口时可用 `--allow-partial`，将失败及缺失范围记入报告。

4. 按 `shards[]` 派发 L3 worker。读取该分片的 `worker_prompt_path`，其中的判分指令只含本分片候选所需规则和通用约束。若接续旧版分片且无该字段，使用 [旧版 L3 worker 协议](references/l3_worker_prompt.md)。每个 item 只含一个决策点的候选。正式 L3 的同一个包最多包含每场会话的一个 item，以隔离同一会话的不同决策时点。GUI worker 可看到同包的其他会话，逐条判定时只使用当前 item 的证据。回执使用相同绑定格式，`results[item_id]` 包含 `checks`。逐个候选原样回填本 item 的短编号 `candidate_id`（如 `C1`）和判定字段，题号、事件和对象由程序回填。程序按清单记录的抽样单位应用权重，决策点模式下通过校验的同弧其他点可以继续参与计分。

   ```sh
   "$PY" -B scripts/subagent_bridge.py import-l3-score --snapshot "$SNAP_DIR" --output "$EVAL_DIR" --judge-model "$JUDGE_MODEL" --host-harness "<当前宿主>" --execution-mode host_subagent --build-html
   ```

   遇 `needs_retry` 处理相应的重试分片并重新导入。状态 `partial` 时交付报告并明确列出两阶段应完成、成功、失败数量以及缺口比例。

## 交付结果与匿名撤回

展示五维画像、每维实际有效题数和有效样本量、采集及执行覆盖、裁判及校准状态，并提供本地 Markdown 与 HTML。计分 4.1 的单维有效样本量满 5 时足额计入综合分，满 8 时才显示单维得分。5 至不足 8 时展示进度，并在有综合分时说明已足额计入。历史版本按报告的原计分规则解释。通过质量门禁且有有效观测时，每维按覆盖进度折算，五维贡献之和固定除以 5。未观察到有效题的维度贡献为 0，单维得分仍显示样本不足。来源缺口不改变总分分母。探针用于排查明显异常，通过不代表跨模型可比。五维独立出分且有效题数满 50 时标为毕业。D2-C1 与 D3-C2 分别描述已发生的回应或质疑、修改反馈的质量。

若已经记录 `share_and_poster` 且接收端已配置，自动执行下列命令。若授权命令显式指定接收地址，上传时也使用同一 `--endpoint`。宿主已知当前对话语言时，随命令传入 `--interaction-language`（如 `zh-CN`），否则由程序根据本机语言选择。程序确认授权、审计匿名包、复算分数并绑定文件字节和私有回执后发送。

```sh
"$PY" -B scripts/submit_anonymous.py --file "$EVAL_DIR/anonymous_submission.json" --confirm-upload
```

收到匹配的入库回执后，程序自动取图并写入 `else-human-bench-poster.png`。交付海报本地路径、个人结果、`anonymous_submission.json` 和撤回命令。回执凭据文件只供程序读取。综合分为空时说明本次没有官方海报。上传超时或限流时可沿用同一个文件和接收地址重试。上传已经成功、取图遇到限流或服务暂不可用时，可凭原回执单独重试取图，并沿用已知的 `--interaction-language`。

```sh
"$PY" -B scripts/submit_anonymous.py --file "$EVAL_DIR/anonymous_submission.json" --fetch-poster
"$PY" -B scripts/submit_anonymous.py --file "$EVAL_DIR/anonymous_submission.json" --withdraw
```

撤回时沿用提交时的接收地址。用户选择 `local_only` 或授权时没有接收地址，交付本地结果并结束。
