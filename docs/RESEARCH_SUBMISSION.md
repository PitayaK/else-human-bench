# 研究回传协议

开始读日志或运行评测前，用户须按[评测 Skill](../skills/else-human-bench/SKILL.md) 开头所列选项明确选择是否回传匿名统计。程序在本地生成个人结果与可核查的 `anonymous_submission.json`。经前置授权的统计包可用于群体研究和生成官方分享海报。

## 前置授权与上传

用户明确选择后，在评测目录中执行对应命令。

```sh
python3 -B scripts/submit_anonymous.py --eval-dir "$EVAL_DIR" --record-consent share_and_poster
python3 -B scripts/submit_anonymous.py --eval-dir "$EVAL_DIR" --record-consent local_only
```

每次评测只记录一个选项。`.research-consent.json` 以 `0600` 权限保存本次选择、告知版本、接收地址、授权时间和分享时的私有回执凭据。发行版从 `config/submission.json` 读取默认接收地址。开发和测试可通过 `--endpoint` 或环境变量 `ELSE_HUMAN_BENCH_ENDPOINT` 显式指定地址，授权会绑定所选接收端。

评测结束时，已授权分享且保存了接收地址的流程自动执行上传。若授权时通过 `--endpoint` 指定接收端，上传时也传同一地址。

```sh
python3 -B scripts/submit_anonymous.py --file "$EVAL_DIR/anonymous_submission.json" --confirm-upload
```

程序核验前置授权、接收地址、隐私、字段和数学校验，再把实际发送的文件字节绑定到本地私有回执。`local_only` 会拒绝上传。授权记录的接收地址为空时，结果保留在本地。发送超时或遇到 `429` 时，沿用同一包、接收地址和回执重试。

独立使用 CLI 的开发者可在没有前置授权记录时走手动流程。先对同一文件和接收端执行 `--preview`，用户确认后执行 `--confirm-upload`。预览绑定文件字节、接收地址和告知版本，变动时须重新预览和确认。

## 取图与撤回

前置授权为 `share_and_poster` 时，成功上传后会自动领取 `else-human-bench-poster.png`。宿主可传入 `--interaction-language`，缺省时使用本机语言。私有回执文件存放在统计包旁，供上传器读取。保留 `anonymous_submission.json` 和对应本地回执，可单独重试取图或撤回，必要时附提交时使用的 `--endpoint`。

```sh
python3 -B scripts/submit_anonymous.py --file "$EVAL_DIR/anonymous_submission.json" --fetch-poster
python3 -B scripts/submit_anonymous.py --file "$EVAL_DIR/anonymous_submission.json" --withdraw
```

取图发送 `GET /v1/submissions/:submissionId/poster`，撤回发送 `DELETE /v1/submissions/:submissionId`。两者都需要上传时的 `Authorization: Bearer`。不存在或凭据不匹配时返回 `404`。无综合分时，取图返回 `409 poster_unscored`。取图遇到 `429` 或 `503` 时，可用 `--fetch-poster` 沿用原回执重试。撤回成功后用 `200` 和匹配的 `submission_id` 确认删除。

前置授权流程从原目录的私有回执读取已提交的编号，重建本地统计包后仍可撤回原提交。手动预览流程靠原始统计包字节找到对应回执。

## 数据范围和测量口径

| 数据组 | 保留的内容 |
| --- | --- |
| 提交信息 | 一次提交的随机编号、格式和测量版本、可选的抽样口径版本、观察窗口月份和实际跨度、可选的安装去重哈希 |
| 评测器 | 公开宿主和规范化模型标签、推理档、执行方式、校准状态和探针汇总 |
| 协作行为 | 工作片段与事件的实测及加权计数、十二题实测及加权档位、权重平方和、覆盖及执行状态 |
| 使用统计 | 已观测的 M1–M5 汇总及其分母，含 M1 客户端汇总和 Token 记录覆盖 |

一份提交及其重试复用同一个编号。匿名安装号由本机随机生成，统计包只带盐化 SHA-256。它不读取硬件或账号信息，删掉 `~/.cache/else-human-bench/anon_install_id` 即可重置。CLI 生成包时可用 `--no-install-id` 省略该标识。包含去重哈希的完整统计包在落盘前通过契约校验与隐私自检。

因缺少证据而未知的值使用 `null`，观察到零使用 `0`。十二题三档实测次数相加得到实际样本量。加权档位和权重平方和供客户端与服务端按[评分规范](L3_RUBRIC_AND_SCORING.md)复算有效样本量、分数与覆盖门禁。生成 3.0 统计包需要对应的 `--snapshot` 和其中的 M1 统计。

回传格式 3.0 沿用原字段。`bench_versions` 中的 L2 和 L3 规则 3.1 对应计分 4.0 或 4.1。4.0 的足额计入线和展示线均为 8；4.1 的足额计入线为 5，展示线仍为 8。单题型在维内的权重封顶仍为 8。两版统计包必须包含五维折算贡献，未观测维度的 `credit_score_pct` 为 0，`raw_score_pct` 为空。`source_blind_spot` 一律为 false，`blind_spot_dimensions` 为空数组。来源信息只在覆盖统计中保留。历史计分 3.0 包仍按原规则验证，不能以旧版豁免减少新版总分分母。

已有抽样口径标记的报告通过 `submission_meta.bench_versions.sampling_design_version` 回传该标记。旧报告缺少标记时省略该字段，按未知口径统计。

抽样口径 v4、v5 在 `capability_profile.coverage.sampling.episodes.unit` 标明 L3 的计数单位。`decision_point` 表示决策点，`work_arc` 表示工作弧。同一份包中，`episodes` 的四个计数、各维度的可评和抽中计数，以及 `execution` 的 L3 应评、完成和失败计数均使用该单位。`episodes.limit` 记录已知的抽样上限，`null` 表示全判时无上限，旧报告未记录时省略。版本 1–3 和未记版本的无单位历史包照常接收。版本 5 的会话线索、平衡计数、分散抽点的起点、单场权重占比和评测用量不加入匿名包。

客户端与接收端逐项核对 `coverage.execution` 和 `coverage.sampling`。L2 以 `sampling.sampled_sessions` 对应应评数、`completed_sessions` 对应完成数。L3 使用 `sampling.episodes.selected_episodes` 和 `completed_episodes`。两处都有观测值时必须一致。执行侧缺少计数时使用对应的抽样计数，有应评数和完成数即可复算失败数与失败率。任一阶段失败率严格超过 30% 时不出综合分，即使 `execution` 为空对象。覆盖计数、抽样单位、上限或失败率冲突会被接收端拒收，内部诊断码为 `invalid_coverage`。

回传协议排除原始对话、文件内容、路径、会话标识及问卷答案。见[机器可读字段规范](research-submission.schema.json)及四份虚构样例，[完整覆盖](../tests/fixtures/research/complete.json)、[采集缺口](../tests/fixtures/research/partial.json)、[覆盖折算](../tests/fixtures/research/provisional.json)、[执行缺口](../tests/fixtures/research/execution_degraded.json)。

## 与接收服务对接

- 请求使用 `POST /v1/submissions`，正文是与私有回执绑定的 UTF-8 JSON 字节。
- 请求头包含 `Content-Type: application/json`、`X-Bench-Schema-Version: 3.0`、`X-Bench-Consent-Version: research-v1`，以及本地生成的私有 `Authorization: Bearer` 凭据。
- 新写入使用 HTTP 201，已写入的同内容重试使用 HTTP 200。两者返回同样的 `status: accepted`、`submission_id` 和 `payload_sha256`。摘要针对收到的正文字节。
- 相同编号携带不同内容或凭据时返回 `409`。结构、覆盖或评分复算不一致时返回 `422`。客户端用提交编号和内容摘要核对成功回执。

旧版统计包可供本地查看。官方上传使用 3.0 格式。调试接收服务可使用精确的本机回环地址。正式接收使用 HTTPS。
