# 运行与验证

新版置信度门控可在仓库根目录运行：

```bash
python -m examples.gridworld --threshold 0 0.25 0.5 0.75 1
python -m examples.gridworld --live --threshold 0 0.25 0.5 0.75 1
python -m unittest discover -s tests -v
```

`--threshold` 接受一个或多个 `[0, 1]` 内的有限数值，使用 Jev 原生置信度。阈值排名只使用所有阈值都有可评分结果的共同开发场景，依次比较成功数、直接执行失败数、慢模型调用数和阈值大小。输出的 `threshold_selection_cases` 是共同场景数。留出集用选定阈值评估，并包含关闭软门控的对照。共同场景数为零时，仅运行留出基线。适用条件检查在所有组生效。省略 `--live` 使用确定性模拟，省略 `--threshold` 进入标准演示。

`python -m examples.gated_gridworld --live --gap-audit --threshold 0.5` 单独跑两个缺口案例，并开启通道能力检查。[阈值与缺口结果](research/2026-12-01-confidence-gate/README.md)

已配置 `workarena` 环境和实例池时，可用 `conda run --no-capture-output -n workarena python -m examples.workarena_pilot --seed 42 --hybrid` 运行 L2 保修日期检索。省略 `--hybrid` 走固定字段的纯代码流程。

在仓库根目录运行命令，使用 Python 3.12 或以上版本。

本页命令验证当前 Gridworld 原型和已有研究实验。原生置信度门控、低置信度适配与历史回归待实现和评估。 [最新架构](architecture.md#研究架构) · [研究 TODO](TODO.md#实验)

## 离线演示

```bash
python -m examples.gridworld
```

演示自带断言，使用确定性选择器和生成器。地图中的 `S` 是起点，`G` 是目标，`~` 是不可通行的水，`=` 是桥。

| 场景 | 验证条件 |
| --- | --- |
| 首次遇到河流 | 基础动作走 1 步后等待，并提交 1 次补充请求 |
| 候选回放 | 在触发缺口的位置和上下翻转的地图上，候选参与决策并到达目标。在直路地图上，基础动作独立到达目标 |
| 留出地图 | 改变桥的位置和行进方向。基础动作单独运行会卡住，复用通过回放的 policy 后到达目标，新增补充请求为 0 |
| 直路地图 | 基础动作走 4 步到达目标，policy 未参与 |

## 双模型联调

将 `.env.example` 复制为 `.env`，分别为快慢模型填写 API Key、API 根地址和模型 ID。两组可以使用不同服务商。进程环境变量优先于仓库根目录的 `.env`。模板只记录变量名，实际凭据放在本地。[配置模板](../.env.example)

| 配置 | 用途 |
| --- | --- |
| `FAST_LLM_API_KEY`、`FAST_LLM_BASE_URL`、`FAST_LLM_MODEL` | Jev 从受约束选项中选择 policy 或基础动作 |
| `SLOW_LLM_API_KEY`、`SLOW_LLM_BASE_URL`、`SLOW_LLM_MODEL` | 根据覆盖缺口生成候选动作规则 |

两组均使用服务商提供的 HTTPS API 根地址。`BASE_URL` 只有域名时默认使用 `/v1`，已有服务商路径时保留该路径。Jev 使用 **TypeSafe System One**：模型 ID 最后一段以 `jev-` 开头时，客户端自动使用 `/systemone`，发送 `state` 和 `questions`，解析 Choice、概率和置信度。也可显式提供以 `/systemone` 结尾的地址。已有 `/chat/completions` 或 `/systemone` 后缀会先归一化。[TypeSafe 官方协议](https://docs.typesafe.ai/api/system-one.md)

普通聊天模型仍使用 `/chat/completions`。慢模型需要生成 JSON 动作表，应配置支持文本生成的聊天模型。Jev 的封闭选项判断不能代替这一步。协议错误不通过更换输出 token 上限或启用流式请求解决。[OpenAI API 文档](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)

```bash
python -m examples.gridworld --live
```

慢模型请求或候选回放失败时，命令报告错误并退出。快模型失败时，演示用本地选择器跑完地图，再以非零状态退出。判断双模型联调是否通过时，应同时检查退出状态与场景输出。

## 已记录的联调结果

离线演示通过。一次真实 API 联调中，慢模型约 3 秒返回候选，回放通过后在留出地图上走 8 步抵达目标，新增补充请求为 0。该次联调中的快模型调用超时，单独重试收到 HTTP 502，地图由本地选择器接管完成。

2026-11-29 重跑时，离线演示退出码为 0。两次真实联调中慢模型均返回了能通过当前回放的候选，快模型均返回 HTTP 502。地图由本地选择器接管，命令均以状态 1 退出。[联调日志和扩展实验](research/2026-11-29-todo/README.md)

2026-11-30 修正 Jev 协议后，真实双模型演示退出码为 0。慢模型约 2.36 秒生成候选，Jev 约 0.53 秒返回有效选择，留出地图 8 步到达且新增补充请求为 0，无本地回退。当前配置版本与 1.13.0 都已取得原生 Choice 响应。[排查与补充实验](research/2026-11-30-jev-protocol/README.md)

## 协议回归与路由对照

```bash
python -m unittest discover -s tests -v
python -m examples.todo_study
python -m examples.todo_study --model BOTH
```

前两条离线运行。最后一条同时加载 `FAST` 与 `SLOW`，在同一批地图和模拟工单上比较真实 Jev、通用 LLM、本地规则和描述相似度；也可用 `--model FAST` 或 `--model SLOW` 单独运行。模型错误原样记为失败，不回退替换该组结果。输出包含逐例轨迹、耗时、可用的 token 用量，以及 Jev 的概率和置信度。空候选场景由共享路由器处理，不计为模型调用。当前测试规模和结论边界见实验报告。

路由记录中的 `probabilities` 和 `confidence` 来自 Jev 原生响应。在当前 Gridworld 演示里，置信度用于日志，实际动作仍由 `choice` 决定。 [当前选择器](../examples/gridworld.py#L139)

## DeepSeek low/high 路由对照

`SLOW_LLM_*` 配置为 DeepSeek 时，在仓库根目录运行：

```bash
python -m examples.deepseek_routing
```

该实验复用八场景路由测试，固定模型和输入，显式发送 `reasoning_effort=low` 或 `high`，按轮次交替两组顺序，共三轮。每轮每组有六次实际模型调用，另两个场景由共享路由器处理。默认配置和 `.env` 不被修改。输出包含逐例轨迹、模型耗时、input/output token，以及服务报告的推理和缓存 token 计数；不保存模型推理文本。`reasoning_tokens` 已包含在输出 token 中，不能相加计费。[DeepSeek 官方参数](https://api-docs.deepseek.com/guides/thinking_mode)

2026-11-30 的实验中，两组实际选择均为 18/18 正确，low/high 中位请求耗时分别为 2.784/3.341 秒，输出 token 分别为 7552/10449。[报告与原始结果](research/2026-11-30-deepseek-low/README.md)
