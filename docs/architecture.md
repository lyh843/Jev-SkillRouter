# 架构与接口

## 研究架构

![Jev 原生置信度门控、混合技能执行与慢模型适配验证流程](architecture.svg)

[论文用矢量 PDF](architecture.pdf)

### 选择与门控

Jev 根据任务目标、当前观测和候选选项进行 System One `Choice` 判断。`choice` 是选中的选项，`probabilities` 保存各选项的概率，门控直接使用响应里的 `confidence` 作为置信度 `c`。门控阈值 `τ` 待用开发场景的回放结果确定。 [TypeSafe 官方协议](https://docs.typesafe.ai/api/system-one.md)

| Jev 的选择 | 后续处理 |
| --- | --- |
| 基础动作 | 在环境中直接执行并取得新观测 |
| 技能可执行且 `c ≥ τ` | 调用选中的技能 |
| 技能 `c < τ` 或相关但当前不可执行 | 将首选技能、它的来源环境以及当前任务目标和观测交给慢模型评估适配 |
| 显式 `gap` | 将当前任务目标和观测交给慢模型生成新技能 |

技能可跨多步运行。执行器运行程序化步骤并接收环境的新观测，在需要语义判断的节点请求模型确定对象、参数或分支，收到结果后继续运行。完成或受阻时，执行器将结果和最新观测交回 Jev。初版设计拟复用快模型处理技能内判断。

### 技能库与验收

| 字段 | 内容 |
| --- | --- |
| 名称 | 标识技能的名称 |
| 描述 | 技能的子目标、适用条件和主要限制 |
| 正文 | 可执行代码或包含按需判断节点的技能流程 |
| 来源环境 | 生成该技能的原始任务目标、观测与可用于重放的环境配置 |

慢模型利用来源环境和当前任务观测判断适配方向，可以保留原技能、提出候选，或返回受阻。候选使用与任务执行相同的技能流程，按预定义条件验收。新技能测试覆盖当前场景、保留关键特征的变体和相似但无需触发的场景。适配候选还要重放原技能已通过的代表性历史场景。通过的候选入库，失败场景和执行轨迹反馈给慢模型。 [待验证的接口与实验](TODO.md)

## 当前 Gridworld 原型

标准演示演练单步 policy 路由、首次缺口合成与回放复用。置信度门控实验用 `--threshold` 运行，在每个场景的初始路由点进行选择，随后运行至技能完成、受阻或预算耗尽。初版技能正文限于 Gridworld 的固定结构参数，技能库与来源场景留在内存中。

1. **筛选和选择。** `Router.route()` 用 `applies` 和 `finished` 筛出候选。选择器返回其中一条时，路由器调用它的 `step` 得到单步动作。选择器可以放弃，由路由器尝试基础动作。
2. **执行和报告缺口。** 环境判断动作是否合法并返回下一次观测。路由器找不到可用的下一步时，调用 `report_gap` 提交含目标和观测的 `CoverageGap`，返回代表等待的 `Decision(action=None)`。
3. **生成和回放。** 演示在两次任务之间读取队列。离线模式由确定性生成器提供规则，联调模式由慢模型提供 JSON 动作表。`synthesize()` 回放候选，通过后由演示注册到路由器。
4. **复用。** 后续场景按最新观测重新筛选和执行 policy。过桥 policy 在桥隔开当前位置和目标时适用，到达桥所在行后结束，由基础动作继续过桥。

## 代码入口

| 模块 | 接口与职责 |
| --- | --- |
| [policy.py](../skill_router/policy.py) | `Policy(name, applies, finished, step)` 描述一条可复用的单步策略 |
| [router.py](../skill_router/router.py) | `Router(select, basic_action, report_gap)` 负责选择和回退。`register(policy)` 按名称入库。`route(goal, observation)` 返回 `Decision` |
| [synthesis.py](../skill_router/synthesis.py) | `synthesize(gap, generate, replay)` 返回通过回放的候选，或返回 `None` |
| [llm.py](../skill_router/llm.py) | `LLMClient.from_env(tier, timeout)` 读取配置并为 Jev 选择 System One 协议。`choose(instructions, state, criteria)` 做封闭选项判断，返回选择及可用的概率、置信度和 token 用量。`ask_json(prompt)` 用于聊天模型生成 JSON |
| [gridworld.py](../examples/gridworld.py) | 提供命令行入口、可执行回放、网格动作，以及与快慢模型交互的逻辑 |
| [gated.py](../skill_router/gated.py) | 门控、带来源与历史的技能记录、支持受约束判断节点的多步执行器 |
| [gated_gridworld.py](../examples/gated_gridworld.py) | 网格技能解析、适配与合成、回放后入库、阈值开发集和留出对照 |

## 实现范围

- policy 库和请求队列都存在进程内存中，重启后重新开始。演示在调用方主动处理队列时请求慢模型。
- 网格观测包含完整地图。慢模型生成 `above` 和 `below` 两个条件对应的移动方向。执行器负责检查适用条件和完成条件，并从网格的四种移动中读取动作。
- 快模型辅助选择时只能返回可行动作对应的候选名称。联调中发生快模型错误时，演示切换到本地选择器并保留错误状态。
- Jev 通过 `/systemone` 接收状态和 Choice 问题，不生成聊天文本。路由与语义判断调用 `choose()`；慢模型生成候选继续调用 `ask_json()`。

运行方式、模型配置和回放场景见验证文档。[运行与验证](verification.md)
