# 架构演进

以下按会话中对外展示的图稿顺序排列。前五张 SVG 由会话中的源码和修订记录恢复，第六张是仓库当前主图。 [当前架构与接口](../architecture.md)

## 01 Gridworld 原型

路由器逐步筛选并执行 policy。卡住后记录目标与观测，慢模型在两局之间生成动作表，通过固定回放后入库。 [SVG](01-gridworld.svg)

![Gridworld 原型的执行和策略补充流程](01-gridworld.svg)

## 02 技能生成与测试反馈

按原始草图重画研究架构。Jev 从基础动作和已有技能中选择。缺少适用技能时，慢模型根据观测生成候选技能和测试环境，测试失败的结果返回慢模型。 [SVG](02-test-feedback.svg)

![候选技能与测试环境进入验证反馈循环](02-test-feedback.svg)

## 03 固定环境规则

明确慢模型基于现场观测构造测试场景，场景继续使用已有环境规则。 [SVG](03-fixed-environment-rules.svg)

![沿用已有环境规则的场景生成](03-fixed-environment-rules.svg)

## 04 混合技能执行

引入多步执行器，程序化步骤在本地执行，遇到语义判断节点时按需调用快模型，完成或受阻时将控制权交回 Jev。候选通过预定义条件验收。 [SVG](04-hybrid-execution.svg)

![本地执行和按需语义判断的混合技能架构](04-hybrid-execution.svg)

## 05 英文论文排版

将混合技能架构重排为英文论文通栏图，左侧为任务执行，右侧为技能生成和验证。 [SVG](05-paper-layout.svg)

![置信度门控加入前的英文论文架构图](05-paper-layout.svg)

## 06 置信度门控与技能适配

Jev 用原生 `confidence` 为技能调用设阈值。高置信度时直接调用，低置信度时携带首选技能、来源环境和当前任务上下文请求适配，显式 `gap` 请求生成新技能。适配验收增加历史场景回归。 [当前 SVG](../architecture.svg) · [论文 PDF](../architecture.pdf)

![当前置信度门控与技能适配架构](../architecture.svg)

后续 Gridworld 门控实验还检查技能能否在当前环境执行，相关但当前不可执行的候选也会进入适配分支。这项条件已写入当前架构说明，主图的门控标签突出置信度阈值。 [架构说明](../architecture.md#选择与门控) · [门控实验](../research/2026-12-01-confidence-gate/README.md#阈值实验口径)
