# Jev SkillRouter

SkillRouter 用 Jev 的原生置信度为技能调用设置门控。高置信度的技能可直接执行。低置信度时，慢模型根据首选技能、来源环境与当前观测评估如何适配。Jev 明确选择 `gap` 时，慢模型为当前任务生成新技能。候选通过回放后入库。 [研究架构](docs/architecture.md#研究架构)

当前 Gridworld 原型已接入真实 Jev、可调置信度门控、多步技能执行、适配与合成回放。WorkArena++ 已完成一条真实 L2 任务的可行性试验。实现范围和已验证结果见[项目进展报告](docs/progress.md)。

## 快速开始

在仓库根目录用 Python 3.12 或以上运行。核心与 Gridworld 演示只依赖标准库。

```bash
python -m examples.gridworld
```

配置 `.env` 后可使用 `python -m examples.gridworld --live` 联调两套模型。[运行与验证](docs/verification.md)

项目文档统一在 `docs/` 维护。修改仓库前请阅读工作规范。[文档索引](docs/README.md) · [工作规范](docs/CONTRIBUTING.md)
