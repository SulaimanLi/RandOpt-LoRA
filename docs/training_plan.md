# Training Plan

## 目标

在固定 system prompt 不变的前提下，训练一个更稳定输出标准 JSON、且更擅长中文文生图提示词组织的 Qwen/Qwen3.5-9B 专用模型。

## Stage 1: SFT-LoRA

当前实现位置：

- [sft.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/training/sft.py)
- [preparation.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/dataset/preparation.py)

设计原则：

- 不做全参数微调
- 固定 system prompt
- 训练样本采用聊天格式 `system + user JSON + assistant JSON`
- LoRA target modules 默认对齐 Qwen 系常见注意力投影层

当前 dry-run 行为：

- 检查 `train/val` 数据是否存在，不存在则自动准备
- 检查 `torch / transformers / peft / trl / datasets` 是否可用
- 若依赖不足或 `dry_run=true`，产出 `outputs/sft/mock_adapter.json`

后续接真实训练时：

1. 安装 `pip install -e '.[train,config]'`
2. 将 `configs/*.json` 中 `sft.dry_run` 改为 `false`
3. 确认 `sft.base_model_name` 指向真实 Qwen/Qwen3.5-9B checkpoint
4. 使用真实 train/val JSONL
5. 根据显存调整 batch size、gradient accumulation、max sequence length

## Stage 2: LoRA-space RandOpt

当前实现位置：

- [search.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/randopt/search.py)
- [reward.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/evaluation/reward.py)

设计原则：

- 只在 LoRA adapter 空间做 candidate 采样
- 不做全参数扰动
- reward 由文本级和图像级组成
- top-k candidate 保留，导出最优 adapter

当前 mock 行为：

- 生成 mock candidate adapter metadata
- 使用 mock predictor + reward pipeline 评估
- 输出 `leaderboard.json`、`sample_rewards.jsonl`、`best_adapter.json`

## 资源与风险

- 当前无真实数据，SFT 只能做框架验证
- 当前无真实图像评测器，RandOpt 的 reward 只做接口对齐
- 当前无真实 9B 权重，不能验证显存和吞吐

## 下一步建议

1. 先补一批小规模高质量参考样本，至少覆盖 `A_show/B_ignore` 两种主分布。
2. 接入真实图像生成与 OCR/VLM judge 前，先让 mock 数据结构和日志字段稳定。
3. 真正启训前，优先在 0.5k 到 2k 条数据上做 SFT sanity check，再进入 RandOpt。
