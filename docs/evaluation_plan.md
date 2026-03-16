# Evaluation Plan

## 总原则

最终目标不是只让 prompt 文本看起来更像“好 prompt”，而是提升生成后的图像效果。因此 reward 与 evaluator 都拆成文本级和图像级两层。

## 文本级 reward

当前实现位置：

- [reward.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/evaluation/reward.py)

当前覆盖：

- JSON 合法性
- 只包含 `prompt` / `negative_prompt`
- prompt 长度阈值
- A/B/C 覆盖度
- 约束违规检查
- 冗余/模板化检查

输出指标：

- `json_valid_rate`
- `rule_violation_rate`
- `abc_coverage_rate`
- `template_rate`

## 图像级 reward

抽象接口位置：

- [interfaces.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/generation/interfaces.py)

当前接口：

- `ImageGenerator`
- `OCRJudge`
- `VLMJudge`
- `CompositionJudge`

当前 mock 输出字段：

- `scene_richness`
- `text_position_reasonableness`
- `text_renderability_readability`
- `keyword_carrier_match`
- `ip_consistency`
- `composition_quality`
- `random_text_rate`

默认高权重字段：

- `text_position_reasonableness`
- `text_renderability_readability`

对应你的核心诉求：

- 文字位置合理性
- 文字可渲染性 / 可读性

## 模型对比流程

统一 evaluator 位置：

- [evaluator.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/evaluation/evaluator.py)

当前支持：

- `baseline`
- `sft`
- `randopt`

输出聚合指标：

- 文本侧：`json_valid_rate`、`rule_violation_rate`、`abc_coverage_rate`、`template_rate`
- 图像侧：`ocr_hit_rate`、`keyword_hit_rate`、`carrier_match_rate`、`random_text_rate`、`ip_violation_rate`
- 综合：`mean_text_reward`、`mean_image_reward`、`mean_total_reward`

## 真实接入建议

1. 用真实 Z-Image 接口替换 `MockImageGenerator`
2. 用真实 OCR 服务替换 `MockOCRJudge`
3. 用 VLM 评分器替换 `MockVLMJudge`
4. 用布局/构图模型替换 `MockCompositionJudge`
5. 根据离线人工标注样本重新标定 reward 权重
