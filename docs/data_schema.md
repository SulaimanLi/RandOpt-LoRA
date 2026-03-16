# Data Schema

本文档描述当前工程使用的统一数据契约。所有 schema 均使用 dataclass + 显式校验实现，支持 JSON / JSONL 导入导出。

## 1. 用户输入样本 `UserInputSample`

- `sample_id`: 样本唯一 ID
- `user_request`: 原始用户消费 JSON，保留最大自由度
- `summary`: 面向训练和规则的简要描述
- `keywords`: 关键词列表
- `style_hint`: 风格提示
- `language`: 默认 `zh-CN`
- `source`: 数据来源
- `metadata`: 扩展字段

约束：

- `sample_id`、`summary`、`source` 非空
- `user_request` 必须是非空映射
- `keywords` 去重后保留非空字符串

## 2. 模型目标输出 `PromptOutput`

- `prompt`: 正向提示词
- `negative_prompt`: 负向提示词

约束：

- 仅允许这两个字段
- `prompt` 必填且非空
- `negative_prompt` 必须是字符串，可以为空字符串

## 3. A/B/C 结构化标注 `ABCStructuredAnnotation`

### A. keywords 显示决策

- `keyword_display_mode`: `A_show` / `B_ignore`
- `keyword_display_reason`: 决策原因

### B. 天然文字载体 `natural_text_carriers`

每个 `NaturalTextCarrier` 包含：

- `carrier_type`
- `carrier_position`
- `suggested_text`
- `font_style`
- `reason`

### C. 无文字区域 `clean_no_text_regions`

每个 `CleanNoTextRegion` 包含：

- `region_name`
- `reason`

### 元信息

- `difficulty_bucket`: `easy` / `medium` / `hard`
- `quality_flags`: 质量标记列表
- `source`: 标注来源
- `low_confidence`: 是否低置信度

注意：

- A/B/C 不是单标签三分类
- `natural_text_carriers` 和 `clean_no_text_regions` 都是多值结构

## 4. 训练样本 `TrainingSample`

- `sample_id`
- `user_input`
- `target_output`
- `annotation`
- `split`: `train` / `val` / `test`
- `messages`: 聊天格式消息列表
- `system_prompt_path`
- `metadata`

说明：

- `messages` 默认是 `system -> user -> assistant`
- `assistant` 内容严格为目标 JSON 字符串

## 5. 评测样本 `EvaluationSample`

- `sample_id`
- `user_input`
- `reference_output`: 可为空
- `annotation`: 可为空
- `tags`
- `metadata`

用途：

- 离线评测
- mock 数据源
- RandOpt reward 采样集

## 6. RandOpt reward 结果 `RandOptRewardResult`

- `sample_id`
- `candidate_id`
- `adapter_path`
- `text_reward`
- `image_reward`
- `total_reward`
- `metric_scores`
- `notes`
- `metadata`

其中 `metric_scores` 当前默认包含：

- 文本级：`json_validity`、`strict_keys_only`、`prompt_length`、`abc_coverage`、`constraint_satisfaction`、`non_redundancy`
- 图像级：`ocr_hit_rate`、`keyword_hit_rate`、`random_text_rate`、`text_renderability_readability`、`scene_richness`、`text_position_reasonableness`、`keyword_carrier_match`、`ip_consistency`、`composition_quality`

## 7. 运行配置 `RuntimeConfig`

顶层字段：

- `project_name`
- `seed`
- `paths`
- `data`
- `sft`
- `reward`
- `randopt`
- `evaluation`
- `inference`
- `notes`

关键子配置：

- `PathConfig`: 数据目录、输出目录、`system_prompt_path`
- `DataConfig`: 数据来源模式、样本上限、split 比例
- `SFTConfig`: LoRA 参数、训练超参、dry-run 开关
- `RewardConfig`: 文本 reward 与图像 reward 权重
- `RandOptConfig`: 迭代数、candidate 数、top-k、LoRA-space 扰动规模
- `EvaluationConfig`: 模型对比列表、评测输出路径
- `InferenceConfig`: predictor 类型、adapter 路径、生成长度
- `GenerationConfig`: 图像生成后端类型、脚本路径、脚本工作目录、生成输出目录、超时与 fallback 策略

## JSONL 约定

- 一行一个 JSON object
- 当前已支持一个原始样例 schema：`key_consumption_scenarios` + `key_commodities` + `keywords`
- mock 数据默认导出到 [data/mock/mock_eval_samples.jsonl](/Users/lslm/Projects/RandOpt-LoRA/data/mock/mock_eval_samples.jsonl)
- 中间标注样本导出到 [data/intermediate/annotated_samples.jsonl](/Users/lslm/Projects/RandOpt-LoRA/data/intermediate/annotated_samples.jsonl)
- 训练集导出到：
  - [data/processed/train.jsonl](/Users/lslm/Projects/RandOpt-LoRA/data/processed/train.jsonl)
  - [data/processed/val.jsonl](/Users/lslm/Projects/RandOpt-LoRA/data/processed/val.jsonl)
  - [data/processed/test.jsonl](/Users/lslm/Projects/RandOpt-LoRA/data/processed/test.jsonl)

### `key_consume` raw schema 映射

- `key_consumption_scenarios` -> 场景线索，参与 summary/style/carrier 推断
- `key_commodities` -> 主体商品列表，参与 summary 和 reference prompt 构造
- `keywords` -> 自动归一化成 `list[str]`
- 该 schema 会自动打上 `metadata.input_schema = "key_consume_v1"`
