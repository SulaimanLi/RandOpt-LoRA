# TODO For Real Integration

## 需要你后续补充的真实资源

- 真实 system prompt 文件
- 用户输入样本
- 高质量参考输出
- 历史模型输出
- Z-Image 生图接口
- OCR / VLM / 构图评测模块
- 可用的 Qwen/Qwen3.5-9B 基座或 LoRA adapter

## 优先替换的模块

### 1. system prompt

- 配置项：`paths.system_prompt_path`
- 相关代码：[system_prompt.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/utils/system_prompt.py)

### 2. 原始数据接入

- 原始样本读取与组装：[preparation.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/dataset/preparation.py)
- 若你的原始格式不是当前 JSONL，需要修改 `coerce_eval_sample`

### 3. 自动标注器

- 当前规则标注器：[auto_annotator.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/annotation/auto_annotator.py)
- 后续可以替换为：
  - 规则 + LLM 混合标注
  - 规则 + 人工审核

### 4. 参考输出补齐器

- 当前占位实现：[reference_builder.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/dataset/reference_builder.py)
- 当你有真实参考输出后，可以只保留缺失时 fallback

### 5. 真实训练后端

- 当前 SFT 骨架：[sft.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/training/sft.py)
- 需要你确认：
  - base model 名称或本地路径
  - tokenizer chat template 兼容性
  - LoRA target modules 是否适合 Qwen3.5-9B

### 6. 真实推理后端

- 当前推理入口：[service.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/inference/service.py)
- 当前 predictor 工厂：[predictor.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/inference/predictor.py)

### 7. 图像级 reward 与 evaluator

- 抽象接口：[interfaces.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/generation/interfaces.py)
- 脚本生成器：[script_generator.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/generation/script_generator.py)
- reward 汇总：[reward.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/evaluation/reward.py)
- 模型对比：[evaluator.py](/Users/lslm/Projects/RandOpt-LoRA/src/randopt_lora/evaluation/evaluator.py)

## 配置中最可能需要修改的字段

- `paths.system_prompt_path`
- `data.source_mode`
- `data.source_jsonl`
- `sft.base_model_name`
- `sft.dry_run`
- `inference.predictor_type`
- `inference.adapter_path`
- `generation.backend`
- `generation.script_path`
- `generation.script_workdir`
- `randopt.base_adapter_path`

## 现有 mock 实现列表

- mock 数据生成：`dataset/mock_data.py`
- mock 参考输出：`dataset/reference_builder.py`
- mock predictor：`inference/predictor.py`
- mock image generator / judges：`generation/interfaces.py`
- 脚本模板生成器：`scripts/mock_image_generator_script.py`
- mock SFT adapter：`training/sft.py`
- mock RandOpt candidate sampler：`randopt/search.py`
