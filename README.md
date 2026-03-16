# RandOpt-LoRA Prompt Scaffold

面向中文生图提示词生成任务的工程骨架，目标模型为 `Qwen/Qwen3.5-9B`，优化路线固定为：

- Stage 1: `SFT-LoRA`
- Stage 2: `LoRA-space RandOpt`

当前仓库优先解决“没有正式数据、没有正式评测、没有正式训练环境时，先把工程跑通”。因此所有关键模块都支持 mock / dry-run，并且保留了清晰的真实集成边界。

## 项目特性

- 固定 `system prompt` 输入，路径不可用时自动回退到 placeholder，并在日志中明确提示。
- 统一 schema 覆盖用户输入、模型输出、A/B/C 结构化标注、训练样本、评测样本、RandOpt reward、运行配置。
- mock 数据生成、自动标注、预处理、SFT 训练、推理、reward、评测、RandOpt 搜索全链路可跑通。
- 依赖缺失时默认 graceful fallback；真实依赖齐全后可接 `transformers + peft + trl` 后端。

## 目录结构

```text
configs/
data/
  raw/
  intermediate/
  processed/
  mock/
docs/
outputs/
scripts/
src/randopt_lora/
  annotation/
  dataset/
  evaluation/
  generation/
  inference/
  randopt/
  training/
  utils/
tests/
```

## 快速开始

环境要求：

- Python 3.11+
- 当前仓库默认不强依赖第三方包；真实训练时再安装可选依赖

建议先跑 mock 链路：

```bash
python3 scripts/build_mock_data.py --config configs/project.mock.json --count 12
python3 scripts/prepare_dataset.py --config configs/project.mock.json
python3 scripts/train_sft.py --config configs/project.mock.json
python3 scripts/run_infer.py --config configs/project.mock.json --model-variant randopt
python3 scripts/run_eval.py --config configs/project.mock.json
python3 scripts/run_randopt.py --config configs/project.mock.json
python3 -m unittest discover -s tests -v
```

如果要直接用你刚补的样例：

```bash
python3 scripts/prepare_dataset.py --config configs/project.key_consume.json
python3 scripts/train_sft.py --config configs/project.key_consume.json
python3 scripts/run_eval.py --config configs/project.key_consume.json
```

如果你想直接调用本地脚本做“生图”而不是 HTTP：

```bash
python3 scripts/run_eval.py --config configs/project.key_consume.script.json
```

默认示例脚本是 [mock_image_generator_script.py](/Users/lslm/Projects/RandOpt-LoRA/scripts/mock_image_generator_script.py)，后续你只需要把 `generation.script_path` 换成自己的脚本路径，并遵守这个约定：

- 输入参数：`--request-json <path>`、`--output-json <path>`
- request JSON 至少包含 `output_image_path`、`prompt_output`、`user_input`
- 脚本写回 output JSON，至少包含 `image_path`

## mock 模式下可运行内容

- `build_mock_data.py`: 生成 mock 用户输入、参考输出、A/B/C 标注
- `prepare_dataset.py`: 自动补注释、补参考输出、切分 train/val/test、输出统计
- `train_sft.py`: 依赖缺失时执行 dry-run，产出 `outputs/sft/mock_adapter.json`
- `run_infer.py`: 固定 system prompt，输出严格 `{"prompt","negative_prompt"}`
- `run_eval.py`: 比较 `baseline / sft / randopt`
- `run_randopt.py`: 在 LoRA-space mock candidate 上执行随机搜索和 top-k 选择
- `configs/project.key_consume.json`: 直接读取 [key_consume.jsonl](/Users/lslm/Projects/RandOpt-LoRA/data/key_consume.jsonl)
- `configs/project.key_consume.script.json`: 使用本地脚本调用版生图接口

## 真实接入时怎么做

- 替换 `data/raw` 或 `data/mock` 中的 mock JSONL 为真实样本。
- 将 `configs/*.json` 中的 `system_prompt_path` 改为真实可访问路径。
- 安装可选依赖：`pip install -e '.[train,config]'`
- 用真实 `ImageGenerator / OCRJudge / VLMJudge / CompositionJudge` 替换 mock 实现。
- 如果使用本地脚本生成图片，优先改 `generation.backend=script` 和 `generation.script_path`。
- 将 `InferenceService` 的 `predictor_type` 切为 `transformers`，并提供真实 base model 与 adapter。

详细说明见：

- [docs/data_schema.md](/Users/lslm/Projects/RandOpt-LoRA/docs/data_schema.md)
- [docs/training_plan.md](/Users/lslm/Projects/RandOpt-LoRA/docs/training_plan.md)
- [docs/evaluation_plan.md](/Users/lslm/Projects/RandOpt-LoRA/docs/evaluation_plan.md)
- [docs/todo_real_integration.md](/Users/lslm/Projects/RandOpt-LoRA/docs/todo_real_integration.md)
