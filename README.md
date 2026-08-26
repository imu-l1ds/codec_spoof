# CodecSpoof - Lightning 2.6.5

使用 SpeechTokenizer 的 8 层 RVQ 离散码和预训练语言模型，对 PartialSpoof
进行 20 ms 帧级伪造定位。标签约定保持为 `0=spoof`、`1=bonafide`。

本次重构只替换训练工程层，没有替换检测模型：

- RVQ-1 使用独立语义嵌入。
- RVQ-2～8 分别嵌入，并通过可学习 softmax 权重形成声学嵌入。
- 每帧保持 `[semantic_t, acoustic_t, query_t]` 三个独立 Transformer token。
- 只在 `query_t` 位置输出该帧的二分类结果。
- 标准 LoRA 仍为 `r=32`、`alpha=64`、`dropout=0.05`、
  `target_modules=all-linear`。

Lightning 负责设备放置、混合精度、梯度累积、梯度裁剪、日志、分布式指标和
checkpoint 生命周期。项目固定 `lightning==2.6.5`，不使用 Hydra。

## 实验骨干

| `model.experiment` | 骨干 | 注意力 |
|---|---|---|
| `qwen3_causal` | Qwen3-0.6B-Base | 原生因果 |
| `qwen3_bidirectional` | Qwen3-0.6B-Base | 双向掩码对照 |
| `modernbert_large` | ModernBERT-large | 原生双向 |
| `bidirlm_0_6b_embedding` | BidirLM-0.6B-Embedding | 原生双向 |

`BidirLM-0.6B-Embedding` 的自定义实现固定到已经检查的 revision，并继续使用
`trust_remote_code=True`。

## 安装

先根据服务器 CUDA 版本安装匹配的 PyTorch 和 torchaudio，再安装项目：

```bash
python3 -m venv .venv
source .venv/bin/activate

# 使用 https://pytorch.org/get-started/locally/ 给出的 CUDA 安装命令
pip install torch torchaudio
pip install -e ".[dev,extract]"
```

## 数据

提取脚本保持独立，可继续生成三个 packed HDF5：

```bash
python extract_speechtokenizer.py \
  --root /data/PartialSpoof/database \
  --output-dir /data/PartialSpoof/database/speechtokenizer_codes \
  --splits train dev eval \
  --device cuda
```

训练数据目录应包含：

```text
train_speechtokenizer_hubert_avg.h5
dev_speechtokenizer_hubert_avg.h5
eval_speechtokenizer_hubert_avg.h5
```

HDF5 按 utterance 懒加载；每个 DataLoader worker 独立持有文件句柄。完整序列不截断，
batch 内以 `-100` 填充标签，并由 attention mask 排除 padding。

## 训练、测试和预测

默认配置为 BidirLM + BF16 + LoRA：

```bash
codec-spoof fit --config configs/train.yaml \
  --data.data_dir=/data/PartialSpoof/database/speechtokenizer_codes
```

切换对照实验只覆盖模型字段：

```bash
codec-spoof fit --config configs/train.yaml \
  --model.experiment=qwen3_causal \
  --data.data_dir=/data/PartialSpoof/database/speechtokenizer_codes
```

使用最佳 checkpoint 测试或预测：

```bash
codec-spoof test --config configs/train.yaml \
  --ckpt_path=/path/to/logs/codec_spoof/version_0/checkpoints/model.ckpt \
  --data.data_dir=/data/PartialSpoof/database/speechtokenizer_codes

codec-spoof predict --config configs/train.yaml \
  --ckpt_path=/path/to/logs/codec_spoof/version_0/checkpoints/model.ckpt \
  --data.data_dir=/data/PartialSpoof/database/speechtokenizer_codes
```

独立启动的 `test`/`predict` 进程必须传入具体 checkpoint 路径；`best` 只在持有
当前训练进程 `ModelCheckpoint` 状态的 Trainer 中有定义。

Windows 本机数据可通过同一参数传入，例如：

```powershell
codec-spoof fit --config configs/train.yaml `
  --data.data_dir='C:\Users\l1ds\datasets\PartialSpoof\database\speechtokenizer_codes'
```

`trainer.accumulate_grad_batches=16` 对应旧脚本的梯度累积。余弦调度器使用
Lightning 计算的真实 optimizer step 数，因此会正确考虑设备数、batch 数和梯度累积。

## Checkpoint 约定

LoRA 和 frozen 模式的 Lightning checkpoint 只保存可训练参数、任务层和类别权重；
冻结的基础 LLM 会根据模型 ID/revision 从 Hugging Face 重新构建。这样保留了旧项目
“不复制整套 0.6B 基础模型”的行为。`full` 模式则保存完整模型状态。

监控指标统一为 `val/macro_f1`。CSV 日志、解析后的配置和 checkpoint 位于 `logs/`。

## 验证

```bash
python .agents/skills/lightning-2-6-engineer/scripts/audit_lightning_project.py .
ruff check .
pytest
```

仓库内的 `$lightning-2-6-engineer` Skill 用于继续生成、审计和维护 Lightning
2.6.5 代码。
