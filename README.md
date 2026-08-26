# CodecSpoof

使用 SpeechTokenizer 的 8 层 RVQ 离散码本进行 PartialSpoof 20 ms 帧级伪造定位。
模型输入为 `[B, T, 8]`，输出为 `[B, T, 2]`，标签约定为 `0=spoof`、`1=bonafide`。

## 模型结构

- RVQ-1 使用独立语义嵌入。
- RVQ-2～8 分别嵌入后，通过可学习 softmax 权重求和得到声学嵌入。
- 每帧依次构造 `[semantic_t, acoustic_t, query_t]` 三个独立 Transformer token。
- 只在 `query_t` 位置输出该帧的二分类结果。
- 默认使用标准 LoRA：`r=32`、`alpha=64`、`dropout=0.05`、`target_modules=all-linear`。

可选骨干：

| `--experiment` | 骨干 | 注意力 |
|---|---|---|
| `qwen3_causal` | Qwen3-0.6B-Base | 原生因果 |
| `qwen3_bidirectional` | Qwen3-0.6B-Base | 双向掩码对照 |
| `modernbert_large` | ModernBERT-large | 原生双向 |
| `bidirlm_0_6b_embedding` | BidirLM-0.6B-Embedding | 原生双向 |

## Linux 环境

建议使用 Python 3.10 或更高版本。先根据服务器 CUDA 版本安装匹配的 PyTorch 和 torchaudio，再安装其余依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate

# 按 https://pytorch.org/get-started/locally/ 选择与CUDA匹配的命令
pip install torch torchaudio
pip install -r requirements.txt
```

`BidirLM-0.6B-Embedding` 使用 Hugging Face 自定义模型代码，需要 Transformers 5.x。代码中已经固定经过检查的模型revision，并启用 `trust_remote_code=True`。

## 数据目录

原始 PartialSpoof 应满足：

```text
/data/PartialSpoof/database/
├── train/
│   ├── train.lst
│   └── con_wav/*.wav
├── dev/
│   ├── dev.lst
│   └── con_wav/*.wav
├── eval/
│   ├── eval.lst
│   └── con_wav/*.wav
└── segment_labels/
    ├── train_seglab_0.02.npy
    ├── dev_seglab_0.02.npy
    └── eval_seglab_0.02.npy
```

所有路径均通过 `pathlib` 处理，可使用Linux绝对路径、相对路径或带 `~` 的路径。代码中不包含Windows用户目录。

## 提取全部离散码本

```bash
python extract_speechtokenizer.py \
  --root /data/PartialSpoof/database \
  --output-dir /data/PartialSpoof/database/speechtokenizer_codes \
  --splits train dev eval \
  --device cuda
```

脚本会从 `OpenMOSS-Team/SpeechTokenizer` 下载官方 `speechtokenizer_hubert_avg` 配置和权重。原始音频不会被截断或补齐；若离散码帧数与20 ms标签帧数不同，程序会直接报错。

输出文件：

```text
speechtokenizer_codes/
├── train_speechtokenizer_hubert_avg.h5
├── dev_speechtokenizer_hubert_avg.h5
└── eval_speechtokenizer_hubert_avg.h5
```

HDF5包含 `codes [8,total_frames]`、`labels`、`offsets` 和utterance元数据。已经在其他机器完成提取时，只需把这三个HDF5文件复制到Linux服务器，不需要再次复制原始音频。

## 训练

以3090 24GB上的BF16 LoRA为例：

```bash
python train_partialspoof.py \
  --experiment bidirlm_0_6b_embedding \
  --data-dir /data/PartialSpoof/database/speechtokenizer_codes \
  --output-dir ./runs \
  --device cuda \
  --precision bf16 \
  --tuning lora \
  --batch-size 1 \
  --grad-accum-steps 16 \
  --epochs 4
```

更换 `--experiment` 即可运行其他对照实验。例如：

```bash
python train_partialspoof.py \
  --experiment qwen3_causal \
  --data-dir /data/PartialSpoof/database/speechtokenizer_codes \
  --precision bf16 --tuning lora \
  --batch-size 1 --grad-accum-steps 16
```

默认不截断任何序列。`batch-size=1` 时没有padding；更大的batch只在batch内部补齐，padding位置通过attention mask和`ignore_index=-100`排除。梯度检查点默认开启。

训练结果保存在：

```text
runs/<experiment>/
├── config.json
├── metrics.jsonl
├── best.pt
└── eval_metrics.json
```

`best.pt`只保存可训练参数（LoRA、音频嵌入和分类模块），不会重复保存冻结的完整基础模型。

## 常用选项

```bash
python train_partialspoof.py --help
python extract_speechtokenizer.py --help
```

- `--skip-eval`：只训练并在dev上选模。
- `--train-limit/--dev-limit/--eval-limit`：少量数据冒烟测试。
- `--num-workers`：Linux上可以从2或4开始测试；HDF5由每个worker延迟打开。
- `--class-weights none`：关闭自动帧类别权重。
- `--no-gradient-checkpointing`：用更多显存换取一定速度。
