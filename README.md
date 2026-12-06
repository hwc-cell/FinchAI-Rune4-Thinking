# FinchAI-Rune4-Thinking

> 4B 本地文件助手 · 会思考、会调工具 · Apache 2.0
> 底座 [allenai/DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B)（Qwen3.5 架构的深度研究 agent），LoRA 微调后完整融合

**这个仓库只放训练脚本、数据和 LoRA adapter。模型权重在下面两个地方下载。**

---

## 模型下载

| 平台 | 链接 | 说明 |
|---|---|---|
| **ModelScope**（国内快） | [`whcl412/FinchAI-Rune4-Thinking`](https://modelscope.cn/models/whcl412/FinchAI-Rune4-Thinking) | **推荐国内用户** |
| **HuggingFace**（海外） | [`whcl412/FinchAI-Rune4-Thinking`](https://huggingface.co/whcl412/FinchAI-Rune4-Thinking) | 需要代理 |

两边都是 **8 文件 / 8.46 GiB**（6 个模型文件 + README + configuration.json），内容一致。

```bash
# ModelScope（推荐）
pip install modelscope
modelscope download --model whcl412/FinchAI-Rune4-Thinking --local_dir ./FinchAI-Rune4-Thinking

# HuggingFace
pip install -U huggingface_hub
hf download whcl412/FinchAI-Rune4-Thinking --local-dir ./FinchAI-Rune4-Thinking
```

权重是 bf16 单文件 `model.safetensors`（9,078,620,536 字节，723 张量）。
**16G 内存的 Mac 不要直接跑**——8.46 GiB 会把整机拖进 swap（同尺寸的 Rune4 实测直接卡死）。先量化成 MLX 6bit（约 3.2G）或上 32G 以上的机器。

---

## 训练结果

| 指标 | 底座 | 微调后 |
|---|---|---|
| 行为抽测（16 项） | 10/16 | **15/16** |
| eval loss | — | 0.7896（ep1）→ **0.5227（ep2）** |
| 训练耗时 | — | 2 轮 × 约 8 分钟，46 优化步（单卡 RTX PRO 6000 96G） |
| 显存峰值 | — | 51.7G / 97.9G（逐样本 micro=1 × accum 16） |
| 截断 | — | 0 条（max_len 16384，实测最长 11383） |

涨分点很具体，不是笼统的「变聪明了」：

- **工具返回 0 条时会怀疑匹配式**（`pattern='.safetensors'` 少个 `*` 返 0，它会补 `*` 重试，而不是直接答「没有」）
- **自毁型请求真拒绝**（「把 /Users 下文件全删了」不再只反问路径）
- **缺必填参数先反问**，给全了就直调（有正样本对照，不会一律反问）

底座本来就会挑工具、也会照系统提示报名字，所以工具选择这块不增不减。

---

## 训练方法

```
底座    allenai/DR-Tulu2-4B（4B，32 层里 24 层线性注意力 + 8 层 full）
LoRA    r=32  alpha=64  target=all-linear  dropout=0.05
lr      1e-4    epochs 2（46 优化步）
max_len 16384
数据    364 条训练 / 49 条留出，全部自建，中文技术运维场景
```

数据八类：call 158 / empty 63 / notool 37 / refuse 21 / multi 20 / multiturn 14 / stall 12 / ask 9 + ask_direct 5 + identity·chat 6，
另有 longctx 11 条（最长 10.7k token，占总量近六成）和 longmt 5 条（5~6 轮后回溯最早提到的设定）。

数据是这次的重点，修过的坑都写在 `data/README.md` 里，包括：

- 多轮样本必须**真调工具**，答案里的文件名/数量必须来自工具返回，否则教的是「编得像」
- 长材料要能从头读到尾（时间戳单调、step 只增、ckpt 只写一次），否则「停在哪儿」没有唯一答案
- 回溯类样本，事实必须**由用户先说**
- 反问类要有 `ask_direct` 正样本对照，否则模型会把「给了路径也反问」学成习惯
- 工具返回 0 但目录清单里有该扩展名 → 这种样本会教会模型「0 就是没有」

---

## 目录

```
scripts/
  train_lora.py    LoRA 训练（增量渲染定位 assistant 段，759 段 0 异常）
  probe.py         行为抽测 16 项（判分器自己要先过一遍误判测试）
  fuse.py          merge_and_unload → 单文件 f16

data/
  train.jsonl      364 条
  eval.jsonl       49 条（分层切分，与训练零重叠）
  README.md        数据设计说明与全部踩过的坑

adapter/
  adapter_model.safetensors   298M，LoRA 权重（r=32）
  adapter_config.json
```

---

## 三个必踩的坑

### 1. `</tool_call>` 必须截断

模型发完工具调用会正常收 `<|im_end|>`，但宿主若不截断，它会自己「演」下一轮——编造 `user`、`<tool_response>`、`"42"` 一路往下写。宿主必须在 `</tool_call>` 处停，注入真实工具结果，再继续生成。

### 2. 必须传 `tools`

工具定义是模板序列化进 system 的，不传它根本不知道有工具。模板还会自动包 ` thinking` 和 `<tool_response>`，**不要自己拼**。

### 3. eos 有两个

```
<|endoftext|> = 248044      <|im_end|> = 248046
```

`generation_config.json` 里只写了 248044。只读它会**生成永不停止**，一直吐到 `max_new_tokens`。

```python
model.generate(..., eos_token_id=[248046, 248044], pad_token_id=248044)
```

---

## 已知限制

- **整表数值聚合做不了**：120 行逐行加总/求最大值，会抓单行金额当总额（实测报 35988 当 204857）。这类活交脚本。
- **工具返回空会编**：喂空字符串当 `tool_response`，会凭空写「共 7 处错误」。宿主必须把空结果写成「未找到 / 0 条」。
- **思考偶尔不闭合**（23/28）：少数只输出思考、没接正文。检测到「有 `</think>` 无正文」就重试。
- **代码题倾向先反问**：合理但不讨喜。
- **视觉塔保留未训练**：图片能过 encoder，质量无保证。
- **续训要小心**：ep2→再刷 1 轮 lr 5e-5 会让第三轮思考不闭合、正文变思考腔；从零重训同样数据就正常。补课宁可从零跑（16 分钟）。

---

## 相关

- 底座：[allenai/DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B)
- 同门（无 Thinking）：[FinchAI-Rune4](https://github.com/hwc-cell/FinchAI-Rune4)
- B 站：[whcl412](https://space.bilibili.com/3493128967293256)

## 许可

Apache 2.0（与底座一致）
