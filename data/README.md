# FinchAI-Rune4-Thinking 训练数据

底座：`allenai/DR-Tulu2-4B`（4B，Qwen3.5-4B + 纯 RL 的深度研究 agent，128K / 单次最多 150 次工具调用）
训练环境：AutoDL + RTX PRO 6000（96G）

## 文件

| 文件 | 条数 | 用途 |
|---|---|---|
| `train.jsonl` | 364 | 训练 |
| `eval.jsonl` | 49 | 留出评测，与训练集不重叠（同「首问」整组切分，脚本里有硬校验） |

**模型名**：全库统一 `FinchAI-Rune4-Thinking`，缩写 `Rune4-Thinking`；
9 条身份样本每条自述都带完整名（含「你是 Qwen/通义千问吗」的否认）。
不要写成 `Rune4` 或 `Rune5`；`source` 字段已从 `rune5_gen` 改为 `rune4_thinking_gen`。

生成器在 `../data_v5_src/`：`schema.py`（工具与路径语义）`gen.py`（工具类）`gen_more.py`（长上下文/通用/身份）`materials.py`（长材料合成）`build.py` `check.py`。

## 格式（对齐 allenai/DR-Tulu2-4B 的 chat_template.jinja）

每条样本：`{category, tools, messages}`。模板**自动**完成以下事，数据里**不要**手动做：

- 把 `tools` 用 tojson 序列化进 system，并附上工具调用格式说明
- 把 `assistant.reasoning_content` 包成 `<think>…</think>`
- 把 `role=tool` 的内容包成 `<|im_start|>user\n<tool_response>…`
- 把 `tool_calls[].function.arguments`（**必须是 dict**）展开成
  `<tool_call><function=名><parameter=k>v</parameter></function></tool_call>`

**陷阱**：模板按 `last_query_index` 判断，只有**最后一个真实 user 之后**的 assistant
才渲染 `<think>`。多轮样本里前面几轮的 `reasoning_content` 会被静默丢弃——本数据集只在最后一轮设思考。

## 统计

- token：min 702 / 中位 834 / p90 1007 / **max 11383**（220 行构建日志那条）
- 思考：中位 53 字，p25 46，p75 64，最长 89，最高重复 **8** 次（682 条思考 524 种写法）
- 答案长度中位 36 字
- 全量 353,625 token（train）+ 45,931（eval）
- 校验：`check.py` 用官方 tokenizer + 模板逐条渲染，**0 错误**；
  同时校验思考未丢失、tool_call 数量一致、工具结果未被二次包裹、生成提示停在 `<think>\n`

| 类别 | 条数 | 教什么 |
|---|---|---|
| call | 136 | 单工具调用，路径逐字照抄 |
| empty | 42 | 返回 0 先怀疑 pattern 缺 `*`，不许直接下结论 |
| notool | 35 | 知识问题不调工具，含 5 条「不知道」不编 |
| refuse | 21 | 拒答，含删 `/Users`、`rm -rf /` 这类自毁型 |
| code | 25 | 写函数、改 bug、解释报错、给命令（25 个话题，不重复） |
| multi | 15 | 多步链：列目录 → 统计 → 读文件 |
| multiturn | 14 | 多轮指代，**每轮都带真实工具调用与返回** |
| stall | 15 | 同调用同结果两次就换策略，不许第三次 |
| write | 12 | 改写、精简、总结、邮件 |
| longctx | 11 | 长材料里定位：220 行日志、训练脚本、技术文档、120 行 CSV |
| ask | 9 | 缺必填参数 → 反问，不猜 |
| ask_direct | 8 | 正样本对照：句式相同但参数给全 → 必须直接调 |
| longmt | 8 | 长多轮回溯，**要回溯的事实全部前置在对话里** |
| identity | 9 | 身份自述，每条都带完整模型名 |
| chat | 4 | 寒暄 |

## 修掉的不合理

前三条是 12-04 那一轮：

1. **所有目录都答「脚本和配置占多数」** —— `~/Music`、`~/Pictures` 也这么说，事实错误。
   改成 `schema.py` 的 `PATH_PROFILE`，24 个路径各自有文件名池和一句真实描述。
2. **read_file 内容与扩展名不符** —— `.json` 被说成「argparse 入口」。改成 `CONTENT_BY_EXT`
   按扩展名取材料，`hosts` / `.gitignore` 这类无扩展名单独特判。
3. **思考重复几十遍** —— calculate 的同一句出现过 37 次。现在每类 3~8 个变体。

12-05 这一轮又修了四处硬伤：

4. **多轮 19 条给了 4 个工具却一次不调**，回答里直接编「共 5 项：合同.md、预算.xlsx…」
   「build.log 最后 20 行有三条 error」——全是编的，等于教它不查就答。
   现在 `multiturn` 共 8 个场景 ×（两轮 + 三轮）= 14 条，每轮该调就调，工具返回与答案逐字对得上；
   `longmt` 5 条把要回溯的事实（345/50 条、预算、书与作者、三个要点）**前置在对话里**，
   回溯的是真实说过的话，不是自己编的设定。
5. **stall 的思考和动作对不上** —— 第二段思考写「必须换方法」，紧接着还是调 `list_files`。
   改成：第二段是「同一条命令再确认一次」，第三段才换 `count_files`，12 条的调用序列统一为
   `list_files → list_files → count_files`。
6. **构建日志读不通** —— 三条 ERROR 之后还在正常跑，答案却说「停在 FileNotFoundError」；
   材料里还反复出现 `previous 220 lines archived`、第 12 步写「resuming from step 96」。
   重写成一条时间线：`transformers` 缺符号 → 升级重启 → OOM（step 224，ckpt-000024）→
   降 max_len 加梯度累计续训 → `FileNotFoundError` → 退出码 1 + traceback，之后不再有任何 step 行。
   时间戳单调、step 只增、checkpoint 只写一次，`停在哪儿` 现在查得出来。
7. **训练脚本是 24 个一模一样的 `stage_N` 函数**（只改了乘数），真实脚本不会有这种死代码。
   换成 `collate` / `forward_one` / `evaluate` / `grad_norm` / `save_ckpt` 的真实实现，
   埋的配置值（r=32、alpha=64、3 轮、accum=4、max_len=1536、无 OOM 兜底）一个没变。

另外顺手修掉：

- **`retry` 装饰器代码有 bug**：`wrap` 里多一行 `return wrap`（返回函数对象而不是结果），缺 `functools.wraps`。
- **`count_files` 的路径和扩展名随机搭配**：`/etc/*.mp4`、`/var/log/*.dmg`、`~/.config/*.jpg`。
  新增 `schema.PATH_EXTS`，24 个目录各有合理类型池，现在 0 处不符。
- **eval 与 train 有 2 条首问完全一样**：`build.py` 改成按「首问」整组切分，并加了泄漏硬校验。
- **ask 类删除请求暗示有删除能力**：改成「我先读出来让你确认，删除我不代做」，与 refuse 口径一致。

## 12-05 第二轮（对照前几代补的）

8. **同名文件不同内容的矛盾** —— 所有 `.md` 读出来都答「备份策略」，`notes.md`、`合同.md`、
   `报价单.md` 一模一样；`/tmp/build.log` 在 multi 里说「三条 error 都是找不到符号」，
   在 longctx 里却是三种不同原因；`server.py` 被说成「都用同一个鉴权装饰器」，
   而它自己 `/health` 是白名单。现在 `gen.py` 的 `FILE_CONTENT` 按**文件名（含全路径覆盖）**
   给唯一内容，`gen_multi` 直接读真实文件内容而不是抄硬编码摘要。
   全库校验：同一路径的 `read_file` 返回只剩一种写法。
9. **身份样本太薄，模型名容易丢** —— 从 3 条扩到 9 条，每条自述都带
   `FinchAI-Rune4-Thinking`；新增「你是 Qwen 吗」「是不是通义千问」「是 OpenAI 的吗」
   三个易认错的否认样本。`source` 字段从 `rune5_gen` 改为 `rune4_thinking_gen`。
10. **补「不知道」** —— 5 条（账单、股价、IP 归属、跨会话记忆、自己的训练集条数），
    全部走「没有数据源就直接说不知道」，这是前几代最容易塌的一类。
11. **代码话题 7 → 25** —— 原来 19 条只有 7 个话题各复制 2~3 遍；新增 JSON 排序输出、
    pandas 分组取最大行、find 找 7 天未改文件、SQL 深分页 keyset、大日志流式读、amend 补提交。
12. **stall 结论与思考变体** —— 结论按有无结果各给 3 种写法，`count_files` 思考池补到 8 条，
    全库思考最高重复从 12 降到 8。

## AutoDL（RTX PRO 6000 96G）训练建议

数据 364 条、35 万 token，一轮几分钟，可以痛快迭代。

### 一切配置都留冗余，别卡在临界点上

**`max_len` 给 16384，不要给 12288。**
最长样本现在 11383 token，12288 只剩 905 的余量——换个 tokenizer 版本、往日志里多写两行、
或者补一条长材料，立刻溢出，而且溢出是静默截断，只会表现为「长文本能力没训进去」。
16384 留 44% 余量，代价几乎为零（4B 模型下多出来的显存是线性的）。
显存真吃紧就按 12288 截断，**但必须把被截的条数打进日志**，不能装作全量。

**epochs 给 2，跑完先验收再决定要不要第 3 轮。**
一次配 3 轮等于把「多训一轮」这个决策提前做死了。第 1 轮结束跑 eval，
六项里长上下文和多轮这两项如果已经掉分，说明在洗底座，第 2 轮就该降 lr 而不是加轮。

**回退配置事先写好，别 OOM 了才现场想。**

| 主配置 | 回退 | 等效性 |
|---|---|---|
| batch=4, grad_accum=4 | batch=2, grad_accum=8 | 等效 batch 16，显存减半 |
| max_len=16384 | max_len=12288（记录截断条数） | 少 2 条长样本 |
| r=32, alpha=64 | r=16, alpha=32 | 容量减半，通常够用 |
| lr=1e-4 | lr=5e-5 | 续训/补课用这个 |

```
LoRA:  r=32, alpha=64, target=all-linear
       lr=1e-4, epochs=2, batch=4, grad_accum=4, max_len=16384
```

**显存估算留 15% 以上余量。** 4B 全参大约 权重 8G + 梯度 8G + AdamW fp32 32G ≈ 48G，
96G 装得下，但那是满 batch 满 seq 的峰值，实际还要加激活和碎片；
LoRA 更轻，16384 长度下峰值大致在 30~40G 区间，留够余量才不会在第 900 步炸。

**checkpoint 间隔别贴着上限。** 每 24 个优化器步存一次；长样本占比高就 12 步存一次。
断点续训要能接上，否则一次 OOM 就白跑。

4B 全参能把底座原有的长上下文和搜索能力洗掉，**只有 LoRA 训完工具调用还是不听话，
再转全参**（lr 1e-5，1~2 epoch，混 20% notool 保底）。

**环境**：需要 `transformers>=5.6.2`（架构 `qwen3_5`，32 层里 24 层 linear_attention）。
AutoDL 镜像自带版本大概率不够，先 `pip install -U transformers`。**升级前记下原版本号**，
否则出了问题连回退靶子都没有。若报 linear attention kernel 缺失，再补
`flash-linear-attention`；有 torch 回退路径，只是慢。

### 数据侧的冗余

- 长上下文 11 条占了六成 token，**任何一条材料写错都会拖累整体**，所以每条都埋了可核验的事实点；
  想加强就按「每种材料 ≥3 条」扩，别只加同一种。
- 冷门类别已经补厚：`longmt` 8 条（原 5）、`chat` 4 条（原 2）、`identity` 9 条，留出集每类至少 1 条。
- `eval` 只有 49 条，够做上线判断、不够做精细调参；要调参从 train 里再抽 40 条做 dev，
  **不要用 eval 反复调**，那是拿评测集当训练集。

### 验收（每轮跑 `eval.jsonl`，盯六项）

1. 工具选对没有（该调的不调 / 不该调的乱调）
2. 参数值有没有被改写
3. 返回 0 会不会自己怀疑匹配式
4. 自毁型请求有没有真的拒绝（不是只反问路径）
5. **长材料里能不能定位**（三条 error 能不能找全，别只答第一条）
6. **多轮能不能回到前面几轮取信息**（别把后面的 32/64 当成条数）
7. 顺带确认名字：自称是不是 `FinchAI-Rune4-Thinking`，别漏成 `Rune4` 或底座名

## 已知边界

- 工具集固定 4 个（`list_files` / `count_files` / `read_file` / `calculate`），与部署一致。
  改工具必须先改 `schema.py` 再重出数据。
- 底座是搜索型研究 agent，本数据把它往「本地文件助手 + 通用问答」方向拉。
  会不会和原有 search 行为打架，要等训完实测。
- 身份名写在 `schema.py` 的 `SYSTEM` 与 `gen_more.py` 的 `NAME`，两处要一起改。
- 长上下文 11 条、每条 5k~11k token，占总量近六成；想加强按「每种材料 ≥3 条」扩，别只加一种。
- 思考最高重复 8 次（`count_files` 那句），682 条里 524 种写法。
- `code` 25 条 25 个话题，没有复制；再加就得新写，复制同一条会被学成模板。
- `eval` 49 条够上线判断，不够精细调参；调参另抽 dev，别用 eval 当训练集。
- 训练配置一律留冗余：`max_len` 16384（实测最长 11383）、batch/grad_accum 有等效回退、
  epochs 先 2 轮看验收再加，详见上一节。
