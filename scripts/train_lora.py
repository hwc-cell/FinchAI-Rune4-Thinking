# -*- coding: utf-8 -*-
"""FinchAI-Rune4-Thinking LoRA 训练（AutoDL / RTX PRO 6000）

要点
- 底座 allenai/DR-Tulu2-4B，transformers>=5.6.2（qwen3_5 架构）
- 只在 assistant 段算 loss：模板注入的 `<|im_start|>assistant\n` 屏蔽，
  思考内容 / `</think>` / 正文 / `<|im_end|>` 全部计入（否则模型学不会收口）
- 长度分桶 + 固定种子，断点能精确续训（记录已消费样本数）
- 配置留冗余：max_len 16384（数据最长 11383）、等效 batch 16 可由
  micro-bs × accum 任意组合、ckpt 每 24 优化步存到数据盘
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model, PeftModel

ASSIST_PREFIX = "<|im_start|>assistant\n"


def log(*a):
    print(*a, flush=True)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class SFT(Dataset):
    """预先渲染 + 精确标出 assistant 段。

    用「增量渲染」定位边界：渲染到第 j 条（assistant）为止和渲染到 j-1 为止
    的长度之差，就是这条 assistant 的 token 段。比在 ids 里找
    `<|im_start|>assistant\n` 的 token 串可靠——standalone 分词和上下文里
    的切分可能不一致（实测第 350 条就是因此找不到段）。
    """

    def __init__(self, rows, tok, max_len):
        self.items = []
        self.truncated = 0
        self.spans = 0
        for k, row in enumerate(rows):
            ids, labels = self._build(k, row, tok, max_len)
            self.items.append((ids, labels))

    def _enc(self, tok, msgs, tools):
        text = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                       add_generation_prompt=False)
        return tok(text, add_special_tokens=False).input_ids

    def _build(self, k, row, tok, max_len):
        msgs, tools = row["messages"], row.get("tools")
        full = self._enc(tok, msgs, tools)
        labels = [-100] * len(full)
        n_span = 0
        for j, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            pre = self._enc(tok, msgs[:j], tools)
            post = self._enc(tok, msgs[:j + 1], tools)
            if post[:len(pre)] != pre or len(post) <= len(pre):
                raise RuntimeError(f"边界不一致 #{k} (msg {j})")
            if len(pre) >= len(full):
                raise RuntimeError(f"段越界 #{k} (msg {j})")
            labels[len(pre):min(len(post), len(full))] = full[len(pre):min(len(post), len(full))]
            n_span += 1
        if n_span == 0:
            raise RuntimeError(f"没有 assistant 段 #{k}")
        self.spans += n_span
        if len(full) > max_len:
            self.truncated += 1
            full = full[:max_len]
            labels = labels[:max_len]
        return list(full), labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    ids, labs, mask = [], [], []
    for b in batch:
        k = len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * (width - k))
        labs.append(b["labels"] + [-100] * (width - k))
        mask.append([1] * k + [0] * (width - k))
    return (torch.tensor(ids, dtype=torch.long),
            torch.tensor(labs, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long))


def build_order(n, seed):
    """固定种子洗牌，顺序可复现；训练逐样本 micro=1，不需要桶排序。"""
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    return order


def eval_loss(model, ds, indices, micro_bs, pad_id, device):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(indices), micro_bs):
            batch = [ds[j] for j in indices[i:i + micro_bs]]
            ids, labs, mask = collate(batch, pad_id)
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                        labels=labs.to(device))
            tot += out.loss.item() * len(batch)
            cnt += len(batch)
    model.train()
    return tot / max(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/DR-Tulu2-4B")
    ap.add_argument("--data", default="/root/autodl-tmp/rune4/data_v5/train.jsonl")
    ap.add_argument("--eval", default="/root/autodl-tmp/rune4/data_v5/eval.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/rune4/out")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=24)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", default="")
    ap.add_argument("--max-steps", type=int, default=0)  # 冒烟测试用：跑到 N 步就停
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"== args: {vars(args)}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_rows = load_rows(args.data)
    eval_rows = load_rows(args.eval)
    t0 = time.time()
    ds = SFT(train_rows, tok, args.max_len)
    eds = SFT(eval_rows, tok, args.max_len)
    log(f"== 预处理完成 {time.time()-t0:.0f}s：train {len(ds)} 条 / "
        f"{ds.spans} 个 assistant 段 / 截断 {ds.truncated} 条；eval {len(eds)} 条")
    eval_ids = list(range(len(eval_rows)))

    log(f"== data: train {len(train_rows)} / eval {len(eval_rows)}")

    device = "cuda"
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True)
    except Exception as e:
        log(f"!! ImageTextToText 加载失败({e})，退回 AutoModelForCausalLM")
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    try:
        model.enable_input_require_grads()
    except Exception as e:
        log(f"!! enable_input_require_grads 不可用: {e}")

    if args.resume:
        log(f"== resume from {args.resume}")
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                         target_modules="all-linear", lora_dropout=0.05,
                         bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model.to(device)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    start_step, done_samples, start_epoch = 0, 0, 0
    state_path = out / "train_state.json"
    if args.resume and state_path.exists():
        st = json.loads(state_path.read_text())
        start_step = st.get("step", 0)
        done_samples = st.get("done_samples", 0)
        start_epoch = st.get("epoch", 0)
        log(f"== state: step={start_step} epoch={start_epoch} done={done_samples}")

    order = build_order(len(ds), args.seed)
    total_per_epoch = len(ds)
    log(f"== 等效 batch {args.accum}（逐样本 micro=1 × accum {args.accum}），"
        f"max_len {args.max_len}，epochs {args.epochs}，"
        f"目标/样本 {len(ds)}，预计优化步 {math.ceil(len(ds)*args.epochs/args.accum)}")

    model.train()
    step = start_step
    for ep in range(start_epoch, args.epochs):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        base = done_samples if ep == start_epoch else 0
        seq = order[base:] if ep == start_epoch else order
        ep_loss, ep_cnt = 0.0, 0
        opt.zero_grad(set_to_none=True)
        stop = False
        for k, idx in enumerate(seq):
            b = ds[idx]
            ids = torch.tensor([b["input_ids"]], dtype=torch.long, device=device)
            labs = torch.tensor([b["labels"]], dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            out_ = model(input_ids=ids, attention_mask=mask, labels=labs)
            loss = out_.loss
            if not torch.isfinite(loss):
                log(f"!! loss 不是有限值（step {step}, sample {idx}），停止")
                return 2
            (loss / args.accum).backward()
            ep_loss += loss.item(); ep_cnt += 1

            if ep_cnt % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                step += 1
                peak = torch.cuda.max_memory_allocated() / 1e9
                log(f"[ep{ep+1}] step {step:3d} loss {ep_loss/ep_cnt:.4f} "
                    f"lr {args.lr:.1e} seen {base + k + 1} "
                    f"{time.time()-t0:.0f}s peak {peak:.1f}G")
                ep_loss, ep_cnt = 0.0, 0
                state_path.write_text(json.dumps(
                    {"step": step, "epoch": ep, "done_samples": base + k + 1,
                     "seed": args.seed, "lr": args.lr, "accum": args.accum,
                     "max_len": args.max_len}))
                if args.max_steps and step >= args.max_steps:
                    log(f"== max-steps {args.max_steps} 到达，冒烟结束")
                    return 0
                if step % args.save_every == 0:
                    ck = out / f"ckpt-{step:06d}"
                    model.save_pretrained(ck)
                    log(f"== saved {ck}")
        # 收尾：不足一个 accum 的残批
        if ep_cnt:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            log(f"[ep{ep+1}] step {step:3d} (残批) loss {ep_loss/ep_cnt:.4f}")

        el = eval_loss(model, eds, eval_ids, args.eval_bs, tok.pad_token_id, device)
        log(f"== epoch {ep+1} done in {time.time()-t0:.0f}s, eval loss {el:.4f}, "
            f"peak {torch.cuda.max_memory_allocated()/1e9:.1f}G")
        ck = out / f"ckpt-ep{ep+1}"
        model.save_pretrained(ck)
        state_path.write_text(json.dumps({"step": step, "epoch": ep + 1,
                                          "done_samples": 0, "seed": args.seed,
                                          "lr": args.lr, "accum": args.accum,
                                          "max_len": args.max_len}))
        log(f"== saved {ck}")

    log(f"== stats: 截断 {ds.truncated} 条 / assistant 段 {ds.spans} 个")
    log("== ALL DONE")


if __name__ == "__main__":
    main()
