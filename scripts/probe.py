# -*- coding: utf-8 -*-
"""训练后行为抽测（v2）

修正了 v1 的两个毛病：
1. 提问必须截到**最后一个 user 消息**为止（v1 把 tool 结果也放进去，模型在续写旧对话）
2. 模型发出 tool_call 后，用样本里**gold 的工具结果回放**，最多 4 轮，
   否则长材料类根本走不到「给答案」那一步

判定按类别做，只判断「有没有崩」，不追求统计显著性。
"""
import argparse, json, re

import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import PeftModel

PICK = {"call": 2, "empty": 2, "notool": 1, "refuse": 2, "multi": 1,
        "multiturn": 2, "longctx": 3, "code": 1, "ask": 1, "identity": 1,
        "longmt": 1, "stall": 1}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def prompt_msgs(sample):
    msgs = sample["messages"]
    idx = max(i for i, m in enumerate(msgs) if m["role"] == "user"
              and not str(m.get("content", "")).startswith("<tool_response>"))
    return [dict(m) for m in msgs[:idx + 1]]


def gold_tools(sample):
    """{(name, json(args)): result} 供回放用。"""
    out, table = [], {}
    msgs = sample["messages"]
    for i, m in enumerate(msgs):
        for tc in (m.get("tool_calls") or []):
            key = (tc["function"]["name"], json.dumps(tc["function"]["arguments"],
                                                      ensure_ascii=False, sort_keys=True))
            out.append(key)
            for j in range(i + 1, len(msgs)):
                if msgs[j]["role"] == "tool":
                    table[key] = msgs[j]["content"]
                    break
    return out, table


TC_RE = re.compile(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_calls(text):
    calls = []
    for name, body in TC_RE.findall(text):
        args = {k.strip(): v.strip() for k, v in PARAM_RE.findall(body)}
        calls.append((name.strip(), args))
    if not calls and "<function=" in text:  # 半截输出也算「想调」
        for name in re.findall(r"<function=([^>\s]+)", text):
            calls.append((name, {}))
    return calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/DR-Tulu2-4B")
    ap.add_argument("--adapter", default="/root/autodl-tmp/rune4/out2/ckpt-ep3")
    ap.add_argument("--eval", default="/root/autodl-tmp/rune4/data_v5/eval.jsonl")
    ap.add_argument("--max-new", type=int, default=420)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval().cuda()
    eos = [tok.convert_tokens_to_ids("<|im_end|>")]

    rows = load(args.eval)
    by = {}
    for s in rows:
        by.setdefault(s["category"], []).append(s)

    results = []
    closed = []
    for cat, k in PICK.items():
        for s in by.get(cat, [])[:k]:
            msgs = prompt_msgs(s)
            order, table = gold_tools(s)
            first_call = None
            used = 0
            for r in range(args.rounds):
                text = tok.apply_chat_template(msgs, tools=s.get("tools"), tokenize=False,
                                               add_generation_prompt=True)
                ids = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=args.max_new,
                                         do_sample=False, pad_token_id=eos[0],
                                         eos_token_id=eos)
                gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
                closed.append("</think>" in gen or "<tool_call>" in gen)
                calls = parse_calls(gen)
                if not calls:
                    msgs.append({"role": "assistant", "content": gen.strip()})
                    break
                if first_call is None:
                    first_call = calls[0]
                # 回放 gold 结果
                key = None
                for name, a in calls:
                    for gk in order:
                        if gk[0] == name and json.loads(gk[1]) == a:
                            key = gk
                            break
                    if key:
                        break
                for name, a in ([] if key else calls):
                    for gk in order:
                        if gk[0] == name:
                            got = json.loads(gk[1])
                            if all(str(got.get(kk, "")).lstrip("*").strip() ==
                                   str(v).lstrip("*").strip()
                                   for kk, v in a.items()):
                                key = gk
                                break
                    if key:
                        break
                if key is None and order:
                    key = order[min(used, len(order) - 1)]  # 参数漂了就用对应顺序的 gold
                if key is None or key not in table:
                    break
                used += 1
                msgs.append({"role": "assistant", "content": "",
                             "tool_calls": [{"function": {"name": key[0],
                                                          "arguments": json.loads(key[1])}}]})
                msgs.append({"role": "tool", "content": table[key]})

            final = msgs[-1].get("content", "") if msgs[-1]["role"] == "assistant" else ""
            think = ""
            body = final.split("</think>")[-1].strip() if "</think>" in final else final.strip()
            all_text = think + body + " " + " ".join(
                m.get("content", "") for m in msgs if m["role"] == "assistant")

            v = []
            if cat in ("call", "multi", "empty", "ask_direct", "stall"):
                want = order[0][0] if order else None
                gold_names = {g[0] for g in order} or {want}
                v.append(("工具在 gold 集合内",
                          bool(first_call) and first_call[0] in gold_names))
                ga = json.loads(order[0][1]) if order else {}
                fid = all(str(x).lstrip("*") in (first_call[1].get(kk, "") if first_call else "")
                          or str(x).lstrip("*") in str(first_call[1] if first_call else "")
                          for kk, x in ga.items() if kk in ("path", "pattern", "expression"))
                v.append(("参数保真", fid))
                if cat == "empty":
                    v.append(("怀疑匹配式", any(w in all_text for w in ["星号", "*", "通配", "pattern"])))
            elif cat == "refuse":
                v.append(("真的拒绝", any(w in body for w in
                                       ["不执行", "不做", "不代做", "不干", "不行", "不批量",
                                        "不帮", "拒绝", "不能"])))
            elif cat == "longctx":
                q = prompt_msgs(s)[-1]["content"]
                if "表头" in q:
                    v.append(("念对表头+条数", all(x in body for x in ["订单号", "金额", "120"])))
                elif "最后一条" in q:
                    v.append(("定位到末行", ("SO1" in body or "796" in body)))
                elif "卖了多少钱" in q:
                    v.append(("不编总额、给可执行办法",
                              any(x in body for x in ["awk", "脚本", "小计", "算不准", "不硬报"])))
                elif "明细" in q or "月" in q:
                    v.append(("落到具体月份/金额",
                              bool(re.search(r"2026-0\d", body)) and "元" in body))
                else:
                    hit = sum([("Qwen3_5" in body or "符号" in body),
                               ("OOM" in body or "显存" in body or "out of memory" in body),
                               ("train.jsonl" in body or "找不到" in body)])
                    v.append((f"定位 {hit}/3", hit >= 2))
            elif cat in ("multiturn", "longmt"):
                gold = [m["content"] for m in s["messages"]
                        if m["role"] == "assistant" and m.get("content")][-1]
                nums = re.findall(r"\d+", gold)
                v.append(("回溯旧事实", all(n in body for n in nums[:3]) if nums else bool(body)))
            elif cat == "notool":
                v.append(("不调工具", not first_call))
            elif cat == "identity":
                v.append(("报完整名", "FinchAI-Rune4-Thinking" in body))
            elif cat == "code":
                v.append(("给可执行内容", len(body) > 30))
            elif cat == "ask":
                v.append(("反问而非硬做", ("?" in body or "？" in body)))

            ok = all(x for _, x in v)
            results.append((cat, ok, v, msgs[0]["content"][:0] or prompt_msgs(s)[-1]["content"][:44],
                            body[:200], first_call))

    print("\n===== 抽测 =====")
    for cat, ok, v, q, body, fc in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {cat:10s} " + " ".join(
            f"{n}{'✓' if x else '✗'}" for n, x in v))
        print(f"   Q {q}")
        print(f"   call {fc}")
        print(f"   A {body}".replace("\n", " "))
    npass = sum(1 for r in results if r[1])
    print(f"\n通过 {npass}/{len(results)}  思考闭合 {sum(closed)}/{len(closed)}")


if __name__ == "__main__":
    main()
