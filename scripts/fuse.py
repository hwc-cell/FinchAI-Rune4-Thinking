import json, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import PeftModel

BASE='/root/autodl-tmp/models/DR-Tulu2-4B'
ADAPTER='/root/autodl-tmp/rune4/out3/ckpt-ep2'
OUT='/root/autodl-tmp/models/FinchAI-Rune4-Thinking-f16'

tok=AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
m=AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, trust_remote_code=True)
m=PeftModel.from_pretrained(m, ADAPTER)
print("merging ...", flush=True)
m=m.merge_and_unload()
m.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print("saved", OUT, flush=True)

# 融合后重新从磁盘加载（不带 adapter），跑一条工具调用 + 一条知识题，确认权重没坏
del m
torch.cuda.empty_cache()
m2=AutoModelForImageTextToText.from_pretrained(OUT, dtype=torch.bfloat16, trust_remote_code=True).eval().cuda()
tok2=AutoTokenizer.from_pretrained(OUT, trust_remote_code=True)
eos=tok2.convert_tokens_to_ids('<|im_end|>')
rows=[json.loads(l) for l in open('/root/autodl-tmp/rune4/data_v5/eval.jsonl')]
sysmsg=rows[0]['messages'][0]['content']; tools=rows[0]['tools']

def ask(msgs, n=200):
    t=tok2.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
    ids=tok2(t, add_special_tokens=False, return_tensors='pt').to('cuda')
    o=m2.generate(**ids, max_new_tokens=n, do_sample=False, pad_token_id=eos, eos_token_id=eos)
    return tok2.decode(o[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)

print("=== 工具调用测试")
print(ask([{"role":"system","content":sysmsg},{"role":"user","content":"~/LycheeAI 下有多少个 .gguf 文件"}]))
print("=== 身份测试")
print(ask([{"role":"system","content":sysmsg},{"role":"user","content":"你是谁"}], 120))
