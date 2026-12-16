"""Spoken-style Thai answers from Qwen2.5-3B-Instruct (same tokenizer as the 0.5B) to real Thai prompts (Thai Alpaca, cc-by-nc-4.0).

Standalone (runs on a rented GPU too): python data_prep/make_thai_qa.py --model <dir> --parquet alpaca.parquet --out thai_voice.pt
The result is a list of {"text": chat-template string, "kind": "thai"}, merged into the text set locally by merge_thai.py.
"""
import argparse
import random
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

VOICE_SYSTEM = ("คุณคือผู้ช่วยที่คุยด้วยเสียง ตอบเป็นภาษาไทยด้วยข้อความธรรมดาที่เหมาะกับการอ่านออกเสียง "
                "ห้ามใช้ markdown เช่น ดอกจัน หัวข้อ ตาราง หรือรายการหัวข้อย่อย ห้ามใช้อีโมจิ "
                "ตอบสั้น กระชับ ไม่เกินสามถึงสี่ประโยค เขียนเป็นประโยคต่อเนื่องที่พูดแล้วฟังเข้าใจง่าย")


def prompts(parquet, count):
    d = pd.read_parquet(parquet)
    d = d[d["input"].str.strip() == ""]
    texts = [t.strip() for t in d["instruction"]]
    texts = [t for t in texts if 8 <= len(t) <= 220 and re.search(r"[฀-๿]", t)]
    texts = list(dict.fromkeys(texts))
    random.shuffle(texts)
    return texts[:count]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--parquet", default="data/thai_alpaca/alpaca.parquet")
    p.add_argument("--out", default="thai_voice.pt")
    p.add_argument("--count", type=int, default=30000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.3)
    args = p.parse_args()
    random.seed(3)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    qs = sorted(prompts(args.parquet, args.count), key=len)  # similar lengths per batch: less padding
    print("prompts", len(qs), flush=True)
    made, started = [], time.time()
    for i in range(0, len(qs), args.batch):
        part = qs[i:i + args.batch]
        texts = [tokenizer.apply_chat_template([{"role": "system", "content": VOICE_SYSTEM}, {"role": "user", "content": q}],
                                               tokenize=False, add_generation_prompt=True) for q in part]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=args.new_tokens, do_sample=True, temperature=args.temperature, top_p=0.9,
                                 repetition_penalty=1.05, pad_token_id=tokenizer.pad_token_id)
        for t, row in zip(texts, gen[:, enc.input_ids.shape[1]:]):
            ended = bool((row == 151645).any())
            a = tokenizer.decode(row, skip_special_tokens=True).strip()
            if a:
                made.append({"text": t + a + ("<|im_end|>" if ended else ""), "kind": "thai"})
        print(f"{len(made)}/{len(qs)}  {time.time() - started:.0f}s", flush=True)
        if (i // args.batch) % 10 == 0:
            torch.save(made, args.out)
    torch.save(made, args.out)
    print("DONE", len(made), flush=True)


if __name__ == "__main__":
    main()
