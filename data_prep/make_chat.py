"""Chat samples written by Qwen2.5-0.5B-Instruct in its own chat template, added to the text set as the KL guide's home turf.

    python -m data_prep.make_chat --src data/text --out data/text_instruct --count 4000
"""
import argparse
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_prep.make_text import sentences
from speech.tts import snapshot

INSTRUCT = "models--Qwen--Qwen2.5-0.5B-Instruct"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/text")
    p.add_argument("--out", default="data/text_instruct")
    p.add_argument("--count", type=int, default=4000)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    random.seed(1)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(INSTRUCT), local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(snapshot(INSTRUCT), local_files_only=True,
                                                 torch_dtype=torch.bfloat16).cuda().eval()
    pool = sentences(args.count)
    users = [t for n in ("cvth", "iapp-th", "porjai") for t in pool[n][:args.count // 3]]
    users += [t for n in ("libri", "iapp-en") for t in pool[n][:args.count // 4]]
    random.shuffle(users)
    users = users[:args.count]
    data = torch.load(os.path.join(args.src, "text.pt"), weights_only=False)
    train = [d for d in data["train"] if d["kind"] != "chat"]
    for i in range(0, len(users), args.batch):
        part = users[i:i + args.batch]
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": u}], tokenize=False,
                                                 add_generation_prompt=True) for u in part]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=100, do_sample=True, temperature=0.5, top_p=0.9,
                                 repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
        replies = tokenizer.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for prompt, reply in zip(prompts, replies):
            if reply.strip():
                train.append({"text": prompt + reply.strip() + "<|im_end|>", "kind": "chat"})
        print(f"{len(train)}", flush=True)
    random.shuffle(train)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"train": train, "held": data["held"]}, os.path.join(args.out, "text.pt"))
    print(train[-1]["text"])


if __name__ == "__main__":
    main()
