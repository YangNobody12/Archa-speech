"""Text for getting the model's writing back: what the original Qwen2.5-0.5B writes itself, plus real sentences.

The listening and speaking training loses what the base model could do with plain text, because no loss touches
text-only sequences. Text written by the original model is exactly what it knew, so training on it pulls the tuned
model back toward it (sequence-level self-distillation).

    python -m data_prep.make_text --out data/text --samples 6000
"""
import argparse
import glob
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from speech.tts import QWEN, snapshot

SOURCES = ["cvth", "iapp-th", "porjai", "libri", "iapp-en", "lj", "cv"]


def sentences(per_source):
    found = {}
    for name in SOURCES:
        files = sorted(glob.glob(f"data/big/{name}-*.pt"))
        random.shuffle(files)
        texts = []
        for f in files[:per_source // 400 + 1]:
            texts += [t.strip() for t in torch.load(f, weights_only=True)["text"] if len(t.strip()) > 8]
        random.shuffle(texts)
        found[name] = texts[:per_source]
    return found


@torch.inference_mode()
def continue_text(model, tokenizer, prompts, new_tokens, batch):
    tokenizer.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch):
        enc = tokenizer(prompts[i:i + batch], return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, max_new_tokens=new_tokens, do_sample=True, temperature=0.8, top_p=0.9,
                             repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
        out += [t.strip() for t in tokenizer.batch_decode(gen, skip_special_tokens=True)]
        print(f"{len(out)}/{len(prompts)}", flush=True)
    return out


def chat_turns(model, tokenizer, count, batch=48):
    """Chat prompts (speech.chat) whose reply the original model writes: what a chat should look like to it."""
    from speech import chat
    pool = sentences(count)
    users = [t for n in ("cvth", "iapp-th") for t in pool[n][:count // 4]] + \
            [t for n in ("libri", "iapp-en") for t in pool[n][:count // 4]]
    random.shuffle(users)
    prompts = [chat.prompt_of([], u) for u in users]
    tokenizer.padding_side = "left"
    texts = []
    for i in range(0, len(prompts), batch):
        enc = tokenizer(prompts[i:i + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.4, top_p=0.9,
                                 repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
        for prompt, out in zip(prompts[i:i + batch], tokenizer.batch_decode(gen[:, enc.input_ids.shape[1]:],
                                                                             skip_special_tokens=True)):
            answer = out.split("\n\n")[0].split(chat.USER)[0].strip()
            if answer:
                texts.append({"text": prompt + " " + answer, "kind": "chat"})
        print(f"chat {len(texts)}/{len(prompts)}", flush=True)
    return texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/text")
    p.add_argument("--samples", type=int, default=6000, help="texts the original model continues")
    p.add_argument("--real", type=int, default=12000, help="real sentences kept as they are")
    p.add_argument("--chat", type=int, default=0, help="chat-format samples to add to an existing text.pt")
    p.add_argument("--new-tokens", type=int, default=96)
    p.add_argument("--batch", type=int, default=96)
    args = p.parse_args()
    random.seed(0)
    os.makedirs(args.out, exist_ok=True)
    if args.chat:
        tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(snapshot(QWEN), local_files_only=True,
                                                     torch_dtype=torch.bfloat16).cuda().eval()
        path = os.path.join(args.out, "text.pt")
        data = torch.load(path, weights_only=False)
        data["train"] += chat_turns(model, tokenizer, args.chat)
        torch.save(data, path)
        print("chat samples:", [t["text"][-120:] for t in data["train"][-3:]])
        return
    pool = sentences(max(args.real, args.samples))
    thai = [t for n in ("cvth", "iapp-th", "porjai") for t in pool[n]]
    english = [t for n in ("libri", "iapp-en", "lj", "cv") for t in pool[n]]
    random.shuffle(thai)
    random.shuffle(english)
    half = args.samples // 2
    # a prompt is the first few words of a real sentence; Thai has no spaces, so cut by characters
    prompts = [t[:random.randint(6, 24)] for t in thai[:half]]
    prompts += [" ".join(t.split()[:random.randint(2, 6)]) for t in english[:half]]

    tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot(QWEN), local_files_only=True,
                                                 torch_dtype=torch.bfloat16).cuda().eval()
    written = continue_text(model, tokenizer, prompts, args.new_tokens, args.batch)
    real = thai[half:half + args.real // 2] + english[half:half + args.real // 2]
    texts = [{"text": t, "kind": "written"} for t in written] + [{"text": t, "kind": "real"} for t in real]
    random.shuffle(texts)
    held = texts[:300]
    torch.save({"train": texts[300:], "held": held}, os.path.join(args.out, "text.pt"))
    print(f"saved {len(texts) - 300} train, {len(held)} held")
    for t in texts[:4]:
        print(t["kind"], "|", t["text"][:200].replace("\n", " "))


if __name__ == "__main__":
    main()
