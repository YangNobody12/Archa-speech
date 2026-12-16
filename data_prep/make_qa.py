"""Questions and answers written by Qwen2.5-0.5B-Instruct itself (Thai and English), in its chat template.

Step 1 the model invents a question for a (topic, kind, language); step 2 it answers. Texts are the guide's home turf
for KL distillation, covering general knowledge, how-to, advice and chat.

    python -m data_prep.make_qa --count 30000
"""
import argparse
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from speech.tts import snapshot

INSTRUCT = "models--Qwen--Qwen2.5-0.5B-Instruct"
TOPICS = """geography capitals countries rivers mountains oceans history ancient history world wars science physics chemistry biology
astronomy planets space weather climate animals birds fish insects plants trees cooking Thai food recipes desserts drinks health
exercise sleep nutrition medicine first aid mental health math arithmetic geometry algebra statistics computers programming python
internet smartphones AI robots cars trains airplanes travel Thailand Bangkok Chiang Mai islands beaches hotels money saving banking
investing business marketing jobs interviews resumes school university study exams languages English grammar Thai grammar vocabulary
music instruments movies books poetry art painting photography sports football badminton muay thai running yoga gardening pets dogs cats
home repair cleaning furniture clothes fashion shopping holidays festivals Songkran Buddhism culture traditions family friends love
parenting children old age law rights taxes government elections environment recycling energy electricity solar farming rice fruit
vegetables coffee tea time calendar daily routine emotions motivation philosophy logic puzzles riddles jokes stories fairy tales
technology history inventions famous people scientists writers kings""".split()
KINDS = ["a factual question about", "a how-to question about", "a request to explain simply", "a request for advice on",
         "a request to recommend something about", "a question comparing two things in", "a short writing request about",
         "a casual chat message about", "a quick calculation or logic question about", "a why question about"]
LANGS = ["Thai", "English"]


def generate(model, tokenizer, messages, new_tokens, temperature, batch):
    tokenizer.padding_side = "left"
    out = []
    for i in range(0, len(messages), batch):
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages[i:i + batch]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=new_tokens, do_sample=True, temperature=temperature, top_p=0.9,
                                 repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id)
        out += [t.strip() for t in tokenizer.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
        print(f"{len(out)}/{len(messages)}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/text_instruct")
    p.add_argument("--out", default="data/text_qa")
    p.add_argument("--count", type=int, default=30000)
    p.add_argument("--batch", type=int, default=160)
    args = p.parse_args()
    random.seed(2)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(INSTRUCT), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot(INSTRUCT), local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    asks = []
    for _ in range(int(args.count * 1.15)):
        lang = random.choice(LANGS)
        asks.append([{"role": "user", "content":
                      f"Write {random.choice(KINDS)} {random.choice(TOPICS)} {random.choice(TOPICS)}, in {lang}. "
                      f"Output only the message itself, one or two sentences."}])
    questions = generate(model, tokenizer, asks, 48, 1.0, args.batch * 2)
    questions = [q.split("\n")[0].strip().strip('"') for q in questions]
    questions = [q for q in dict.fromkeys(questions) if 8 < len(q) < 300][:args.count]
    print("questions", len(questions), questions[:5], flush=True)
    answers = generate(model, tokenizer, [[{"role": "user", "content": q}] for q in questions], 110, 0.5, args.batch)
    data = torch.load(os.path.join(args.src, "text.pt"), weights_only=False)
    train = list(data["train"])
    for q, a in zip(questions, answers):
        if a:
            train.append({"text": tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                                add_generation_prompt=True) + a + "<|im_end|>", "kind": "chat"})
    random.shuffle(train)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"train": train, "held": data["held"]}, os.path.join(args.out, "text.pt"))
    print("saved", len(train), flush=True)


if __name__ == "__main__":
    main()
