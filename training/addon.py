"""Speech added to a frozen text model: Qwen2.5-0.5B-Instruct keeps every weight, a LoRA switched on only for audio
learns to speak, and audio_emb / audio_head / speaker_proj are new. With the LoRA off the model is the original.

python -m training.addon --out checkpoints/addon1 --steps 1200
"""
import argparse
import math
import random
import time

from speech import interleave  # keep first: loads pyarrow before torch
from speech.tts import QwenTTS, snapshot

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.lora import validate

INSTRUCT = "models--Qwen--Qwen2.5-0.5B-Instruct"
QUESTIONS = ["What is the capital of France?", "สวัสดี คุณชื่ออะไร", "แนะนำเมนูมื้อเย็นหน่อย",
             "Explain what a prime number is in one sentence."]


def prompt_ids(tokenizer, question):
    return tokenizer.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                         tokenize=True, return_dict=True)["input_ids"]


@torch.inference_mode()
def answer(model, tokenizer, question, new_tokens=40):
    """Greedy reply of model.qwen (as it is now) to a chat question, through the tied text table."""
    model.eval()
    table = model.qwen.get_input_embeddings().weight
    ids = prompt_ids(tokenizer, question)
    made = []
    for _ in range(new_tokens):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.qwen(input_ids=torch.tensor([ids + made], device="cuda")).last_hidden_state[0, -1]
        token = int((h.float() @ table.float().T).argmax())
        if token in (151643, 151645):
            break
        made.append(token)
    return made


@torch.inference_mode()
def check_text(model, tokenizer):
    """Replies with the LoRA off must equal the original Instruct model's, token for token."""
    reference = AutoModelForCausalLM.from_pretrained(snapshot(INSTRUCT), local_files_only=True,
                                                     dtype=torch.bfloat16).cuda().eval()
    same = 0
    for q in QUESTIONS:
        want = reference.generate(torch.tensor([prompt_ids(tokenizer, q)], device="cuda"), max_new_tokens=40,
                                  do_sample=False, pad_token_id=tokenizer.eos_token_id)[0]
        want = want[len(prompt_ids(tokenizer, q)):].tolist()
        want = want[:want.index(151645)] if 151645 in want else want
        with model.qwen.disable_adapter():
            off = answer(model, tokenizer, q)
        on = answer(model, tokenizer, q)
        same += off == want
        print(f"Q: {q}\n  original: {tokenizer.decode(want)!r}\n  LoRA off: {tokenizer.decode(off)!r}"
              f"  {'SAME' if off == want else 'DIFFERENT'}\n  LoRA on : {tokenizer.decode(on)!r}", flush=True)
    print(f"text with LoRA off identical to the original: {same}/{len(QUESTIONS)}", flush=True)
    del reference


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="checkpoints/addon1")
    p.add_argument("--audio-from", default="checkpoints/clone_v3", help="start audio_emb/head/speaker from here")
    p.add_argument("--data", nargs="+", default=["data/thaiser", "data/synth", "data/en5k"])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4, help="LoRA weights")
    p.add_argument("--lr-audio", type=float, default=1e-4, help="audio and speaker layers")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--memory", type=float, default=0.9)
    args = p.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(args.memory)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(INSTRUCT), local_files_only=True)
    train, held = [], []
    for d in args.data:
        t, h = interleave.load(tokenizer, d)
        train += t
        held += h
    print(f"train {len(train)}  held {len(held)}", flush=True)

    model = QwenTTS(None, full=True, repo=INSTRUCT)
    if args.audio_from:
        state = torch.load(f"{args.audio_from}/audio.pt", weights_only=True)
        model.audio_emb.load_state_dict(state["emb"])
        model.audio_head.load_state_dict(state["head"])
        model.speaker_proj.load_state_dict(state["speaker"])
    model.qwen.to(torch.bfloat16).requires_grad_(False)  # the text model is not touched
    model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.qwen = get_peft_model(model.qwen, LoraConfig(
        r=args.rank, lora_alpha=args.rank, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.qwen.print_trainable_parameters()
    lora = [q for q in model.qwen.parameters() if q.requires_grad]
    audio = [*model.audio_emb.parameters(), *model.audio_head.parameters(), *model.speaker_proj.parameters()]
    print("LoRA dtype:", lora[0].dtype, flush=True)
    optimizer = bnb.optim.AdamW8bit([{"params": lora, "lr": args.lr}, {"params": audio, "lr": args.lr_audio}],
                                    weight_decay=0.0)
    warmup = 100
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup,
                                 0.5 * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, args.steps - warmup)))))
    print("before:", validate(model, held), flush=True)
    step, started, running = 0, time.time(), []
    queue = []
    while step < args.steps and time.time() - started < args.hours * 3600:
        queue = queue or interleave.batches_of(train, args.batch_size)
        model.train()
        loss = interleave.step_on(model, queue.pop())
        loss.backward()
        running.append(loss.item())
        torch.nn.utils.clip_grad_norm_(lora + audio, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        if step % 100 == 0:
            print(f"step {step}/{args.steps}  loss {sum(running) / len(running):.3f}  "
                  f"{(time.time() - started) / step:.2f} s/step  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
            running = []
    print("after:", validate(model, held), flush=True)
    check_text(model, tokenizer)
    # fold the LoRA into the weights: this is the speaking model (text stays in the original Instruct model)
    model.qwen = model.qwen.merge_and_unload()
    model.qwen.to(torch.bfloat16)
    model.save(args.out)
    print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
