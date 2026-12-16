"""Speech added to a frozen Instruct model, three jobs in every step, all with the LoRA on:
speaking (word by word), listening (words from heard audio) and text kept equal to the original model.

The original is the same model with the LoRA switched off, so no second model is loaded:
KL(original || LoRA on) on plain text keeps the text answers as they were.

python -m training.addon2 --out checkpoints/addon2 --hours 1.6
"""
import argparse
import math
import random
import sys
import time

from speech import interleave  # keep first: loads pyarrow before torch
from speech import listen
from speech.tts import QwenTTS, snapshot

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from training.addon import INSTRUCT, check_text
from training.lora import validate


def kl_to_self(model, sequences):
    """KL(LoRA off || LoRA on) over the next-word distribution at every position of plain text."""
    width = -(-max(len(i) for i, _ in sequences) // 64) * 64
    table = model.qwen.get_input_embeddings()
    ids = torch.zeros(len(sequences), width, dtype=torch.long, device="cuda")
    mask = torch.zeros_like(ids)
    keep = torch.zeros_like(mask, dtype=torch.bool)
    for row, (inputs, targets) in enumerate(sequences):
        ids[row, :len(inputs)] = torch.tensor([v for _, v in inputs], device="cuda")
        mask[row, :len(inputs)] = 1
        keep[row, :len(targets)] = torch.tensor(targets, device="cuda") != -100
    embeds = table(ids)
    with torch.no_grad(), model.qwen.disable_adapter():
        guide = model.qwen(inputs_embeds=embeds, attention_mask=mask).last_hidden_state[keep]
    out = model.qwen(inputs_embeds=embeds, attention_mask=mask).last_hidden_state[keep]

    def part(states, guide_states):
        want = F.log_softmax(F.linear(guide_states, table.weight).float(), -1)
        have = F.log_softmax(F.linear(states, table.weight).float(), -1)
        return (want.exp() * (want - have)).sum()

    total = sum(checkpoint(part, h, g, use_reentrant=False) for h, g in zip(out.split(256), guide.split(256)))
    return total / keep.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="checkpoints/addon2")
    p.add_argument("--audio-from", default="checkpoints/clone_v3")
    p.add_argument("--data", nargs="+", default=["data/big/libri-0-*.pt", "data/big/iapp-en-*.pt", "data/big/lj-*.pt",
                                                 "data/big/cvth-0-*.pt", "data/big/iapp-th-*.pt"])
    p.add_argument("--text", default="data/text/text.pt")
    p.add_argument("--hours", type=float, default=1.6)
    p.add_argument("--max-steps", type=int, help="stop after so many steps (for testing)")
    p.add_argument("--listen-batch", type=int, default=64)
    p.add_argument("--speak-batch", type=int, default=24)
    p.add_argument("--text-batch", type=int, default=12)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-audio", type=float, default=3e-4)
    p.add_argument("--abort-loss", type=float, default=4.5, help="stop at 30%% of the time if speaking is above this")
    p.add_argument("--limit", type=int)
    p.add_argument("--memory", type=float, default=0.95)
    args = p.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(args.memory)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(INSTRUCT), local_files_only=True)
    samples, held = listen.load_listen(tokenizer, patterns=args.data)
    replay = [s for d in ("data/thaiser", "data/synth", "data/en5k") for s in interleave.load(tokenizer, d)[0]]
    if args.limit:
        samples = random.sample(samples, args.limit)
    pool = samples + replay
    texts = listen.text_samples(tokenizer, args.text)
    text_held = listen.text_samples(tokenizer, args.text, held=True)
    print(f"listen {len(samples)}  speak pool {len(pool)}  text {len(texts)}  held {len(held)}", flush=True)

    model = QwenTTS(None, full=True, repo=INSTRUCT)
    state = torch.load(f"{args.audio_from}/audio.pt", weights_only=True)
    model.audio_emb.load_state_dict(state["emb"])
    model.audio_head.load_state_dict(state["head"])
    model.speaker_proj.load_state_dict(state["speaker"])
    model.qwen.to(torch.bfloat16).requires_grad_(False)
    model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.qwen = get_peft_model(model.qwen, LoraConfig(
        r=args.rank, lora_alpha=args.rank, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.qwen.print_trainable_parameters()
    lora = [q for q in model.qwen.parameters() if q.requires_grad]
    audio = [*model.audio_emb.parameters(), *model.audio_head.parameters(), *model.speaker_proj.parameters()]
    groups = [{"params": lora, "lr": args.lr}, {"params": audio, "lr": args.lr_audio}]
    optimizer = bnb.optim.AdamW8bit(groups, weight_decay=0.0)
    base_lr = [args.lr, args.lr_audio]

    listen_queue, speak_queue = [], []
    step, started, running = 0, time.time(), {"listen": [], "speak": [], "text": []}
    seconds = args.hours * 3600
    while True:
        frac = (time.time() - started) / seconds
        if frac >= 1 or (args.max_steps and step >= args.max_steps):
            break
        factor = min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * frac))
        for g, lr in zip(optimizer.param_groups, base_lr):
            g["lr"] = lr * factor
        model.train()
        listen_queue = listen_queue or listen.batches(samples, args.listen_batch, listen.heard_length)
        batch = listen_queue.pop()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heard = listen.loss_of(model, [listen.heard_sequence(s[1]) for s in batch])
        running["listen"].append(heard.item())
        heard.backward()
        speak_queue = speak_queue or interleave.batches_of(pool, args.speak_batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            spoken = interleave.loss_of(model, speak_queue.pop())
        running["speak"].append(spoken.item())
        spoken.backward()
        if step % 2 == 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                same = kl_to_self(model, random.sample(texts, args.text_batch))
            running["text"].append(same.item())
            same.backward()
        torch.nn.utils.clip_grad_norm_(lora + audio, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        step += 1
        if step % 100 == 0:
            print(f"step {step}  {frac:.0%} of the time  " + "  ".join(f"{k} {sum(v) / len(v):.3f}" for k, v in running.items() if v)
                  + f"  {(time.time() - started) / step:.2f} s/step  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
            if frac >= 0.3 and sum(running["speak"]) / len(running["speak"]) > args.abort_loss:
                print("ABORT_LOSS speaking loss still above the limit", flush=True)
                sys.exit(3)
            running = {"listen": [], "speak": [], "text": []}
        if step % 1000 == 0:
            model.qwen.save_pretrained(args.out + "_adapter")

    print(f"trained {step} steps", flush=True)
    model.qwen.save_pretrained(args.out + "_adapter")
    torch.save({"emb": model.audio_emb.state_dict(), "head": model.audio_head.state_dict(),
                "speaker": model.speaker_proj.state_dict()}, args.out + "_adapter/audio.pt")
    torch.cuda.empty_cache()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()
        kls = [kl_to_self(model, text_held[0][i:i + 8]).item() for i in range(0, 64, 8)]
    print(f"text KL (LoRA off vs on) on held text: {sum(kls) / len(kls):.3f}", flush=True)
    line, examples = listen.score(model, tokenizer, held, 200, 100)
    print("listen:", line, "\n" + examples, flush=True)
    check_text(model, tokenizer)
    model.qwen = model.qwen.merge_and_unload()
    model.qwen.to(torch.bfloat16)
    model.save(args.out)
    print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
