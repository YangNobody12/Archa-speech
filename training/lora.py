"""Polish a trained checkpoint with LoRA on a 10 GB card; the audio layers train in full.

python -m training.lora --ckpt checkpoints/clone --data data/lora --out checkpoints/clone_lora
"""
import argparse
import math
import random
import re
import time

from speech import interleave  # keep first: loads pyarrow before torch
from speech.tts import QWEN, QwenTTS, snapshot

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer


def validate(model, held):
    model.eval()
    scores = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, keep in (("synthetic", lambda h: h[2] == "synth"),
                           ("thai", lambda h: h[2] != "synth" and re.search(r"[฀-๿]", h[0])),
                           ("english", lambda h: not re.search(r"[฀-๿]", h[0]))):
            mine = [h[1] for h in held if keep(h)][:200]
            if mine:
                torch.manual_seed(0)
                random.seed(0)
                scores[name] = sum(interleave.loss_of(model, mine[i:i + 8]).item() * len(mine[i:i + 8])
                                   for i in range(0, len(mine), 8)) / len(mine)
    random.seed()
    return "  ".join(f"{k} {v:.3f}" for k, v in scores.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/clone")
    p.add_argument("--data", default="data/lora")
    p.add_argument("--out", default="checkpoints/clone_lora")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA weights")
    p.add_argument("--lr-audio", type=float, default=2e-5, help="audio and speaker layers")
    p.add_argument("--limit", type=int, help="train on so many clips only (for testing)")
    args = p.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
    train, held = interleave.load(tokenizer, args.data)
    if args.limit:
        train = random.sample(train, args.limit)
    print(f"train {len(train)}  held {len(held)}", flush=True)

    model = QwenTTS(args.ckpt, full=True)
    model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.qwen = get_peft_model(model.qwen, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.qwen.print_trainable_parameters()
    lora = [p for p in model.qwen.parameters() if p.requires_grad]
    audio = [*model.audio_emb.parameters(), *model.audio_head.parameters(), *model.speaker_proj.parameters()]
    optimizer = bnb.optim.AdamW8bit([{"params": lora, "lr": args.lr}, {"params": audio, "lr": args.lr_audio}],
                                    weight_decay=0.01)
    per_epoch = math.ceil(len(train) / args.batch_size)
    total = per_epoch * args.epochs
    warmup = min(100, total // 10 + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup,
                                 0.5 * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, total - warmup)))))
    print("before:", validate(model, held), flush=True)
    step, started = 0, time.time()
    for epoch in range(args.epochs):
        running = 0.0
        for i, batch in enumerate(interleave.batches_of(train, args.batch_size)):
            loss = interleave.step_on(model, batch)
            loss.backward()
            running += loss.item()
            torch.nn.utils.clip_grad_norm_(lora + audio, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{total}  loss {running / (i + 1):.3f}  {(time.time() - started) / step:.2f} s/step  "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        print(f"epoch {epoch + 1}: train {running / per_epoch:.3f}  val {validate(model, held)}", flush=True)
        model.qwen.save_pretrained(args.out + "_adapter")
        torch.save({"emb": model.audio_emb.state_dict(), "head": model.audio_head.state_dict(),
                    "speaker": model.speaker_proj.state_dict()}, args.out + "_adapter/audio.pt")

    # fold the LoRA weights into Qwen, so the result loads like any other checkpoint
    model.qwen = model.qwen.merge_and_unload()
    model.qwen.to(torch.bfloat16)
    model.save(args.out)
    print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
