"""One model that speaks and listens: the word-by-word format turned around.

speak:  <sentence> <word 1> [START] <codes> [END] ...              (interleave.py)
listen: <LISTEN> <frames of chunk 1> [NEXT] <frames of chunk 2> <words> [NEXT] ...
        <frames of the last chunk> <words> [NEXT] <HEARD_ALL> <the last words> <DONE>

A heard frame is one position: the sum of its 7 code embeddings. Words are written one chunk late.

python -m speech.listen overfit      # can it memorize 8 clips, all modes? checks the pipeline
python -m speech.listen train --out checkpoints/listen1
python -m speech.listen eval --ckpt checkpoints/listen1
"""
import argparse
import glob
import math
import random
import re
import time
from collections import deque

from speech import interleave  # keep first: loads pyarrow before torch
from speech.align import encode, keep_mask
from speech.metrics import cer, edits, words as to_words
from speech.tts import QWEN, QwenTTS, snapshot

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

CHUNK = 6  # frames, about half a second
# special tokens of Qwen that no text uses
LISTEN, NEXT, HEARD_ALL, DONE = 151650, 151648, 151649, 151643
# the data/big shards that hold the unseen clips
HELD = ["cvth-0-0000", "cvth-0-0001", "cvth-1-0000", "cvth-1-0001", "porjai-0-0000", "porjai-1-0000",
        "iapp-th-0-0000", "libri-0-0000", "libri-1-0004", "libri-2-0001", "libri-3-0000", "iapp-en-0-0000"]
THAI = re.compile(r"[฀-๿]")
# shards of data/big per source: about 20,000 Thai and 12,000 English clips
SHARDS = {"cvth": 4, "porjai": 4, "iapp-th": 2, "libri": 4, "iapp-en": 2}


def heard_sequence(parts):
    """(inputs, labels) of the listening format. An input is ("text", id) or ("frame", 7 codes)."""
    codes = torch.cat([c for _, c in parts]).long().reshape(-1, 7)
    ends, at = [], 0
    for word, clip in parts:
        at += len(clip) // 7
        ends.append((at, word))
    chunks = math.ceil(len(codes) / CHUNK)
    finished = [[] for _ in range(chunks)]  # word tokens that end in each chunk
    for end, word in ends:
        finished[(end - 1) // CHUNK] += word
    inputs, labels = [("text", LISTEN)], [-100]

    def write(tokens):
        for token in tokens:
            labels[-1] = token  # the position before it predicts it
            inputs.append(("text", token))
            labels.append(-100)

    for k in range(chunks):
        for frame in codes[k * CHUNK:(k + 1) * CHUNK]:
            inputs.append(("frame", frame))
            labels.append(-100)
        write([*(finished[k - 1] if k else []), NEXT])
    inputs.append(("text", HEARD_ALL))
    labels.append(-100)
    write([*finished[-1], DONE])
    return inputs, labels


def text_sequence(ids):
    """Plain language modelling."""
    ids = [*ids, DONE]
    return [("text", i) for i in ids], [*ids[1:], -100]


def frame_embeds(model, frames):
    return model.audio_emb(frames).sum(-2) / 7 ** 0.5


def loss_of(model, sequences):
    """Cross-entropy over the text tokens of (inputs, labels) sequences."""
    width = -(-max(len(i) for i, _ in sequences) // 64) * 64
    table = model.qwen.get_input_embeddings()
    hidden = model.audio_emb.embedding_dim
    embeds = torch.zeros(len(sequences), width, hidden, device="cuda")
    mask = torch.zeros(len(sequences), width, dtype=torch.long, device="cuda")
    labels = torch.full((len(sequences), width), -100, device="cuda")
    for row, (inputs, targets) in enumerate(sequences):
        n = len(inputs)
        is_frame = torch.tensor([k == "frame" for k, _ in inputs], device="cuda")
        texts = [v for k, v in inputs if k == "text"]
        part = embeds[row, :n]
        part[~is_frame] = table(torch.tensor(texts, device="cuda")).to(part.dtype)
        frames = [v for k, v in inputs if k == "frame"]
        if frames:
            part[is_frame] = frame_embeds(model, torch.stack(frames).cuda()).to(part.dtype)
        mask[row, :n] = 1
        labels[row, :n] = torch.tensor(targets, device="cuda")
    out = model.qwen(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
    keep = labels != -100

    def part_loss(states, targets):
        logits = F.linear(states, table.weight)
        return F.cross_entropy(logits.float(), targets, reduction="sum")

    # 151,936 words per position: a whole batch at once does not fit on a 10 GB card
    pairs = zip(out[keep].split(256), labels[keep].split(256))
    total = sum(checkpoint(part_loss, h, y, use_reentrant=False) if torch.is_grad_enabled() else part_loss(h, y)
                for h, y in pairs)
    return total / keep.sum()


@torch.inference_mode()
def transcribe(model, tokenizer, clips):
    """Text of several clips at once. A clip is its [frames, 7] codes, slot offsets included."""
    model.eval()
    n = len(clips)
    table = model.qwen.get_input_embeddings().weight
    queues = [deque([("text", LISTEN), *(("frame", f) for f in c[:CHUNK])]) for c in clips]
    at = [CHUNK] * n  # frames already queued
    heard_all, done = [False] * n, [False] * n
    said = [[] for _ in range(n)]
    in_chunk = [0] * n
    predicted = [DONE] * n
    cache = None
    while not all(done):
        step = torch.zeros(n, 1, table.shape[1], device="cuda")
        for r in range(n):
            if not queues[r] and not done[r]:
                token = predicted[r]
                if token == NEXT and not heard_all[r]:
                    queues[r].append(("text", NEXT))
                    if at[r] < len(clips[r]):
                        queues[r].extend(("frame", f) for f in clips[r][at[r]:at[r] + CHUNK])
                        at[r] += CHUNK
                    else:
                        queues[r].append(("text", HEARD_ALL))
                        heard_all[r] = True
                    in_chunk[r] = 0
                elif token in (DONE, NEXT) or in_chunk[r] >= (60 if heard_all[r] else 20):
                    if heard_all[r]:
                        done[r] = True
                    else:
                        predicted[r] = NEXT  # too many words for one chunk: move on
                        queues[r].append(("text", NEXT))
                        queues[r].extend(("frame", f) for f in clips[r][at[r]:at[r] + CHUNK])
                        if at[r] >= len(clips[r]):
                            queues[r].append(("text", HEARD_ALL))
                            heard_all[r] = True
                        at[r] += CHUNK
                        in_chunk[r] = 0
                else:
                    said[r].append(token)
                    in_chunk[r] += 1
                    queues[r].append(("text", token))
            if n == 1:  # one clip: everything already queued goes in with a single forward pass
                items = list(queues[0]) or [("text", DONE)]
                queues[0].clear()
                step = torch.stack([table[v].float() if k == "text" else frame_embeds(model, v.cuda()).float()
                                    for k, v in items])[None]
                continue
            kind, value = queues[r].popleft() if queues[r] else ("text", DONE)
            step[r, 0] = table[value].float() if kind == "text" else frame_embeds(model, value.cuda()).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.qwen(inputs_embeds=step, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        predicted = F.linear(out.last_hidden_state[:, -1].float(), table.float()).argmax(-1).tolist()
    return [tokenizer.decode(s, skip_special_tokens=True) for s in said]


MAX_HEARD = 150  # frames of one piece, like the longest training clip


def heard_pieces(codec, wav24):
    """A recording -> pieces of [frames, 7] codes, silence cut out the same way as the training data."""
    n = len(wav24) // 2048
    if n < 3:
        return []
    wav = wav24[:n * 2048].cuda()
    codes = torch.from_numpy(encode(codec, wav)).reshape(-1, 7)[:n]
    rms = wav.reshape(n, 2048).pow(2).mean(1).sqrt().cpu()
    keep = keep_mask(rms)
    codes, rms = codes[keep], rms[keep]
    pieces = []
    while len(codes) > MAX_HEARD:  # a long recording: cut at the quietest frame near the limit
        at = MAX_HEARD - 60 + int(rms[MAX_HEARD - 60:MAX_HEARD].argmin()) + 1
        pieces.append(codes[:at])
        codes, rms = codes[at:], rms[at:]
    return pieces + [codes] if len(codes) else pieces


def shard_files():
    """A fixed choice of data/big shards."""
    picker = random.Random(0)
    files = []
    for source, count in SHARDS.items():
        names = sorted(glob.glob(f"data/big/{source}-[0-9]-*.pt"))
        files += picker.sample(names, count)
    return files


def load_listen(tokenizer, training=True, everything=False, patterns=None):
    """(train samples, held-out (text, sample) pairs). Held-out clips are never trained on."""
    if patterns:
        files = sorted({name for p in patterns for name in glob.glob(p)})
    else:
        files = sorted(glob.glob("data/big/*.pt")) if everything else shard_files()
    train = [s for name in files for s in interleave.load(tokenizer, name)[0]] if training else []
    held = [(text, sample) for name in HELD for text, sample, _, _ in
            interleave.load(tokenizer, f"data/big/{name}.pt")[1]]
    return train, held


def batches(items, size, length):
    ordered = random.sample(items, len(items))
    chunk = size * 50
    ordered = [x for i in range(0, len(ordered), chunk) for x in sorted(ordered[i:i + chunk], key=length)]
    out = [ordered[i:i + size] for i in range(0, len(ordered), size)]
    random.shuffle(out)
    return out


def heard_length(sample):
    return sum(len(c) // 7 + len(w) for w, c in sample[1])


def score_tests(model, tokenizer, folder, n=200):
    """WER of every test set made by prepare_aug.py (clips never trained on)."""
    lines = []
    sets = {}
    for name in sorted(glob.glob(f"{folder}/*.pt")):
        held = interleave.load(tokenizer, name)[1]
        sets.setdefault(re.sub(r"-\d-\d{4}\.pt$", "", name.replace("\\", "/").split("/")[-1]), []).extend(held)
    for label, held in sets.items():
        mine = random.Random(1).sample(held, min(n, len(held)))
        clips = [torch.cat([c for _, c in s[1]]).long().reshape(-1, 7) for _, s, _, _ in mine]
        heard = [t for i in range(0, len(clips), 16) for t in transcribe(model, tokenizer, clips[i:i + 16])]
        errors = sum(edits(to_words(h[0]), to_words(t)) for h, t in zip(mine, heard))
        total = sum(len(to_words(h[0])) for h in mine)
        thai = sum(bool(THAI.search(t)) for t in heard)
        lines.append(f"{label} WER {errors / total:.1%} ({len(mine)} clips, {thai} in Thai letters)")
    return "; ".join(lines)


def score(model, tokenizer, held, n_th=100, n_en=50):
    """CER / WER on unseen clips, and the same when the model is given another clip's audio."""
    lines, examples = [], []
    for lang, thai, n in (("th", True, n_th), ("en", False, n_en)):
        mine = [(t, s) for t, s in held if bool(THAI.search(t)) == thai]
        mine = random.Random(1).sample(mine, min(n, len(mine)))
        clips = [torch.cat([c for _, c in s[1]]).long().reshape(-1, 7) for _, s in mine]
        heard = []
        for i in range(0, len(clips), 16):
            heard += transcribe(model, tokenizer, clips[i:i + 16])
        right = wrong = total = total_wrong = 0
        for k, (text, _) in enumerate(mine):
            ref = re.sub(r"^\[[^\]]*\]\s*", "", text)
            other = heard[(k + len(mine) // 2) % len(mine)]
            for hyp, is_right in ((heard[k], True), (other, False)):
                if thai:
                    e, m = cer(ref, hyp)
                else:
                    e, m = edits(to_words(ref), to_words(hyp)), len(to_words(ref))
                if is_right:
                    right, total = right + e, total + m
                else:
                    wrong, total_wrong = wrong + e, total_wrong + m
        kind = "CER" if thai else "WER"
        lines.append(f"{lang} {kind} {right / total:.1%} (wrong audio {wrong / total_wrong:.1%}, {len(mine)} clips)")
        examples += [f"  text : {text}\n  heard: {h.strip()}" for (text, _), h in list(zip(mine, heard))[:3]]
    return "; ".join(lines), "\n".join(examples)


def text_samples(tokenizer, path, held=False):
    """Sequences of plain text from make_text.py, cut to 128 tokens."""
    data = torch.load(path, weights_only=False)["held" if held else "train"]
    sequences = [text_sequence(tokenizer(d["text"])["input_ids"][:320 if d["kind"] in ("chat", "thai") else 128])
                 for d in data]
    return (sequences, [d["kind"] for d in data]) if held else sequences


def distill_loss(model, teacher, sequences):
    """KL(teacher || model) over the next-word distribution at every text position: the original Qwen as the guide."""
    width = -(-max(len(i) for i, _ in sequences) // 64) * 64
    table = model.qwen.get_input_embeddings()
    ids = torch.zeros(len(sequences), width, dtype=torch.long, device="cuda")
    mask = torch.zeros_like(ids)
    for row, (inputs, targets) in enumerate(sequences):
        ids[row, :len(inputs)] = torch.tensor([v for _, v in inputs], device="cuda")
        mask[row, :len(inputs)] = 1
    keep = torch.zeros_like(mask, dtype=torch.bool)
    for row, (_, targets) in enumerate(sequences):
        keep[row, :len(targets)] = torch.tensor(targets, device="cuda") != -100
    with torch.no_grad():
        guide = teacher.model(input_ids=ids, attention_mask=mask).last_hidden_state[keep]
    out = model.qwen(inputs_embeds=table(ids), attention_mask=mask).last_hidden_state[keep]

    def part_loss(states, guide_states):
        want = F.log_softmax(F.linear(guide_states, teacher.lm_head.weight).float(), -1)
        have = F.log_softmax(F.linear(states, table.weight).float(), -1)
        return (want.exp() * (want - have)).sum()

    total = sum(checkpoint(part_loss, h, g, use_reentrant=False) for h, g in zip(out.split(256), guide.split(256)))
    return total / keep.sum()


@torch.inference_mode()
def text_score(model, tokenizer, held, size=16):
    """Perplexity of held texts (written by the original model, and real sentences)."""
    model.eval()
    lines = []
    for kind in ("written", "real"):
        mine = [h for h, d in zip(held[0], held[1]) if d == kind]
        losses = []
        for i in range(0, len(mine), size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses.append(loss_of(model, mine[i:i + size]).item())
        lines.append(f"{kind} ppl {math.exp(sum(losses) / len(losses)):.1f}")
    return ", ".join(lines)


@torch.inference_mode()
def write(model, tokenizer, prompts, length=40):
    """Greedy continuation of prompts by the model alone."""
    model.eval()
    table = model.qwen.get_input_embeddings()
    results = []
    for prompt in prompts:
        ids = tokenizer(prompt)["input_ids"]
        for _ in range(length):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.qwen(inputs_embeds=table(torch.tensor([ids], device="cuda"))).last_hidden_state[:, -1]
            nxt = int(F.linear(h, table.weight).float().argmax())
            if nxt == DONE:
                break
            ids.append(nxt)
        results.append(tokenizer.decode(ids))
    return results


def optimizer_for(model, lr, lr_audio):
    qwen = list(model.qwen.parameters())
    audio = [*model.audio_emb.parameters(), *model.audio_head.parameters(), *model.speaker_proj.parameters()]
    return bnb.optim.AdamW8bit([{"params": qwen, "lr": lr}, {"params": audio, "lr": lr_audio}],
                               weight_decay=0.01), qwen + audio


def update(model, optimizer, params, loss):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()
    optimizer.zero_grad()


def overfit(model, tokenizer, args):
    records = [r for r in interleave.records("data/big/cvth-0-0000.pt") if len(r[1]) <= 8][:4]
    records += [r for r in interleave.records("data/big/libri-0-0000.pt") if len(r[1]) <= 8][:4]
    speaking = [(tokenizer(t)["input_ids"],
                 [(tokenizer(w)["input_ids"], c) for w, c in zip(words, codes.split([f * 7 for f in frames]))],
                 ([emb], 0))
                for t, words, codes, frames, _, _, _, emb in records]
    hearing = [heard_sequence(s[1]) for s in speaking]
    texts = [text_sequence(s[0]) for s in speaking]
    optimizer, params = optimizer_for(model, args.lr, args.lr_audio)
    for step in range(1, 241):
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kind = step % 3
            loss = (interleave.loss_of(model, speaking) if kind == 0
                    else loss_of(model, hearing if kind == 1 else texts))
        update(model, optimizer, params, loss)
        if step % 30 in (0, 1, 2):
            print(f"step {step}  {('speak', 'listen', 'text')[kind]} loss {loss.item():.3f}", flush=True)
    clips = [torch.cat([c for _, c in s[1]]).long().reshape(-1, 7) for s in speaking]
    heard = transcribe(model, tokenizer, clips)
    for r, h in zip(records, heard):
        print(f"text : {r[0]}\nheard: {h.strip()}", flush=True)
    print(f"listen: {sum(h.strip() == r[0].strip() for r, h in zip(records, heard))}/8 exact")
    spoken = interleave.speak(model, tokenizer, [r[0] for r in records], speakers=[r[7] for r in records])
    same = total = 0
    for r, frames in zip(records, spoken):
        want = r[2].numpy().reshape(-1, 7) % 4096
        m = min(len(want), len(frames))
        same += int((want[:m] == frames[:m]).sum())
        total += want.size
    print(f"speak: {same / total:.1%} of the codes reproduced", flush=True)


def train(model, tokenizer, args):
    loading = time.time()
    samples, held = load_listen(tokenizer, everything=args.all, patterns=args.data)
    if args.limit:
        samples = random.sample(samples, args.limit)
    print(f"loaded in {time.time() - loading:.0f} s", flush=True)
    # speaking is replayed on what the starting model was last trained on, so it is not forgotten
    replay = [s for d in ("data/thaiser", "data/synth", "data/en5k") for s in interleave.load(tokenizer, d)[0]]
    print(f"listen {len(samples)}  held {len(held)}  speak replay {len(replay)}", flush=True)
    texts = text_samples(tokenizer, args.text) if args.text else []
    # "thai" texts come from a bigger teacher: learned by plain next-word loss; the rest follow the guide model (KL)
    kinds = [d["kind"] for d in torch.load(args.text, weights_only=False)["train"]] if args.text else []
    thai_ids = [i for i, k in enumerate(kinds) if k == "thai"]
    other_ids = [i for i, k in enumerate(kinds) if k != "thai"]
    text_held = text_samples(tokenizer, args.text, held=True) if args.text else None
    if texts:
        print(f"text {len(texts)}  held {len(text_held[0])}", flush=True)
        print("text before:", text_score(model, tokenizer, text_held), flush=True)
        for w in write(model, tokenizer, ["The capital of France is", "ประเทศไทยมีจังหวัดทั้งหมด"]):
            print("  ", w.replace("\n", " "), flush=True)
    teacher = None
    if args.distill:
        teacher = AutoModelForCausalLM.from_pretrained(snapshot(args.teacher), local_files_only=True,
                                                       torch_dtype=torch.bfloat16).cuda().eval()
        teacher.requires_grad_(False)
    optimizer, params = optimizer_for(model, args.lr, args.lr_audio)
    per_epoch = math.ceil(len(samples) / args.batch_size)
    total = per_epoch * args.epochs
    warmup = min(200, total // 10 + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup,
                                 0.5 * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, total - warmup)))))
    speak_queue = []
    if args.tests:
        print("before:", score_tests(model, tokenizer, args.tests), flush=True)
        torch.cuda.empty_cache()
    step, started, running = 0, time.time(), {"listen": [], "speak": [], "text": []}
    for epoch in range(args.epochs):
        for batch in batches(samples, args.batch_size, heard_length):
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_of(model, [heard_sequence(s[1]) for s in batch])
            running["listen"].append(loss.item())
            loss.backward()
            if step % args.replay_every == 0:
                speak_queue = speak_queue or interleave.batches_of(replay, args.replay_size)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    spoken = interleave.loss_of(model, speak_queue.pop())
                running["speak"].append(spoken.item())
                spoken.backward()
            if texts and step % args.text_every == 0:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if thai_ids:
                        n_thai = round(args.text_size * args.thai_share)
                        learn = [texts[i] for i in random.sample(thai_ids, n_thai)]
                        follow = [texts[i] for i in random.sample(other_ids, args.text_size - n_thai)]
                        written = loss_of(model, learn) * args.thai_share + \
                            distill_loss(model, teacher, follow) * (1 - args.thai_share)
                    else:
                        batch_text = random.sample(texts, args.text_size)
                        written = (distill_loss(model, teacher, batch_text) if teacher
                                   else loss_of(model, batch_text))
                running["text"].append(written.item())
                (written * args.text_weight).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % args.save_every == 0:
                model.save(args.out + "_last")
            late = args.hours and time.time() - started > args.hours * 3600
            if late:
                break
            if step % 100 == 0:
                print(f"step {step}/{total}  " + "  ".join(f"{k} {sum(v) / len(v):.3f}" for k, v in running.items() if v)
                      + f"  {(time.time() - started) / step:.2f} s/step  "
                        f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
                running = {"listen": [], "speak": [], "text": []}
        model.save(args.out)
        torch.cuda.empty_cache()
        line, examples = score(model, tokenizer, held, 200, 100)
        print(f"epoch {epoch + 1}: {line}\n{examples}", flush=True)
        if texts:
            print("text:", text_score(model, tokenizer, text_held), flush=True)
            for w in write(model, tokenizer, ["The capital of France is", "ประเทศไทยมีจังหวัดทั้งหมด"]):
                print("  ", w.replace("\n", " "), flush=True)
            from speech import chat
            for q in ("What is the capital of France?", "สวัสดี คุณชื่ออะไร", "แนะนำเมนูมื้อเย็นหน่อย"):
                print("  chat:", q, "->", chat.reply(model, tokenizer, [], q, temperature=0), flush=True)
        if args.tests:
            print(f"tests {epoch + 1}: {score_tests(model, tokenizer, args.tests)}", flush=True)
        torch.cuda.empty_cache()
        if late:
            print(f"stopped at the time limit, step {step}/{total}", flush=True)
            break
    print("DONE", args.out, flush=True)


def evaluate(model, tokenizer, args):
    _, held = load_listen(tokenizer, training=False)
    line, examples = score(model, tokenizer, held, 200, 100)
    print(examples)
    print(line, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["overfit", "train", "eval"])
    p.add_argument("--ckpt", default="checkpoints/clone_v3")
    p.add_argument("--out", default="checkpoints/listen1")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--replay-every", type=int, default=3, help="one speaking batch every so many steps")
    p.add_argument("--replay-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-audio", type=float, default=1e-4)
    p.add_argument("--all", action="store_true", help="listen to every shard of data/big")
    p.add_argument("--data", nargs="+", help="listen to these files instead (glob patterns)")
    p.add_argument("--text", help="text.pt from data_prep/make_text.py: plain text mixed in to keep writing ability")
    p.add_argument("--distill", action="store_true", help="text batches learn from the original Qwen's distribution (KL)")
    p.add_argument("--teacher", default=QWEN, help="model repo whose next-word distribution the text batches follow")
    p.add_argument("--fp32", action="store_true", help="keep weights in fp32 (autocast still bf16) so small updates are not rounded away")
    p.add_argument("--text-weight", type=float, default=1.0, help="multiplier on the text loss")
    p.add_argument("--thai-share", type=float, default=0.5, help="share of each text batch taken from the bigger teacher's Thai answers")
    p.add_argument("--text-every", type=int, default=2, help="one text batch every so many steps")
    p.add_argument("--text-size", type=int, default=16)
    p.add_argument("--tests", help="folder of test sets from prepare_aug.py, scored before and after each epoch")
    p.add_argument("--limit", type=int, help="train on so many clips only (for testing)")
    p.add_argument("--save-every", type=int, default=1000, help="steps between saves to <out>_last")
    p.add_argument("--hours", type=float, help="stop, score and save after this long")
    p.add_argument("--memory", type=float, default=0.85, help="share of the card to use")
    args = p.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(args.memory)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
    model = QwenTTS(args.ckpt, full=True)
    if not args.fp32:
        model.qwen.to(torch.bfloat16)
    model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    {"overfit": overfit, "train": train, "eval": evaluate}[args.command](model, tokenizer, args)


if __name__ == "__main__":
    main()
