"""TTS that reads word by word.

<whole sentence> <word 1> [START] <codes 1> [END] <word 2> [START] <codes 2> [END] ...

[END] means "next word": when speaking, the words are fed in one at a time, so none can be skipped.

python -m speech.interleave overfit                  # can it memorize 8 clips? checks the pipeline
python -m speech.interleave train
python -m speech.interleave eval --ckpt checkpoints/interleave
Add --data data/mix.pt (from prepare_mix.py) for Thai + English. A sentence may start with a
speaker tag such as [lj] or [iapp-th].
"""
import argparse
import glob
import math
import os
import random
import re
import time
from collections import deque
from itertools import zip_longest

from speech.tts import QWEN, START, END, QwenTTS, codes_to_wav, load_whisper, snapshot  # keep first: loads pyarrow
from speech.metrics import edits, words as to_words
from speech.batching import length_batches
from speech.align import Aligner, split_words
from speech.metrics import cer
from speech import speaker

import bitsandbytes as bnb
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from transformers import AutoTokenizer

MAX_WORD_FRAMES = 30  # about 2.5 s; a word that runs longer is cut off


def split(sentence):
    """(the whole sentence as the model sees it, its words) from text a person typed."""
    tag, body = re.match(r"\s*(\[[^\]]*\])?\s*(.*)", sentence, re.S).groups()
    words = split_words(body)
    body = "".join(words) if re.search(r"[\u0E00-\u0E7F]", body) else " ".join(body.split())
    return (f"{tag} {body}" if tag else body), words


def records(path):
    """Clips of a data file, or of every file in a data folder, in one shape."""
    for name in sorted(glob.glob(os.path.join(path, "*.pt"))) if os.path.isdir(path) else [path]:
        data = torch.load(name, weights_only=True)
        for i in range(len(data["text"])):
            if not data["words"][i]:
                continue
            if "frames" in data:  # prepare_big.py
                codes, frames = data["codes"][i], data["frames"][i]
                words, voice, emb = data["words"][i], data["speaker"][i], data["emb"][i]
            else:
                codes = torch.cat(data["codes"][i]).to(torch.int16)
                frames = [len(c) // 7 for c in data["codes"][i]]
                words = data["words"][i] if "val" in data else [" " + w for w in data["words"][i]]
                voice = emb = None
            yield (data["text"][i], words, codes, frames, data["val"][i] if "val" in data else None,
                   data["source"][i] if "source" in data else "lj", voice, emb)


def load(tokenizer, path="data/lj_align.pt", n_val=200):
    """Return (train, held-out). A sample is (sentence ids, [(word ids, codes), ...], voice) where
    voice is None or (speaker vectors of the same person, index of this clip's own). The held-out
    ones come as (text, sample, source, [codes])."""
    ids = {}  # words repeat a lot: tokenize each one once

    def token_ids(word):
        if word not in ids:
            ids[word] = tokenizer(word)["input_ids"]
        return ids[word]

    voices, held, train = {}, [], []
    for n, (text, words, codes, frames, val, source, voice, emb) in enumerate(records(path)):
        parts = list(zip(map(token_ids, words), codes.split([f * 7 for f in frames])))
        clone = None
        if emb is not None:
            bank = voices.setdefault(voice, []) if voice else []
            bank.append(emb)
            clone = (bank, len(bank) - 1)
        sample = (tokenizer(text)["input_ids"], parts, clone)
        if val is None:  # lj_align.pt carries no split
            train.append((text, sample, source, [codes]))
        elif val:
            held.append((text, sample, source, [codes]))
        else:
            train.append(sample)
    if train and len(train[0]) == 4:
        random.Random(0).shuffle(train)  # same split as train.py and eval_lj.py
        held, train = train[:n_val], [t[1] for t in train[n_val:]]
    return train, held


def reference(clone):
    """A speaker vector from another clip of the same person, if there is one."""
    bank, own = clone
    other = random.randrange(len(bank))
    if other == own and len(bank) > 1:
        other = (other + 1) % len(bank)
    return bank[other]


def length(sample):
    text, parts = sample[:2]
    return 1 + len(text) + sum(len(w) + len(c) + 2 for w, c in parts)


def batches_of(samples, size):
    # length_batches sorts by len(s[0]) + len(s[1]), so hand it stand-ins with the real length
    keyed = [(range(length(s)), "", s) for s in samples]
    return [[k[2] for k in batch] for batch in length_batches(keyed, size)]


def loss_of(model, batch):
    device = "cuda"
    width = -(-max(length(s) for s in batch) // 64) * 64
    hidden = model.audio_emb.embedding_dim
    embeds = torch.zeros(len(batch), width, hidden, device=device)
    mask = torch.zeros(len(batch), width, dtype=torch.long, device=device)
    labels = torch.full((len(batch), width), -100, device=device)
    for row, (text, parts, clone) in enumerate(batch):
        ids, is_audio, targets = list(text), [False] * len(text), [-100] * len(text)
        for word, codes in parts:
            ids += word
            is_audio += [False] * len(word)
            targets += [-100] * len(word)
            audio = [START, *codes.tolist(), END]
            ids += audio
            is_audio += [True] * len(audio)
            targets += [*audio[1:], -100]  # position t predicts token t+1
        ids = torch.tensor(ids, device=device)
        is_audio = torch.tensor(is_audio, device=device)
        n = len(ids)
        # one clip in ten trains without a voice, so the model also works without a reference
        first = int(clone is not None and not (model.training and random.random() < 0.1))
        if first:
            vector = reference(clone).to(device).float()
            embeds[row, 0] = model.speaker_proj(vector).to(embeds.dtype)
        part = embeds[row, first:first + n]
        part[~is_audio] = model.embed_text(ids[~is_audio]).to(part.dtype)
        part[is_audio] = model.audio_emb(ids[is_audio]).to(part.dtype)
        mask[row, :first + n] = 1
        labels[row, first:first + n] = torch.tensor(targets, device=device)
    out = model.qwen(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
    keep = labels != -100
    return F.cross_entropy(model.audio_head(out[keep]).float(), labels[keep])


@torch.inference_mode()
def speak(*args, **kwargs):
    """Speech for several sentences at once: [frames, 7] codes each (see speak_iter for the arguments)."""
    steps = speak_iter(*args, **kwargs)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def speak_iter(model, tokenizer, sentences, temperature=0.0, top_p=0.9, repetition=1.0, speakers=None, prompts=None):
    """speak as a generator: with one sentence it yields the token ids made so far after every whole frame
    (7 tokens), and returns the [frames, 7] codes at the end. Greedy at temperature 0.

    prompts: per sentence, [(word, codes), ...] of a real clip that is read first, so the model
    continues in that voice. It is not part of the returned speech."""
    model.eval()
    n = len(sentences)
    queues, todo = [], []
    for row, sentence in enumerate(sentences):
        full, words = split(sentence)
        prompt = prompts[row] if prompts else []
        if prompt:
            before = "".join(w for w, _ in prompt)
            full = before + full if re.search(r"[\u0E00-\u0E7F]", full) else f"{before.strip()} {full}"
        ids = [tokenizer(w)["input_ids"] for w in words]
        # inputs are ("text", id) or ("audio", id)
        queue = deque(("text", i) for i in tokenizer(full)["input_ids"])
        for word, clip in prompt:  # the reference clip, word by word, as it really sounded
            queue.extend(("text", i) for i in tokenizer(word)["input_ids"])
            queue.extend(("audio", a) for a in (START, *clip.tolist(), END))
        queue.extend(("text", i) for i in ids[0])
        queue.append(("audio", START))
        queues.append(queue)
        todo.append(deque(ids[1:]))
    codes = [[] for _ in range(n)]
    in_word = [0] * n  # audio tokens made for the current word
    predicted, done = [None] * n, [False] * n
    text_table = model.qwen.get_input_embeddings().weight
    cache = None
    if speakers is not None:  # one speaker vector per sentence, read before the text
        with torch.autocast("cuda", dtype=torch.bfloat16):
            voice = model.speaker_proj(torch.stack(speakers).cuda().float())[:, None]
            cache = model.qwen(inputs_embeds=voice.to(torch.bfloat16), use_cache=True).past_key_values
    while not all(done):
        kinds, ids = [], []
        for r in range(n):
            if queues[r]:
                kind, token = queues[r].popleft()
            else:
                kind, token = "audio", predicted[r] if not done[r] else END
                if not done[r]:
                    if token == END:  # word finished: force the next one in
                        in_word[r] = 0
                        if todo[r]:
                            queues[r].extend(("text", i) for i in todo[r].popleft())
                            queues[r].append(("audio", START))
                        else:
                            done[r] = True
                    else:
                        codes[r].append(token)
                        in_word[r] += 1
                        if n == 1 and len(codes[0]) % 7 == 0:
                            yield codes[0]
            kinds.append(kind == "audio")
            ids.append(token)
        is_audio = torch.tensor(kinds, device="cuda")
        ids = torch.tensor(ids, device="cuda")
        step = torch.where(
            is_audio[:, None],
            model.audio_emb(ids.masked_fill(~is_audio, 0)).float(),
            text_table[ids.masked_fill(is_audio, 0)].float(),
        )[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.qwen(inputs_embeds=step, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = model.audio_head(out.last_hidden_state[:, -1].float())
        allowed = torch.full_like(logits, float("-inf"))
        for r in range(n):
            slot = in_word[r] % 7
            if slot or in_word[r] < MAX_WORD_FRAMES * 7:
                allowed[r, slot * 4096:(slot + 1) * 4096] = 0
            if slot == 0 and in_word[r]:
                allowed[r, END] = 0
        if repetition != 1.0:  # push down codes used in the last 12 frames, to break loops
            for r in range(n):
                recent = codes[r][-84:]
                if recent:
                    seen = logits[r, recent]
                    logits[r, recent] = torch.where(seen > 0, seen / repetition, seen * repetition)
        logits = logits + allowed
        if temperature:
            probs = (logits / temperature).softmax(-1)
            ordered, index = probs.sort(descending=True)
            ordered = ordered.masked_fill(ordered.cumsum(-1) - ordered > top_p, 0)
            predicted = index.gather(1, torch.multinomial(ordered, 1))[:, 0].tolist()
        else:
            predicted = logits.argmax(-1).tolist()
    return [np.array(c[:len(c) // 7 * 7], dtype=np.int64).reshape(-1, 7) % 4096 for c in codes]


def optimizer_for(model, lr, lr_audio):
    qwen = list(model.qwen.parameters())
    audio = [*model.audio_emb.parameters(), *model.audio_head.parameters(), *model.speaker_proj.parameters()]
    optimizer = bnb.optim.AdamW8bit(
        [{"params": qwen, "lr": lr}, {"params": audio, "lr": lr_audio}], weight_decay=0.01)
    return optimizer, qwen + audio


def step_on(model, batch):
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return loss_of(model, batch)


def overfit(model, tokenizer, args):
    data = [r for r in records(args.data) if len(r[1]) <= 8][:8]
    batch = [(tokenizer(text)["input_ids"],
              [(tokenizer(w)["input_ids"], c) for w, c in zip(words, codes.split([f * 7 for f in frames]))],
              None if emb is None else ([emb], 0))
             for text, words, codes, frames, _, _, _, emb in data]
    optimizer, params = optimizer_for(model, args.lr, args.lr_audio)
    for step in range(1, 151):
        loss = step_on(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        if step % 30 == 0:
            print(f"step {step}  loss {loss.item():.3f}", flush=True)
    vectors = None if data[0][7] is None else [r[7] for r in data]
    spoken = speak(model, tokenizer, [r[0] for r in data], speakers=vectors)
    same = total = 0
    for r, frames in zip(data, spoken):
        want = r[2].numpy().reshape(-1, 7) % 4096
        m = min(len(want), len(frames))
        same += int((want[:m] == frames[:m]).sum())
        total += want.size
    print(f"overfit: {same / total:.1%} of the codes reproduced")


def train(model, tokenizer, args):
    samples, held = load(tokenizer, args.data)
    val = [s for _, s, _, _ in held]
    print(f"train {len(samples)}  val {len(val)}", flush=True)
    optimizer, params = optimizer_for(model, args.lr, args.lr_audio)
    per_epoch = math.ceil(len(samples) / args.batch_size)
    total = math.ceil(per_epoch / args.accum) * args.epochs
    warmup = min(200, total // 10 + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup,
                                 0.5 * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, total - warmup)))))
    step, started, best = 0, time.time(), float("inf")
    for epoch in range(args.epochs):
        running = 0.0
        for i, batch in enumerate(batches_of(samples, args.batch_size)):
            loss = step_on(model, batch)
            (loss / args.accum).backward()
            running += loss.item()
            if (i + 1) % args.accum and i + 1 != per_epoch:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 1000 == 0:
                model.save(args.out + "_last")
            if step % 50 == 0:
                print(f"step {step}/{total}  loss {running / (i + 1):.3f}  "
                      f"{(time.time() - started) / step:.2f} s/step  "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        model.eval()
        losses = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for lang, thai in (("th", True), ("en", False)):
                mine = [s for text, s, _, _ in held if bool(re.search(r"[\u0E00-\u0E7F]", text)) == thai]
                if mine:
                    losses[lang] = sum(loss_of(model, mine[i:i + 8]).item() * len(mine[i:i + 8])
                                       for i in range(0, len(mine), 8)) / len(mine)
        score = sum(losses.values()) / len(losses)
        print(f"epoch {epoch + 1}: train {running / per_epoch:.3f}  val {score:.3f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in losses.items()), flush=True)
        model.save(args.out + "_last")
        if score < best:
            best = score
            model.save(args.out)
    print("DONE", flush=True)


def thai_ears():
    """Speech-to-text for Thai: the same CTC model that aligns the words."""
    aligner = Aligner("th")
    names = {i: c for c, i in aligner.vocab.items()}

    def hear(wav24):
        best = aligner.emission(AF.resample(wav24, 24000, 16000).cuda())[0].argmax(-1).tolist()
        keep = [t for k, t in enumerate(best) if t != aligner.blank and (not k or t != best[k - 1])]
        return "".join(names[t] for t in keep).replace("|", "").replace("[UNK]", "")

    return hear


def evaluate(model, tokenizer, args):
    _, held = load(tokenizer, args.data)
    try:
        whisper = load_whisper()
    except Exception as e:  # the rented machine may lack what CTranslate2 needs
        whisper = None
        print("no English speech-to-text here:", str(e)[:100], flush=True)

    def english(wav):
        return "".join(s.text for s in whisper.transcribe(
            AF.resample(wav, 24000, 16000).numpy(), language="en")[0])

    def voice_of(wav):
        return speaker.embed(AF.resample(wav, 24000, 16000))

    hear_thai = None
    for lang, thai in (("th", True), ("en", False)):
        groups = {}
        for h in held:
            if bool(re.search(r"[\u0E00-\u0E7F]", h[0])) == thai:
                groups.setdefault(h[2], []).append(h)
        # an equal share of every source
        mine = [h for row in zip_longest(*groups.values()) for h in row if h is not None][:args.n]
        if not mine or (not thai and whisper is None):
            continue
        if thai:
            hear_thai = hear_thai or thai_ears()
        texts = [h[0] for h in mine]
        refs = None if mine[0][1][2] is None else [reference(h[1][2]) for h in mine]
        errors = {"model": 0, "original audio": 0}
        total, alike = 0, {"model": [], "original audio": []}
        spoken = []
        for start in range(0, len(mine), 8):
            torch.cuda.empty_cache()
            spoken += speak(model, tokenizer, texts[start:start + 8], repetition=args.repetition,
                            speakers=None if refs is None else refs[start:start + 8])
        for k, (h, frames) in enumerate(zip(mine, spoken)):
            ref = re.sub(r"^\[[^\]]*\]\s*", "", h[0])
            original = torch.cat(h[3]).numpy().astype(np.int64).reshape(-1, 7) % 4096
            heard = {}
            for name, codes in (("model", frames), ("original audio", original)):
                heard[name] = ""
                if len(codes):
                    wav = torch.from_numpy(codes_to_wav(codes))
                    if name == "model" and k < 5:
                        sf.write(f"{args.ckpt}/{lang}{k}.wav", wav.numpy(), 24000)
                    if refs is not None:
                        vector = voice_of(wav)
                        alike[name].append((float(vector @ refs[k].float()),
                                      float(vector @ refs[(k + len(mine) // 2) % len(mine)].float())))
                    heard[name] = (hear_thai if thai else english)(wav)
                if thai:
                    e, n = cer(ref, heard[name])
                else:
                    e, n = edits(to_words(ref), to_words(heard[name])), len(to_words(ref))
                errors[name] += e
            total += n
            if k < 5:
                print(f"text : {ref}\nheard: {heard['model'].strip()[:200]}", flush=True)
        kind = "CER" if thai else "WER"
        for name, e in errors.items():
            print(f"{lang} {name}: {kind} {e / total:.1%} over {len(mine)} new sentences", flush=True)
        for name, scores in alike.items():
            if scores:
                target, other = np.mean(scores, axis=0)
                print(f"{lang} {name}: voice similarity to the reference speaker {target:.3f}, "
                      f"to an unrelated speaker {other:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["overfit", "train", "eval"])
    p.add_argument("--ckpt", default="checkpoints/pretrain_vast", help="model to start from or to evaluate")
    p.add_argument("--out", default="checkpoints/interleave")
    p.add_argument("--data", default="data/lj_align.pt")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-audio", type=float, default=5e-4)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--repetition", type=float, default=1.3, help="penalty used when speaking in eval")
    args = p.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(0.85)
    tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
    model = QwenTTS(args.ckpt, full=True)
    model.qwen.to(torch.bfloat16)
    {"overfit": overfit, "train": train, "eval": evaluate}[args.command](model, tokenizer, args)


if __name__ == "__main__":
    main()
