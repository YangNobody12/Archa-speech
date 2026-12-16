"""About 500,000 Thai + English clips for voice cloning -> data/big/*.pt

python -m data_prep.prepare_big --download              # fetch the datasets (about 70 GB)
python -m data_prep.prepare_big --source cvth --worker 0 --workers 2

Every clip is aligned word by word, has its silence cut out (trim_silence.py) and carries a
speaker vector (speaker.py). Results are written every SHARD clips; a finished worker leaves a
.done file and is skipped when started again.
"""
# pyarrow must be imported before torch, otherwise it crashes on Windows
import pyarrow.parquet as pq

import argparse
import glob
import hashlib
import io
import os
import random
import re
import time

from speech.tts import DATASET, HUB, LLAMA_TOKENIZER, QWEN, codes_to_wav, load_codec, load_samples, normalize, snapshot
from speech.align import FRAME, MIN_SCORE, Aligner, cut, split_words
from speech.align import encode
from speech.align import keep_mask
from speech import speaker

import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import AutoTokenizer

TARGET = {"cvth": 130_000, "porjai": 80_000, "iapp-th": 40_000, "libri": 200_000, "iapp-en": 37_000, "lj": 13_100}
THAI = ("cvth", "porjai", "iapp-th")
SHARD = 2000
N_VAL = 200  # held-out clips per source
MAX_FRAMES = 150  # after the silence is cut
MAX_SECONDS = 16  # before
CV = "datasets--fixie-ai--common_voice_17_0"
PORJAI = "datasets--CMKL--Porjai-Thai-voice-dataset-central"
LIBRI = "datasets--mythicinfinity--libritts_r"
LJ = "datasets--MikhailT--lj-speech"


def download():
    from huggingface_hub import list_repo_files, snapshot_download

    def get(repo, patterns, kind="dataset"):
        snapshot_download(repo.split("--", 1)[1].replace("--", "/"), repo_type=kind, allow_patterns=patterns,
                          cache_dir=HUB, max_workers=8)
        print("ready:", repo, flush=True)

    other = sorted(f for f in list_repo_files("mythicinfinity/libritts_r", repo_type="dataset")
                   if f.startswith("data/train.other.500/"))
    get("models--Qwen--Qwen2.5-0.5B", ["*token*", "config.json", "*.txt", "vocab.json"], "model")
    get("models--unsloth--Llama-3.2-1B", ["*token*", "config.json"], "model")
    get("models--hubertsiuzdak--snac_24khz", ["*.json", "pytorch_model.bin"], "model")
    get("models--airesearch--wav2vec2-large-xlsr-53-th", ["*.json", "pytorch_model.bin"], "model")
    get("models--microsoft--wavlm-base-plus-sv", ["*.json", "pytorch_model.bin"], "model")
    get(DATASET, [f"data/train-{i:05d}-*" for i in (0, 1, 7, 8)])
    get(CV, ["th/validated/*"])
    get(PORJAI, [f"data/train-{i:05d}-*" for i in range(6)])
    get(LIBRI, ["data/train.clean.100/*", "data/train.clean.360/*", *other[: len(other) * 2 // 5]])
    get(LJ, ["data/*"])


def rows(pattern: str, columns: list[str], worker: int, workers: int):
    files = sorted(glob.glob(os.path.join(HUB, pattern), recursive=True))
    assert files, f"nothing matches {pattern}"
    for path in files[worker::workers]:
        for batch in pq.ParquetFile(path).iter_batches(100, columns=columns):
            yield from batch.to_pylist()


def audio_of(row):
    audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    if not 0.3 * rate < len(audio) <= MAX_SECONDS * rate:
        return None
    return AF.resample(torch.from_numpy(audio).cuda(), rate, 24000)


def candidates(source: str, worker: int, workers: int):
    """Yield (text, speaker or None, 24 kHz audio or None, SNAC codes or None)."""
    if source.startswith("iapp"):
        tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
        for shard in ("00000", "00001") if source == "iapp-th" else ("00007", "00008"):
            samples = load_samples(tokenizer, shard=shard)
            random.Random(0).shuffle(samples)  # held-out Thai sentences stay the ones used before
            for ids, codes in samples[worker::workers]:
                text = tokenizer.decode(ids)
                if source == "iapp-en" and re.search(r"[฀-๿]", text):
                    continue
                yield text, None, None, torch.from_numpy(codes)
        return
    if source == "cvth":
        found = rows(f"{CV}/snapshots/*/th/validated/**/*.parquet", ["audio", "sentence", "client_id"], worker, workers)
        text_key, who = "sentence", lambda r: "cv-" + r["client_id"][:16]
    elif source == "porjai":
        found = rows(f"{PORJAI}/snapshots/*/data/*.parquet", ["audio", "sentence"], worker, workers)
        text_key, who = "sentence", lambda r: None
    elif source == "libri":
        found = rows(f"{LIBRI}/snapshots/*/data/train.*/*.parquet",
                     ["audio", "text_normalized", "speaker_id"], worker, workers)
        text_key, who = "text_normalized", lambda r: f"libri-{r['speaker_id']}"
    else:
        found = rows(f"{LJ}/snapshots/*/data/*.parquet", ["audio", "normalized_text"], worker, workers)
        text_key, who = "normalized_text", lambda r: "lj"
    for row in found:
        if (audio := audio_of(row)) is not None:
            yield row[text_key], who(row), audio, None


def held_speaker(name: str) -> bool:
    """One speaker in 50 is never trained on, to test cloning an unheard voice."""
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 50 == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--source", choices=list(TARGET))
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="data/big")
    p.add_argument("--limit", type=int, help="stop this worker after so many clips (for testing)")
    args = p.parse_args()
    if args.download:
        return download()

    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.source}-{args.worker}")
    if os.path.exists(stem + ".done"):
        return
    target = args.limit or -(-TARGET[args.source] // args.workers)
    val_left = -(-N_VAL // args.workers)
    codec = load_codec().cuda()
    aligner = Aligner("th" if args.source in THAI else "en")
    keys = ("text", "words", "codes", "frames", "val", "source", "speaker", "emb")
    out = {k: [] for k in keys}
    kept = shard = errors = 0
    started = time.time()

    def flush():
        nonlocal shard, out
        if out["text"]:
            out["emb"] = torch.stack(out["emb"]).half()
            torch.save(out, f"{stem}-{shard:04d}.tmp")
            os.replace(f"{stem}-{shard:04d}.tmp", f"{stem}-{shard:04d}.pt")
            shard += 1
        out = {k: [] for k in keys}

    for text, name, audio, codes in candidates(args.source, args.worker, args.workers):
        if kept >= target:
            break
        try:
            words = split_words(text)
            letters = [aligner.letters(w) for w in words]
            if re.search(r"[\d<>]", text) or not words or not all(letters):
                continue  # digits, tags or foreign letters: the aligner cannot hear them
            if audio is None:
                audio = torch.from_numpy(codes_to_wav(codes.numpy().reshape(-1, 7) % 4096)).cuda()
            else:
                codes = torch.from_numpy(encode(codec, audio))
            n = len(codes) // 7
            audio = torch.nn.functional.pad(audio, (0, max(0, n * 2048 - len(audio))))[: n * 2048]
            times, score = aligner.times(AF.resample(audio, 24000, 16000), letters)
            if times is None or score < MIN_SCORE:
                continue
            chunks = cut(words, times, codes)
            if chunks is None:
                continue
            rms = audio.reshape(n, 2048).pow(2).mean(1).sqrt().cpu()
            keep = keep_mask(rms)
            at, trimmed, lengths = 0, [], []
            for chunk in chunks:
                m = len(chunk) // 7
                mine = keep[at:at + m]
                if not mine.any():  # every word keeps at least its loudest frame
                    mine[rms[at:at + m].argmax()] = True
                trimmed.append(chunk.reshape(m, 7)[mine].flatten())
                lengths.append(int(mine.sum()))
                at += m
            if sum(lengths) > MAX_FRAMES:
                continue
            voice = audio.reshape(n, 2048)[keep.to(audio.device)].flatten()
            vector = speaker.embed(AF.resample(voice, 24000, 16000))
        except (RuntimeError, sf.LibsndfileError, ValueError) as e:  # a broken clip must not stop a long run
            errors += 1
            if errors > 100:
                raise
            print("skipped:", type(e).__name__, str(e)[:100], flush=True)
            continue

        thai = args.source in THAI
        unseen = args.source in ("cvth", "libri") and held_speaker(name)
        if args.source in ("cvth", "libri"):
            val = unseen and val_left > 0
            if unseen and not val:
                continue  # never train on a held speaker
        else:
            val = val_left > 0
        val_left -= val
        body = "".join(words) if thai else " ".join(text.split())
        for key, value in zip(keys, (body, words, torch.cat(trimmed).to(torch.int16), lengths, val,
                                     args.source, name, vector)):
            out[key].append(value)
        kept += 1
        if len(out["text"]) >= SHARD:
            flush()
            print(f"{args.source}-{args.worker}: {kept}  ({kept / (time.time() - started):.1f} clips/s)", flush=True)
    flush()
    open(stem + ".done", "w").write(str(kept))
    print(f"{args.source}-{args.worker}: finished, {kept} clips", flush=True)


if __name__ == "__main__":
    main()
