"""English clips as they sound outside a studio -> data/en_aug/*.pt (for listening only).

python -m data_prep.prepare_aug --download                 # on a rented machine
python -m data_prep.prepare_aug --source cv --worker 0 --workers 3 --target 20000

Words are aligned on the clean recording. The sound is then changed at random (speed, room echo,
noise, loudness) and only after that turned into SNAC codes, with silence cut as at inference.
The test-* sources are clips never used for training; --clean leaves them unchanged.
"""
# pyarrow must be imported before torch, otherwise it crashes on Windows
import pyarrow.parquet as pq

import argparse
import glob
import io
import math
import os
import random
import re
import time

from speech.tts import HUB, load_codec, snapshot
from speech.align import MIN_SCORE, Aligner, cut, encode, keep_mask, split_words

import soundfile as sf
import torch
import torchaudio.functional as AF

SHARD = 2000
MAX_FRAMES = 150  # after the silence is cut
LIBRI = "mythicinfinity/libritts_r"
CV = "fixie-ai/common_voice_17_0"
# name -> (dataset, files, text column)
SOURCES = {
    "cv": (CV, "en/train-0000[0-3]-*", "sentence"),
    "libri": (LIBRI, "data/train.clean.360/train.clean.360-0000[0-4]-*", "text_normalized"),
    "other": (LIBRI, "data/train.other.500/train.other.500-0000[0-1]-*", "text_normalized"),
    "test-cv": (CV, "en/test-00000-*", "sentence"),
    "test-libri": (LIBRI, "data/dev.clean/dev.clean-00000-*", "text_normalized"),
}


def download():
    from huggingface_hub import snapshot_download

    for repo, files, _ in SOURCES.values():
        snapshot_download(repo, repo_type="dataset", allow_patterns=[files], cache_dir=HUB, max_workers=8)
        print("ready:", repo, files, flush=True)


def rows(source: str, worker: int, workers: int):
    repo, files, column = SOURCES[source]
    found = sorted(glob.glob(os.path.join(HUB, "datasets--" + repo.replace("/", "--"), "snapshots", "*", files)))
    assert found, f"nothing matches {files}"
    for path in found:
        for number, batch in enumerate(pq.ParquetFile(path).iter_batches(100, columns=["audio", column])):
            if number % workers == worker:  # every worker reads every file, so one file is enough
                for row in batch.to_pylist():
                    yield row["audio"]["bytes"], row[column]


def augment(audio: torch.Tensor, rng: random.Random):
    """(changed audio, how much faster it got)."""
    speed = 1.0
    if rng.random() < 0.5:
        speed = rng.uniform(0.87, 1.15)
        audio = AF.resample(audio, round(24000 * speed / 200) * 200, 24000)
        speed = round(24000 * speed / 200) * 200 / 24000
    noise = torch.Generator(audio.device).manual_seed(rng.randrange(2**31))
    if rng.random() < 0.25:  # a small room: a decaying tail of noise after the direct sound
        length = int(24000 * rng.uniform(0.1, 0.4))
        tail = torch.randn(length, device=audio.device, generator=noise)
        tail *= torch.exp(-6.9 * torch.arange(length, device=audio.device) / length)
        tail *= rng.uniform(0.2, 0.8) / tail.norm()
        tail[0] = 1
        # on the CPU: cuFFT on the GPU fails when several workers share the card
        audio = AF.fftconvolve(audio.cpu(), tail.cpu())[: len(audio)].to(audio.device)
    if rng.random() < 0.5:  # hiss or rumble
        hum = torch.randn(len(audio), device=audio.device, generator=noise)
        if rng.random() < 0.5:
            width = rng.randrange(4, 40)  # a moving average: cuts the high pitches
            hum = torch.nn.functional.avg_pool1d(hum[None], width, 1, width // 2)[0, : len(audio)]
        ratio = 10 ** (rng.uniform(10, 35) / 20)
        audio = audio + hum * (audio.pow(2).mean().sqrt() / ratio / hum.pow(2).mean().sqrt().clamp(min=1e-8))
    level = 10 ** rng.uniform(math.log10(0.08), math.log10(0.95))  # loudest sample
    return audio * (level / audio.abs().max().clamp(min=1e-4)), speed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--source", choices=list(SOURCES))
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--target", type=int, default=1000, help="clips for this worker")
    p.add_argument("--out", default="data/en_aug")
    p.add_argument("--clean", action="store_true", help="do not change the sound")
    p.add_argument("--seconds", type=float, help="stop after this long")
    args = p.parse_args()
    if args.download:
        return download()

    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.source}{'-clean' if args.clean else ''}-{args.worker}")
    if os.path.exists(stem + ".done"):
        return
    test = args.source.startswith("test")
    codec = load_codec().cuda()
    aligner = Aligner("en")
    rng = random.Random(f"{args.source} {args.worker}")
    keys = ("text", "words", "codes", "frames", "val", "source", "speaker", "emb")
    out = {k: [] for k in keys}
    kept = shard = errors = 0
    started = time.time()

    def flush():
        nonlocal shard, out
        if out["text"]:
            torch.save(out, f"{stem}-{shard:04d}.tmp")
            os.replace(f"{stem}-{shard:04d}.tmp", f"{stem}-{shard:04d}.pt")
            shard += 1
        out = {k: [] for k in keys}

    for data, text in rows(args.source, args.worker, args.workers):
        if kept >= args.target or (args.seconds and time.time() - started > args.seconds):
            break
        try:
            words = split_words(text)
            letters = [aligner.letters(w) for w in words]
            if re.search(r"[\d<>฀-๿]", text) or not words or not all(letters):
                continue
            audio, rate = sf.read(io.BytesIO(data), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(1)
            if not 0.5 * rate < len(audio) <= 13 * rate:
                continue
            audio = AF.resample(torch.from_numpy(audio).cuda(), rate, 24000)
            times, score = aligner.times(AF.resample(audio, 24000, 16000), letters)
            if times is None or score < MIN_SCORE:
                continue
            if not args.clean:
                audio, speed = augment(audio, rng)
                times = [(a / speed, b / speed) for a, b in times]
            n = math.ceil(len(audio) / 2048)
            audio = torch.nn.functional.pad(audio, (0, n * 2048 - len(audio)))
            codes = torch.from_numpy(encode(codec, audio))[: n * 7]
            chunks = cut(words, times, codes)
            if chunks is None:
                continue
            rms = audio.reshape(n, 2048).pow(2).mean(1).sqrt().cpu()
            keep = keep_mask(rms)
            at, trimmed, lengths = 0, [], []
            for chunk in chunks:
                m = len(chunk) // 7
                mine = keep[at:at + m]
                if not mine.any():
                    mine[rms[at:at + m].argmax()] = True
                trimmed.append(chunk.reshape(m, 7)[mine].flatten())
                lengths.append(int(mine.sum()))
                at += m
            if sum(lengths) > MAX_FRAMES:
                continue
        except (RuntimeError, sf.LibsndfileError, ValueError) as e:  # a broken clip must not stop a long run
            errors += 1
            if errors > 100:
                raise
            print("skipped:", type(e).__name__, str(e)[:100], flush=True)
            continue
        body = "".join(words).strip()
        for key, value in zip(keys, (body, words, torch.cat(trimmed).to(torch.int16), lengths, test,
                                     args.source, None, None)):
            out[key].append(value)
        kept += 1
        if len(out["text"]) == SHARD:
            flush()
            print(f"{kept} clips, {kept / (time.time() - started):.1f} /s", flush=True)
    flush()
    open(stem + ".done", "w").write(str(kept))
    print(f"finished, {kept} clips in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
