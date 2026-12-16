"""Score a checkpoint on held-out sentences: Thai CER and English WER (Whisper), voice similarity.

python -m evaluation.eval2 checkpoints/clone outputs/eval/clone      # also writes a few wavs there
"""
import os
import random
import re
import sys
from itertools import zip_longest

from speech import interleave  # keep first: loads pyarrow before torch
from speech.tts import QWEN, QwenTTS, codes_to_wav, load_whisper, snapshot
from speech.metrics import edits, words as to_words
from speech.metrics import cer
from speech import speaker

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import AutoTokenizer

ckpt, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
random.seed(0)  # the same reference clip for every checkpoint
tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
_, held = interleave.load(tokenizer, "data/eval_shards")
model = QwenTTS(ckpt, full=True)
model.qwen.to(torch.bfloat16)
whisper = load_whisper()

want = sys.argv[3:] or ["th", "en"]
for lang, thai, n in (("th", True, 150), ("en", False, 60)):
    if lang not in want:
        continue
    groups = {}
    for h in held:
        if bool(re.search(r"[\u0E00-\u0E7F]", h[0])) == thai:
            groups.setdefault(h[2], []).append(h)
    mine = [h for row in zip_longest(*groups.values()) for h in row if h is not None][:n]
    refs = [interleave.reference(h[1][2]) for h in mine]
    spoken = []
    for i in range(0, len(mine), 8):
        torch.cuda.empty_cache()
        spoken += interleave.speak(model, tokenizer, [h[0] for h in mine[i:i + 8]], repetition=1.2,
                                   speakers=refs[i:i + 8])
    errors = total = 0
    alike = []
    for k, (h, ref, frames) in enumerate(zip(mine, refs, spoken)):
        text = re.sub(r"^\[[^\]]*\]\s*", "", h[0])
        heard = ""
        if len(frames):
            wav = torch.from_numpy(codes_to_wav(frames))
            if k < 8:
                sf.write(f"{out}/{lang}{k}.wav", wav.numpy(), 24000)
            w16 = AF.resample(wav, 24000, 16000)
            alike.append(float(speaker.embed(w16) @ ref.float()))
            heard = "".join(s.text for s in whisper.transcribe(w16.numpy(), language=lang)[0])
        e, m = cer(text, heard) if thai else (edits(to_words(text), to_words(heard)), len(to_words(text)))
        errors, total = errors + e, total + m
    print(f"RESULT {lang} {'CER' if thai else 'WER'} {errors / total:.1%} over {len(mine)} sentences, "
          f"voice similarity {np.mean(alike):.3f}", flush=True)
