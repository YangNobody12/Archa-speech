"""Ready-made voices for app.py from the synthetic clips in data/synth -> voices.pt

python -m data_prep.build_voices

Each voice keeps the average speaker vector of its clips and one short clip (words and codes), which
serves as the preview and, optionally, as the audio the model continues from.
"""
import glob

from speech.tts import codes_to_wav  # keep first: loads pyarrow before torch

import torch
import torchaudio.functional as AF

clips = {}
for path in sorted(glob.glob("data/synth/*.pt")):
    data = torch.load(path, weights_only=True)
    for i, name in enumerate(data["speaker"]):
        clips.setdefault(name, []).append({k: data[k][i] for k in ("text", "words", "codes", "frames", "emb")})

voices = {}
for name, mine in sorted(clips.items()):
    vector = torch.nn.functional.normalize(torch.stack([c["emb"].float() for c in mine]).mean(0), dim=0)
    # about 4 s, and the closest to the average voice
    short = [c for c in mine if 35 <= sum(c["frames"]) <= 60] or mine
    best = max(short, key=lambda c: float(c["emb"].float() @ vector))
    codes = best["codes"].long()
    wav = torch.from_numpy(codes_to_wav((codes % 4096).reshape(-1, 7).numpy()))
    pitch = AF.detect_pitch_frequency(wav, 24000)
    loud = wav.abs().max() * 0.05
    energy = torch.stack([p.abs().max() for p in wav.tensor_split(len(pitch))])
    voiced = pitch[(energy > loud) & (pitch > 60) & (pitch < 400)]
    voices[name] = {"emb": vector, "text": best["text"], "words": best["words"], "codes": codes,
                    "frames": best["frames"], "pitch": float(voiced.median()) if len(voiced) else 0.0}

torch.save(voices, "voices.pt")
low = sum(v["pitch"] < 165 for v in voices.values())
print(f"{len(voices)} voices: {low} low, {len(voices) - low} high")
