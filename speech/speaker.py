"""What a voice sounds like, as one 512-number vector (WavLM speaker verification)."""
import functools

from speech.tts import snapshot  # keep first: loads pyarrow before torch

import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

REPO = "models--microsoft--wavlm-base-plus-sv"
MAX_SECONDS = 12


@functools.lru_cache(maxsize=1)
def _model():
    path = snapshot(REPO)
    return (Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True),
            WavLMForXVector.from_pretrained(path, local_files_only=True).cuda().eval())


@torch.inference_mode()
def embed(wav16: torch.Tensor) -> torch.Tensor:
    """Unit vector for a mono 16 kHz waveform; two clips of one person score close to each other."""
    features, model = _model()
    wav = wav16.cpu()[: MAX_SECONDS * 16000]
    if len(wav) < 16000:  # the model needs about a second
        wav = wav.repeat(16000 // max(len(wav), 1) + 1)
    inputs = features(wav.numpy(), sampling_rate=16000, return_tensors="pt").to("cuda")
    return torch.nn.functional.normalize(model(**inputs).embeddings[0].float(), dim=0).cpu()
