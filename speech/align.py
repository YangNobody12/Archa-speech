"""Turning a clip into words with their SNAC codes: word splitting, forced alignment, silence."""
import re

from speech.tts import normalize, snapshot  # keep first: loads pyarrow before torch

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
from pythainlp import word_tokenize
from transformers import AutoTokenizer, Wav2Vec2ForCTC

FRAME = 2048 / 24000  # seconds covered by one SNAC frame (7 codes)
MIN_SCORE = 0.2  # mean letter probability; lower means the text probably does not match the audio
THAI_ALIGNER = "models--airesearch--wav2vec2-large-xlsr-53-th"
# silence: a frame quieter than LEVEL x the loud part of its clip
LEVEL = 0.08  # of the 95th percentile of the clip's frame loudness
BEFORE, AFTER = 1, 1  # silent frames kept in front of and behind the speech
PAUSE = 2  # longest silence left inside a sentence (about 0.17 s)


def split_words(sentence: str) -> list[str]:
    """Words exactly as the model reads them: Thai has no spaces, English words keep theirs."""
    if re.search(r"[฀-๿]", sentence):
        return [w for w in word_tokenize(normalize(sentence), engine="newmm", keep_whitespace=False) if w.strip()]
    return [" " + w for w in sentence.split()]


class Aligner:
    def __init__(self, lang: str):
        self.lang = lang
        if lang == "th":
            path = snapshot(THAI_ALIGNER)
            self.model = Wav2Vec2ForCTC.from_pretrained(path, local_files_only=True).cuda().eval()
            self.vocab = AutoTokenizer.from_pretrained(path, local_files_only=True).get_vocab()
            self.blank = self.vocab["[PAD]"]
        else:
            bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
            self.model = bundle.get_model().cuda().eval()
            self.vocab = {c: i for i, c in enumerate(bundle.get_labels())}
            self.blank = 0

    def letters(self, word: str) -> list[int]:
        if self.lang == "th":
            return [self.vocab[c] for c in word if c in self.vocab and c != "|"]
        return [self.vocab[c] for c in word.upper() if c in self.vocab and (c.isalpha() or c == "'")]

    @torch.inference_mode()
    def emission(self, wav16: torch.Tensor) -> torch.Tensor:
        if self.lang == "th":
            x = (wav16 - wav16.mean()) / (wav16.var() + 1e-7).sqrt()
            logits = self.model(x[None]).logits
        else:
            logits = self.model(wav16[None])[0]
        return logits.float().log_softmax(-1).cpu()

    def times(self, wav16: torch.Tensor, letters: list[list[int]]):
        """(start, end) seconds of every word and the mean probability of its letters."""
        targets = []
        for i, word in enumerate(letters):
            targets += ([self.vocab["|"]] if i else []) + word
        emission = self.emission(wav16)
        if len(targets) * 2 >= emission.shape[1]:
            return None, 0.0
        path, scores = AF.forced_align(emission, torch.tensor([targets]), blank=self.blank)
        spans = AF.merge_tokens(path[0], scores[0].exp(), blank=self.blank)
        step = len(wav16) / 16000 / emission.shape[1]
        times, probs, position = [], [], 0
        for word in letters:
            mine = spans[position:position + len(word)]
            times.append((mine[0].start * step, mine[-1].end * step))
            probs += [s.score for s in mine]
            position += len(word) + 1  # +1 skips the word separator
        return times, sum(probs) / len(probs)


def cut(words, times, codes):
    """Cut halfway between two words. Every word gets at least one frame, so that the words
    are the same ones speak() feeds in; returns None if there are more words than frames."""
    frames, n = len(codes) // 7, len(words)
    if n > frames:
        return None
    cuts = [round((a[1] + b[0]) / 2 / FRAME) for a, b in zip(times, times[1:])] + [frames]
    start, chunks = 0, []
    for i, end in enumerate(cuts):
        end = min(max(end, start + 1), frames - (n - 1 - i))
        chunks.append(codes[start * 7:end * 7].clone())
        start = end
    return chunks


def encode(codec, wav):
    """Return the 7-codes-per-frame sequence, offset by slot like the Thai dataset."""
    with torch.inference_mode():
        l0, l1, l2 = (c[0].cpu().numpy() for c in codec.encode(wav[None, None]))
    frames = np.stack([l0, l1[0::2], l2[0::4], l2[1::4], l1[1::2], l2[2::4], l2[3::4]], axis=1)
    return (frames + np.arange(7) * 4096).reshape(-1)


def keep_mask(rms):
    loud = (rms > LEVEL * rms.quantile(0.95)).nonzero()[:, 0].tolist()
    keep = torch.zeros(len(rms), dtype=torch.bool)
    if not loud:
        return ~keep
    keep[loud] = True
    keep[max(0, loud[0] - BEFORE):loud[0]] = True
    keep[loud[-1] + 1:loud[-1] + 1 + AFTER] = True
    for a, b in zip(loud, loud[1:]):  # silence between two loud frames
        if b - a - 1 <= PAUSE:
            keep[a + 1:b] = True
        else:
            keep[a + 1:a + 1 + PAUSE // 2] = True
            keep[b - (PAUSE - PAUSE // 2):b] = True
    return keep
