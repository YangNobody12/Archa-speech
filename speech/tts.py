"""Qwen2.5-0.5B (4-bit + LoRA) that predicts SNAC codes directly."""
import functools
import glob
import os
import re

# pyarrow must be imported before torch, otherwise it crashes on Windows
import pyarrow.parquet as pq
import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from snac import SNAC
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from huggingface_hub.constants import HF_HUB_CACHE

HUB = HF_HUB_CACHE  # the normal Hugging Face cache; set HF_HOME or HF_HUB_CACHE to move it
QWEN = "models--Qwen--Qwen2.5-0.5B"
SNAC_REPO = "models--hubertsiuzdak--snac_24khz"
LLAMA_TOKENIZER = "models--unsloth--Llama-3.2-1B"  # the dataset's text ids use this tokenizer
DATASET = "datasets--lordddieeeee--iapp-Thai-EN_SpeechDataset_594K_snac_24khz_tokenised"

# Orpheus layout of a dataset row:
# 128259 128000 <text> 128009 128260 128261 128257 <7 codes per frame> 128258 128262
SPEECH_START, SPEECH_END, TEXT_END, CODE_BASE = 128257, 128258, 128009, 128266

# Audio vocabulary: 7 slots x 4096 codes, then start and end markers
N_CODES = 7 * 4096
START, END = N_CODES, N_CODES + 1
AUDIO_VOCAB = N_CODES + 2


def snapshot(repo: str) -> str:
    """Folder of a cached repo. refs/main says which one: other revisions may hold only some files."""
    main = os.path.join(HUB, repo, "refs", "main")
    if os.path.exists(main):
        with open(main) as f:
            return os.path.join(HUB, repo, "snapshots", f.read().strip())
    return glob.glob(os.path.join(HUB, repo, "snapshots", "*"))[0]


def normalize(text: str) -> str:
    """The dataset separates Thai words with spaces; users normally do not."""
    return re.sub(r"(?<=[\u0E00-\u0E7F]) +(?=[\u0E00-\u0E7F])", "", text).strip()


def load_samples(tokenizer, limit: int | None = None, max_frames: int = 150, shard: str = "00000"):
    """Return (qwen_text_ids, audio_ids) pairs. 150 frames is about 12.8 s."""
    llama = AutoTokenizer.from_pretrained(snapshot(LLAMA_TOKENIZER), local_files_only=True)
    texts, audios = [], []
    # only the first shard (all Thai); others may be cached too and would change the held-out split
    for path in sorted(glob.glob(os.path.join(snapshot(DATASET), "data", f"train-{shard}-*.parquet"))):
        for batch in pq.ParquetFile(path).iter_batches(2000, columns=["input_ids"]):
            for ids in batch.column("input_ids").to_pylist():
                start, end = ids.index(SPEECH_START), ids.index(SPEECH_END)
                codes = np.array(ids[start + 1:end]) - CODE_BASE
                if not 0 < len(codes) <= max_frames * 7 or len(codes) % 7:
                    continue
                slots = np.arange(len(codes)) % 7
                if not (codes // 4096 == slots).all():
                    continue
                texts.append(normalize(llama.decode(ids[2:ids.index(TEXT_END)])))
                audios.append(codes)
                if limit and len(texts) >= limit:
                    break
            if limit and len(texts) >= limit:
                break
        if limit and len(texts) >= limit:
            break
    return list(zip(tokenizer(texts)["input_ids"], audios))


class QwenTTS(nn.Module):
    def __init__(self, adapter_dir: str | None = None, r: int = 16, alpha: int = 32, full: bool = False,
                 repo: str = QWEN):
        super().__init__()
        # a saved full fine-tune has no adapter file
        if adapter_dir:
            full = not os.path.exists(os.path.join(adapter_dir, "adapter_config.json"))
        if full:
            base = AutoModel.from_pretrained(
                adapter_dir or snapshot(repo), dtype=torch.float32, local_files_only=True).cuda()
            base.config.use_cache = False
            base.gradient_checkpointing_enable()
            self.qwen = base
        else:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base = AutoModel.from_pretrained(
                snapshot(QWEN), quantization_config=quant, device_map={"": 0},
                dtype=torch.bfloat16, local_files_only=True,
            )
            base.config.use_cache = False
            base = prepare_model_for_kbit_training(base)
            if adapter_dir:
                self.qwen = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
            else:
                self.qwen = get_peft_model(base, LoraConfig(
                    r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"],
                ))
        hidden = base.config.hidden_size
        self.audio_emb = nn.Embedding(AUDIO_VOCAB, hidden)
        self.audio_head = nn.Linear(hidden, AUDIO_VOCAB, bias=False)
        nn.init.normal_(self.audio_emb.weight, std=0.02)
        nn.init.normal_(self.audio_head.weight, std=0.02)
        # a speaker vector (speaker.py) becomes one embedding in front of the text
        self.speaker_proj = nn.Linear(512, hidden)
        nn.init.normal_(self.speaker_proj.weight, std=0.02)
        nn.init.zeros_(self.speaker_proj.bias)
        self.audio_emb.cuda()
        self.audio_head.cuda()
        self.speaker_proj.cuda()
        if adapter_dir:
            state = torch.load(os.path.join(adapter_dir, "audio.pt"), weights_only=True)
            self.audio_emb.load_state_dict(state["emb"])
            self.audio_head.load_state_dict(state["head"])
            if "speaker" in state:
                self.speaker_proj.load_state_dict(state["speaker"])

    def embed_text(self, ids):
        return self.qwen.get_input_embeddings()(ids)

    def forward(self, samples):
        """Mean cross-entropy over the audio tokens (and the end marker) of a batch."""
        seqs = []
        for text, codes in samples:
            text = torch.tensor(text, device="cuda")
            audio = torch.tensor([START, *codes, END], device="cuda")
            seqs.append((text, audio))
        # padded to a multiple of 64 so the allocator can reuse blocks
        length = -(-max(len(t) + len(a) for t, a in seqs) // 64) * 64
        hidden = self.audio_emb.embedding_dim
        embeds = torch.zeros(len(seqs), length, hidden, device="cuda")
        mask = torch.zeros(len(seqs), length, dtype=torch.long, device="cuda")
        labels = torch.full((len(seqs), length), -100, device="cuda")
        for i, (text, audio) in enumerate(seqs):
            n, m = len(text), len(audio)
            embeds[i, :n] = self.embed_text(text)
            embeds[i, n:n + m] = self.audio_emb(audio)
            mask[i, :n + m] = 1
            labels[i, n:n + m - 1] = audio[1:]  # position t predicts token t+1
        out = self.qwen(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
        keep = labels != -100
        return nn.functional.cross_entropy(self.audio_head(out[keep]).float(), labels[keep])

    def generate(self, text_ids, max_frames=150, temperature=0.7, top_p=0.9):
        """Return SNAC codes of shape [frames, 7]."""
        return self.generate_batch([text_ids], max_frames, temperature, top_p)[0]

    @torch.inference_mode()
    def generate_batch(self, texts, max_frames=150, temperature=0.7, top_p=0.9):
        """Speak several texts at once. Returns one [frames, 7] array per text."""
        self.eval()
        n = len(texts)
        length = max(len(t) for t in texts) + 1  # +1 for START
        step = torch.zeros(n, length, self.audio_emb.embedding_dim, device="cuda")
        mask = torch.zeros(n, length, dtype=torch.long, device="cuda")
        start = self.audio_emb(torch.tensor([START], device="cuda"))
        for i, text in enumerate(texts):  # padded on the left so every row ends at START
            row = torch.cat([self.embed_text(torch.tensor(text, device="cuda")), start])
            step[i, -len(row):] = row
            mask[i, -len(row):] = 1
        position = (mask.cumsum(1) - 1).clamp(min=0)
        done = torch.zeros(n, dtype=torch.bool, device="cuda")
        cache, tokens = None, []
        for i in range(max_frames * 7):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.qwen(inputs_embeds=step, attention_mask=mask, position_ids=position,
                                past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = self.audio_head(out.last_hidden_state[:, -1].float())
            slot = i % 7
            allowed = torch.full_like(logits[0], float("-inf"))
            allowed[slot * 4096:(slot + 1) * 4096] = 0
            if slot == 0 and i > 0:
                allowed[END] = 0
            logits = logits + allowed
            if temperature <= 0:
                token = logits.argmax(-1)
            else:
                probs, order = torch.softmax(logits / temperature, -1).sort(descending=True)
                probs[probs.cumsum(-1) - probs > top_p] = 0
                token = order.gather(1, torch.multinomial(probs, 1))[:, 0]
            token = token.masked_fill(done, END)  # finished rows idle until the rest are done
            done |= token == END
            tokens.append(token)
            if slot == 0 and done.all():
                break
            step = self.audio_emb(token[:, None])
            mask = torch.cat([mask, mask.new_ones(n, 1)], dim=1)
            position = position[:, -1:] + 1
        results = []
        for row in torch.stack(tokens, dim=1).tolist():
            codes = row[:row.index(END)] if END in row else row
            codes = np.array(codes[:len(codes) // 7 * 7], dtype=np.int64)
            results.append(codes.reshape(-1, 7) % 4096)
        return results

    def save(self, out_dir):
        self.qwen.save_pretrained(out_dir)
        torch.save({"emb": self.audio_emb.state_dict(), "head": self.audio_head.state_dict(),
                    "speaker": self.speaker_proj.state_dict()},
                   os.path.join(out_dir, "audio.pt"))


def spell_out(word: str) -> str:
    """"cat" -> "c a t", so the model sees every letter instead of a whole-word token."""
    return " ".join(word)


def load_word_samples(tokenizer, path: str, limit: int | None = None, spell: bool = False):
    """Samples written by prepare_words.py, in the same format as load_samples."""
    data = torch.load(path, weights_only=True)
    words, codes = data["words"][:limit], data["codes"][:limit]
    if spell:
        words = [spell_out(w) for w in words]
    return list(zip(tokenizer(words)["input_ids"], [c.numpy() for c in codes]))


def load_codec() -> SNAC:
    path = snapshot(SNAC_REPO)
    codec = SNAC.from_config(os.path.join(path, "config.json"))
    codec.load_state_dict(torch.load(os.path.join(path, "pytorch_model.bin"), weights_only=True))
    return codec.eval()


@functools.lru_cache(maxsize=1)
def _decoder() -> SNAC:
    return load_codec().cuda()


def load_whisper():
    """Whisper medium on the GPU. CTranslate2 takes its CUDA DLLs from the ones torch ships."""
    from faster_whisper import WhisperModel

    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.environ["PATH"] = lib + os.pathsep + os.environ["PATH"]
    return WhisperModel(snapshot("models--Systran--faster-whisper-medium"),
                        device="cuda", compute_type="float16")


def codes_to_wav(frames: np.ndarray) -> np.ndarray:
    """Decode [frames, 7] codes to a 24 kHz waveform with SNAC on the GPU."""
    codec = _decoder()
    f = torch.from_numpy(frames).cuda()
    layers = [f[:, [0]].reshape(1, -1), f[:, [1, 4]].reshape(1, -1), f[:, [2, 3, 5, 6]].reshape(1, -1)]
    with torch.inference_mode():
        return codec.decode(layers).squeeze().cpu().numpy()
