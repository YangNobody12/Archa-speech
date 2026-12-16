"""Fold an adapter saved by lora.py into its base checkpoint.

python -m training.merge_adapter checkpoints/clone checkpoints/clone_lora_adapter checkpoints/clone_lora
"""
import os
import sys

from speech import interleave  # keep first: loads pyarrow before torch
from speech.tts import QwenTTS

import torch
from peft import PeftModel

ckpt, adapter, out = sys.argv[1:4]
model = QwenTTS(ckpt, full=True)
merged = PeftModel.from_pretrained(model.qwen, adapter).merge_and_unload()
model.qwen = merged.to(torch.bfloat16)
state = torch.load(os.path.join(adapter, "audio.pt"), weights_only=True)
model.audio_emb.load_state_dict(state["emb"])
model.audio_head.load_state_dict(state["head"])
model.speaker_proj.load_state_dict(state["speaker"])
model.save(out)
print("DONE", out)
