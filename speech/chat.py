"""Chat with the one model: a prompt of earlier turns, then the model writes the next reply.

The model is the base Qwen2.5-0.5B with speaking and listening trained in, never tuned to follow instructions,
so the chat is a few-shot prompt that it continues, not an assistant.
"""
import torch
import torch.nn.functional as F

USER, BOT = "ผู้ใช้:", "ผู้ช่วย:"
INTRO = ("บทสนทนาระหว่างผู้ใช้กับผู้ช่วยที่เป็นมิตร ผู้ช่วยตอบสั้น ตรงคำถาม และใช้ภาษาเดียวกับผู้ใช้\n\n"
         f"{USER} สวัสดี\n{BOT} สวัสดีครับ มีอะไรให้ช่วยไหม\n\n"
         f"{USER} What is the capital of Japan?\n{BOT} The capital of Japan is Tokyo.\n\n"
         f"{USER} ช่วยแนะนำอาหารเช้าหน่อย\n{BOT} ลองไข่ดาวกับข้าวสวยร้อนๆ หรือโจ๊กหมูก็ดีครับ\n\n")


SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


VOICE_SYSTEM = ("คุณคือผู้ช่วยที่คุยด้วยเสียง ตอบเป็นภาษาไทยด้วยข้อความธรรมดาที่เหมาะกับการอ่านออกเสียง "
                "ห้ามใช้ markdown เช่น ดอกจัน หัวข้อ ตาราง หรือรายการหัวข้อย่อย ห้ามใช้อีโมจิ "
                "ตอบสั้น กระชับ ไม่เกินสามถึงสี่ประโยค เขียนเป็นประโยคต่อเนื่องที่พูดแล้วฟังเข้าใจง่าย")


def template_of(history, user, voice=False):
    """Qwen2.5-Instruct's own chat template, which the distilled models were trained to continue."""
    turns = "".join(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{b}<|im_end|>\n" for u, b in history[-4:])
    return f"<|im_start|>system\n{VOICE_SYSTEM if voice else SYSTEM}<|im_end|>\n{turns}<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n"


def prompt_of(history, user):
    """history: [(user text, reply text)] of earlier turns."""
    turns = "".join(f"{USER} {u}\n{BOT} {b}\n\n" for u, b in history[-4:])
    return f"{INTRO}{turns}{USER} {user.strip()}\n{BOT}"


def _clean(text, template):
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    return text.strip() if template else text.split(USER)[0].split("\n\n")[0].strip()


@torch.inference_mode()
def stream_reply(model, tokenizer, history, user, new_tokens=120, temperature=0.7, top_p=0.9, repetition=1.15,
                 template=False, voice=False):
    """The model's next turn as it is written: yields the whole reply so far after every token."""
    model.eval()
    table = model.qwen.get_input_embeddings().weight
    ids = tokenizer(template_of(history, user, voice) if template else prompt_of(history, user))["input_ids"]
    made, cache, feed = [], None, ids
    for _ in range(new_tokens):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.qwen(input_ids=torch.tensor([feed], device="cuda"), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = F.linear(out.last_hidden_state[0, -1].float(), table.float())
        for token in set(made):  # repetition penalty on what it already wrote
            logits[token] = logits[token] / repetition if logits[token] > 0 else logits[token] * repetition
        if temperature > 0:
            probs = torch.softmax(logits / temperature, -1)
            top, order = probs.sort(descending=True)
            top[top.cumsum(0) - top > top_p] = 0
            token = int(order[torch.multinomial(top / top.sum(), 1)])
        else:
            token = int(logits.argmax())
        if token in (151643, 151645):
            break
        made.append(token)
        feed = [token]
        text = tokenizer.decode(made)
        if not template and ("\n\n" in text or USER in text):
            break
        yield _clean(text, template)
    yield _clean(tokenizer.decode(made, skip_special_tokens=True), template)


def reply(model, tokenizer, history, user, **kw):
    """The whole reply (see stream_reply for the arguments)."""
    text = ""
    for text in stream_reply(model, tokenizer, history, user, **kw):
        pass
    return text
