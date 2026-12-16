"""Web page for trying the trained checkpoints: python app.py"""
import base64
import gc
import glob
import os
import queue
import subprocess
import threading
import time

# keep Gradio's temporary audio next to the project instead of on the system drive
os.environ.setdefault("GRADIO_TEMP_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "gradio"))

from speech.tts import QWEN, QwenTTS, codes_to_wav, load_codec, normalize, snapshot, spell_out  # keep first: loads pyarrow before torch

import gradio as gr
import numpy as np
import torch
import torchaudio.functional as AF
from transformers import AutoTokenizer

from speech import chat
from speech import fast
from speech import interleave
from speech import listen
from speech import speaker
from speech import textnorm

tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
loaded = {"path": None, "model": None}


def checkpoints():
    return sorted(os.path.dirname(p).replace("\\", "/") for p in glob.glob("checkpoints/*/audio.pt"))


def word_by_word(path):
    return "interleave" in path or can_clone(path)


def unified(path):
    """The one-model listen + chat + speak checkpoints (Instruct chat template): full1-4 and Archa-speech-*."""
    name = path.replace("\\", "/").split("/")[-1].lower()
    return name.startswith(("full", "archa-speech"))


def can_clone(path):
    """Models trained with a speaker vector; the listening ones grew out of the clone model."""
    return "clone" in path or "listen" in path or unified(path)


def get_model(path):
    if loaded["path"] != path:
        loaded.update(path=None, model=None)
        gc.collect()
        torch.cuda.empty_cache()
        model = QwenTTS(path)
        if word_by_word(path):
            model.qwen.to(torch.bfloat16)  # as it was trained
            model.qwen = fast.Graph(model.qwen)
        loaded.update(path=path, model=model)
    return loaded["model"]


# speaker tags that interleave_mix saw in training; "auto" picks by language
VOICES = ["auto", "[lj]", "[iapp-en]", "[iapp-th]", "[porjai]"]


def mono(clip):
    """(sample rate, float samples) of an uploaded or recorded clip."""
    rate, data = clip
    wav = data.astype(np.float32)
    if np.issubdtype(data.dtype, np.integer):
        wav /= np.iinfo(data.dtype).max
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return rate, wav


def voice_vector(reference):
    """Speaker vector of an uploaded or recorded clip."""
    rate, wav = mono(reference)
    if len(wav) < rate or np.abs(wav).max() < 0.01:
        raise gr.Error("เสียงต้นแบบต้องยาวอย่างน้อย 1 วินาที และไม่เงียบ")
    return speaker.embed(AF.resample(torch.from_numpy(wav), rate, 16000))


codec = None


def hear(checkpoint, recording):
    """What the model hears in a recording."""
    global codec
    started = time.time()
    if not checkpoint or recording is None:
        raise gr.Error("เลือกโมเดล แล้วอัดเสียงหรืออัปโหลดไฟล์ก่อน")
    rate, wav = mono(recording)
    if len(wav) < rate // 2 or np.abs(wav).max() < 0.01:
        raise gr.Error("เสียงสั้นเกินไปหรือเงียบ")
    codec = codec or load_codec().cuda()
    pieces = listen.heard_pieces(codec, AF.resample(torch.from_numpy(wav), rate, 24000))
    if not pieces:
        raise gr.Error("ไม่พบเสียงพูด")
    model = get_model(checkpoint)
    graph = model.qwen
    model.qwen = getattr(graph, "base", graph)  # listening uses the plain model
    try:
        text = " ".join(listen.transcribe(model, tokenizer, [p])[0].strip() for p in pieces)
    finally:
        model.qwen = graph
    frames = sum(len(p) for p in pieces)
    return text, (f"เสียง {len(wav) / rate:.1f} วินาที, หลังตัดเงียบ {frames * 2048 / 24000:.1f} วินาที, "
                  f"{len(pieces)} ท่อน, ใช้เวลา {time.time() - started:.1f} วินาที")


def write_reply(checkpoint, history, user, temperature=0.7, voice=False):
    """The model's text reply to a message (the plain model, not the speaking graph)."""
    model = get_model(checkpoint)
    graph = model.qwen
    model.qwen = getattr(graph, "base", graph)
    try:
        return chat.reply(model, tokenizer, history, user, new_tokens=200, temperature=temperature,
                          template=unified(checkpoint), voice=voice)
    finally:
        model.qwen = graph


def talk(checkpoint, shown, typed, recording, say, temperature):
    """One chat turn: a typed or spoken message in, the model's text (and voice) out."""
    if not checkpoint:
        raise gr.Error("เลือกโมเดลก่อน")
    shown = shown or []
    message = (typed or "").strip()
    if recording is not None:
        message = hear(checkpoint, recording)[0].strip() or message
    if not message:
        raise gr.Error("พิมพ์ข้อความหรืออัดเสียงก่อน")
    history = [(shown[i]["content"], shown[i + 1]["content"]) for i in range(0, len(shown) - 1, 2)]
    # the reply is spoken (voice in, or the "say it" box ticked): spoken-style answer; plain typing gets the normal one
    spoken = recording is not None or bool(say)
    answer = write_reply(checkpoint, history, message, temperature, voice=spoken) or "..."
    shown = shown + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
    voice_out = speak(checkpoint, "auto", answer, 0.6, 0.9, 1.3, None)[0] if say else None
    return shown, "", None, voice_out


def change_speed(wav, speed):
    """Faster (> 1) or slower (< 1) speech at the same pitch, with ffmpeg's atempo filter."""
    if speed == 1:
        return wav
    raw = ["-f", "f32le", "-ar", "24000", "-ac", "1"]
    out = subprocess.run(["ffmpeg", "-v", "error", *raw, "-i", "pipe:0", "-af", f"atempo={speed}", *raw, "pipe:1"],
                         input=np.asarray(wav, np.float32).tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32)


NO_PRESET = "— ไม่ใช้ —"
PRESETS = torch.load("voices.pt", weights_only=True) if os.path.exists("voices.pt") else {}  # build_voices.py


def preset_choices():
    ordered = sorted(PRESETS.items(), key=lambda kv: (kv[1]["pitch"] >= 165, kv[0]))
    return [NO_PRESET] + [(f"{name} · เสียง{'ต่ำ' if v['pitch'] < 165 else 'สูง'} ({v['pitch']:.0f} Hz)", name)
                          for name, v in ordered]


def preview(preset):
    if preset not in PRESETS:
        return None
    codes = (PRESETS[preset]["codes"] % 4096).reshape(-1, 7).numpy()
    return 24000, (np.clip(codes_to_wav(codes), -1, 1) * 32767).astype(np.int16)


def read_words(model, sentence, repetition, voices, prompts=None):
    """interleave.speak on the fast graph; a very long text falls back to the plain model."""
    try:
        return interleave.speak(model, tokenizer, [sentence], repetition=repetition, speakers=voices,
                                prompts=prompts)[0]
    except fast.TooLong:
        graph = model.qwen
        model.qwen = graph.base
        try:
            return interleave.speak(model, tokenizer, [sentence], repetition=repetition, speakers=voices,
                                prompts=prompts)[0]
        finally:
            model.qwen = graph


def speak(checkpoint, voice, text, temperature, top_p, repetition, reference, speed=1.0, preset=NO_PRESET, continue_clip=False):
    started = time.time()
    if not checkpoint or not text.strip():
        raise gr.Error("เลือกโมเดลและพิมพ์ข้อความก่อน")
    chosen = PRESETS.get(preset) if reference is None else None  # an uploaded clip wins
    if (reference is not None or chosen) and not can_clone(checkpoint):
        raise gr.Error("โคลนเสียงได้เฉพาะโมเดล clone (ลบเสียงต้นแบบออก หรือเปลี่ยนโมเดล)")
    if word_by_word(checkpoint):  # greedy
        chunks = textnorm.split_chunks(text)  # numbers written out, long text cut into pieces
        if not chunks:
            raise gr.Error("ไม่มีข้อความที่อ่านออกเสียงได้")
        model = get_model(checkpoint)
        voices, prompts = None if reference is None else [voice_vector(reference)], None
        if chosen:
            voices = [chosen["emb"]]
            if continue_clip:
                parts = chosen["codes"].split([f * 7 for f in chosen["frames"]])
                prompts = [list(zip(chosen["words"], parts))]
        audio, total = [], 0
        for sentence, pause in chunks:
            if "mix" in checkpoint and not sentence.startswith("["):
                tag = voice if voice != "auto" else "[iapp-th]" if textnorm.THAI.search(sentence) else "[lj]"
                sentence = f"{tag} {sentence}"
            frames = read_words(model, sentence, repetition, voices, prompts)
            if not len(frames):
                continue
            piece = codes_to_wav(frames)
            total += len(frames)
            audio += [piece, np.zeros(int(pause * 24000), np.float32)]
            # with no voice given, keep the one the first piece came out in
            if voices is None and can_clone(checkpoint) and len(chunks) > 1:
                voices = [speaker.embed(AF.resample(torch.from_numpy(piece), 24000, 16000))]
        if not total:
            raise gr.Error("โมเดลไม่สร้างเสียง")
        wave = np.concatenate(audio[:-1])  # no pause after the last piece
        note = f"{len(chunks)} ท่อน\nอ่านว่า: " + " / ".join(c for c, _ in chunks)
    else:
        spelled = checkpoint.endswith("_spell")
        prompt = spell_out(text.strip().lower()) if spelled else normalize(text)
        frames = get_model(checkpoint).generate(tokenizer(prompt)["input_ids"],
                                                temperature=temperature, top_p=top_p)
        if not len(frames):
            raise gr.Error("โมเดลไม่สร้างเสียง")
        wave, total, note = codes_to_wav(frames), len(frames), ""
    wav = (np.clip(change_speed(wave, speed), -1, 1) * 32767).astype(np.int16)
    return (24000, wav), (f"{total} เฟรม, เสียง {len(wav) / 24000:.1f} วินาที, "
                          f"ใช้เวลาสร้าง {time.time() - started:.1f} วินาที, {note}")


# ---------------------------------------------------------------- live chat: the mic is always open

LIVE_RMS = 0.012       # speech above this level (float samples)
LIVE_SILENCE = 0.55    # seconds of quiet that end a turn
LIVE_FIRST = 12       # characters of reply before the first piece may be spoken
LIVE_MIN = 0.5         # seconds of speech needed for a turn


def live_fresh():
    """One session's live-chat state. A turn runs in its own thread and posts what it makes to `events`; a timer
    on the page collects them (a streaming handler is cancelled when the next microphone chunk arrives, so it
    must return at once)."""
    return {"buf": [], "rate": 16000, "speech": 0.0, "quiet": 0.0, "busy": False, "ignore_until": 0.0,
            "history": [], "shown": [], "events": queue.Queue()}


class Streamer:
    """SNAC decoding of codes as they arrive: a little earlier context for a smooth join, a little lookahead so the
    newest frames (whose sound depends on what follows) are held back until the next call."""
    CONTEXT, LOOKAHEAD, FRAME = 4, 2, 2048  # frames, frames, samples per frame

    def __init__(self):
        self.done = 0

    def push(self, codes, final=False):
        upto = len(codes) if final else len(codes) - self.LOOKAHEAD
        if upto <= self.done:
            return None
        start = max(0, self.done - self.CONTEXT)
        wav = codes_to_wav(np.ascontiguousarray(codes[start:upto]))[(self.done - start) * self.FRAME:]
        self.done = upto
        return (24000, (np.clip(wav, -1, 1) * 32767).astype(np.int16))


def speak_stream(name, text, preset):
    """Sound of a piece of text while it is still being made: yields (24000, int16 chunk) every few frames."""
    model = get_model(name)
    chosen = PRESETS.get(preset)
    voices = [chosen["emb"]] if chosen else None
    pieces = textnorm.split_chunks(text)
    for k, (sentence, pause) in enumerate(pieces):
        streamer = Streamer()
        steps = interleave.speak_iter(model, tokenizer, [sentence], repetition=1.3, speakers=voices)
        codes = None
        while True:
            try:
                ids = next(steps)
            except StopIteration as end:
                codes = end.value[0]
                break
            frames = len(ids) // 7
            if frames - Streamer.LOOKAHEAD - streamer.done >= (3 if streamer.done == 0 else 4):
                chunk = streamer.push(np.array(ids[:frames * 7], dtype=np.int64).reshape(-1, 7) % 4096)
                if chunk:
                    yield chunk
        tail = streamer.push(codes, final=True)
        if tail:
            yield tail
        if pause > 0 and k < len(pieces) - 1:
            yield 24000, np.zeros(int(pause * 24000), np.int16)


def dbg(*a):
    print(f"[live {time.strftime('%H:%M:%S')}]", *a, flush=True)


def live_turn(state, name, preset, temperature):
    """One turn, in a thread: hear the buffered speech, write the reply, speak it while it is made."""
    events = state["events"]
    try:
        rate, wav = state["rate"], np.concatenate(state["buf"])
        state["buf"], state["speech"], state["quiet"] = [], 0.0, 0.0
        started = time.time()
        try:
            heard, _ = hear(name, (rate, wav))
        except gr.Error as error:
            events.put(("status", f"ฟังไม่ได้: {error}"))
            return
        heard = heard.strip()
        if not heard:
            events.put(("status", "ไม่ได้ยินเป็นคำพูด ลองใหม่"))
            return
        heard_at = time.time() - started
        dbg("heard", heard, round(heard_at, 1))
        shown = state["shown"] = state["shown"] + [{"role": "user", "content": heard},
                                                   {"role": "assistant", "content": "..."}]
        events.put(("chat", shown))
        events.put(("status", f"ได้ยิน ({heard_at:.1f} วิ) กำลังคิด..."))
        model = get_model(name)
        graph = model.qwen
        answer, spoken, playing, first = "", 0, 0.0, None

        def say_piece(piece):
            """Speak one piece of the reply, chunk by chunk as the sound is made (the fast graph back on for it)."""
            nonlocal playing, first
            model.qwen = graph
            try:
                for rate_out, clip in speak_stream(name, piece, preset):
                    if first is None:
                        first = time.time() - started
                        dbg("first sound", round(first, 1))
                        events.put(("status", f"กำลังพูด (เสียงแรกหลัง {first:.1f} วิ)"))
                    playing += len(clip) / rate_out
                    events.put(("audio", (rate_out, clip)))
            except (gr.Error, fast.TooLong):
                return
            finally:
                model.qwen = getattr(graph, "base", graph)

        model.qwen = getattr(graph, "base", graph)
        try:
            for answer in chat.stream_reply(model, tokenizer, state["history"], heard, new_tokens=160,
                                            temperature=temperature, template=unified(name), voice=True):
                shown = state["shown"] = shown[:-1] + [{"role": "assistant", "content": answer or "..."}]
                events.put(("chat", shown))
                # start talking at the first pause in the sentence instead of waiting for the whole reply
                cut = next((i + 1 for i in range(spoken + LIVE_FIRST, len(answer) - 1) if answer[i] in " \n.!?"), None)
                if cut:
                    piece, spoken = answer[spoken:cut], cut
                    say_piece(piece)
            state["history"].append((heard, answer))
            if answer[spoken:].strip():
                say_piece(answer[spoken:])
        finally:
            model.qwen = graph
        # the sound is still playing in the browser: do not hear it
        state["ignore_until"] = started + (first or 0) + playing + 0.8
        wrote = time.time() - started
        events.put(("status", f"พร้อมฟัง  ·  ฟัง {heard_at:.1f} วิ, เสียงแรก {first or 0:.1f} วิ, "
                              f"เขียนเสร็จ {wrote:.1f} วิ, เสียงยาว {playing:.1f} วิ"))
        dbg("turn done", round(wrote, 1))
    except BaseException as error:
        dbg("turn failed", type(error).__name__, error)
        events.put(("status", f"ผิดพลาด: {type(error).__name__}: {str(error)[:120]}"))
    finally:
        state["busy"] = False


def live(state, chunk, name, preset, temperature):
    """Called with every fraction of a second of microphone sound; a pause after speech starts a turn."""
    state = state or live_fresh()
    if chunk is None or not name or state["busy"] or time.time() < state["ignore_until"]:
        return state
    rate, data = chunk
    _, wav = mono((rate, data))
    seconds = len(wav) / rate
    loud = float(np.sqrt(np.mean(wav ** 2) + 1e-12)) > LIVE_RMS
    state["rate"] = rate
    if loud:
        state["speech"] += seconds
        state["quiet"] = 0.0
    elif state["speech"]:
        state["quiet"] += seconds
    state["buf"].append(wav)
    if not state["speech"]:
        state["buf"] = state["buf"][-2:]  # a little lead-in only
    elif state["quiet"] >= LIVE_SILENCE:
        if state["speech"] < LIVE_MIN:
            state["buf"], state["speech"], state["quiet"] = [], 0.0, 0.0
        else:
            state["busy"] = True
            state["events"].put(("status", "ได้ยินแล้ว กำลังถอดเสียง..."))
            threading.Thread(target=live_turn, args=(state, name, preset, temperature), daemon=True).start()
    return state


def live_poll(state):
    """Timer: hand the page what the turn thread has made since the last tick (newest chat and status, all new sound)."""
    if not state:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    chat_now, status, sound = None, None, []
    while True:
        try:
            kind, value = state["events"].get_nowait()
        except queue.Empty:
            break
        if kind == "chat":
            chat_now = value
        elif kind == "status":
            status = value
        else:
            sound.append(value[1])
    if status is None and state["speech"] and not state["busy"]:
        status = "กำลังฟังคุณพูด..."
    # the sound goes to the page as text (rate:base64 of int16); a small script there queues it for playing
    audio = f"24000:{base64.b64encode(np.concatenate(sound).astype(np.int16).tobytes()).decode()}" if sound else gr.skip()
    return state, (chat_now if chat_now is not None else gr.skip()), (status if status is not None else gr.skip()), audio


def live_clear(state):
    state = state or live_fresh()
    state["shown"], state["history"] = [], []
    return state, [], "ล้างแล้ว"


# plays each chunk straight after the one before it (Web Audio), so the reply streams out with no gaps
LIVE_PLAYER = """(msg) => {
  if (!msg) return;
  const [rate, b64] = msg.split(':');
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer), data = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768;
  const w = window;
  w.__liveCtx = w.__liveCtx || new AudioContext({sampleRate: +rate});
  if (w.__liveCtx.state === 'suspended') w.__liveCtx.resume();
  const buf = w.__liveCtx.createBuffer(1, data.length, +rate);
  buf.copyToChannel(data, 0);
  const src = w.__liveCtx.createBufferSource();
  src.buffer = buf; src.connect(w.__liveCtx.destination);
  const at = Math.max(w.__liveCtx.currentTime + 0.08, w.__liveNext || 0);
  src.start(at); w.__liveNext = at + buf.duration;
  w.__liveChunks = (w.__liveChunks || 0) + 1; w.__liveSeconds = (w.__liveSeconds || 0) + buf.duration;
}"""


names = checkpoints()
default = next((n for n in ("checkpoints/clone_v3", "checkpoints/clone", "checkpoints/interleave_mix") if n in names),
               names[0] if names else None)
# the released unified model last, so it is the default everywhere
listeners = sorted((n for n in names if ("listen" in n or unified(n)) and not n.endswith("_last")),
                   key=lambda n: ("archa-speech" in n.lower(), n))
with gr.Blocks(title="Qwen + SNAC") as demo:
    gr.Markdown("## Qwen2.5-0.5B + SNAC: พูดและฟัง\n"
                "`clone` = ไทย+อังกฤษ โคลนเสียงจากคลิปต้นแบบ, "
                "`interleave_mix` = ไทย+อังกฤษ อ่านทีละคำ, "
                "`interleave` = ประโยคอังกฤษ อ่านทีละคำ (ไม่ใช้ temperature/top-p, เขียนตัวเลขเป็นคำ), "
                "`lj200` = ประโยคที่เคยเทรน, `words` = คำอังกฤษเดี่ยว, `words_spell` = สะกดทีละตัว")
    with gr.Tab("พูด"):
        checkpoint = gr.Dropdown(names, value=default, label="โมเดล")
        voice = gr.Dropdown(VOICES, value="auto", label="เสียง (เฉพาะ interleave_mix)")
        text = gr.Textbox(label="ข้อความ (ยาวได้ ตัวเลขและคำย่อจะถูกแปลงเป็นคำอ่านให้)", lines=6, max_lines=20,
                          value="วันนี้อากาศดีมาก เราจะไปเดินเล่นกันตอน 17:30 น.")
        with gr.Row():
            temperature = gr.Slider(0, 1.2, value=0.6, step=0.05, label="temperature (0 = greedy)")
            top_p = gr.Slider(0.5, 1.0, value=0.9, step=0.01, label="top-p")
        repetition = gr.Slider(1.0, 2.0, value=1.3, step=0.05, label="repetition penalty (โมเดลทีละคำ, 1 = ปิด)")
        speed = gr.Slider(0.6, 1.6, value=1.0, step=0.05, label="ความเร็วการพูด (1 = ปกติ, มากกว่า 1 = เร็วขึ้น)")
        with gr.Row():
            preset = gr.Dropdown(preset_choices(), value=NO_PRESET, filterable=True,
                                 label=f"เสียงสำเร็จรูป {len(PRESETS)} เสียง (เฉพาะ clone, เสียงสังเคราะห์ ใช้แบบไม่เชิงพาณิชย์)")
            sample = gr.Audio(label="ตัวอย่างเสียงที่เลือก", interactive=False)
        continue_clip = gr.Checkbox(False, label="เลียนแบบจากคลิปตัวอย่างด้วย (เสียงอาจเหมือนขึ้น แต่พูดชัดน้อยลง)")
        preset.change(preview, preset, sample)
        reference = gr.Audio(label="เสียงต้นแบบสำหรับโคลน (เฉพาะ clone, 3–10 วินาที) — ใช้เสียงตัวเอง "
                                   "หรือเสียงที่เจ้าของอนุญาตเท่านั้น", sources=["upload", "microphone"], type="numpy")
        button = gr.Button("สร้างเสียง", variant="primary")
        audio = gr.Audio(label="เสียง")
        info = gr.Textbox(label="ข้อมูล")
        gr.Examples([["สวัสดีครับ ยินดีที่ได้รู้จัก วันนี้อากาศดีมาก"], ["The quick brown fox jumps over the lazy dog."],
                     ["ราคา 1,250 บาท โทร 081-234-5678 ก่อน 17:30 น."], ["I bought 3 apples for $4.50 on Monday."],
                     ["ประเทศไทยมีสี่ภาคและมีวัฒนธรรมที่หลากหลาย"]], text, label="ตัวอย่างข้อความ")
        button.click(speak, [checkpoint, voice, text, temperature, top_p, repetition, reference, speed, preset, continue_clip], [audio, info])
    with gr.Tab("ฟัง"):
        gr.Markdown("อัดเสียงหรืออัปโหลดไฟล์ แล้วดูว่าโมเดลได้ยินอะไร (ยังผิดบ่อย: ชุดทดสอบ ไทย CER 33%, อังกฤษ WER 52%)")
        ear = gr.Dropdown(listeners, value=listeners[-1] if listeners else None, label="โมเดลที่ฟังได้")
        recording = gr.Audio(label="เสียงพูด", sources=["microphone", "upload"], type="numpy")
        listen_button = gr.Button("ฟัง", variant="primary")
        heard = gr.Textbox(label="ได้ยินว่า", lines=3)
        heard_info = gr.Textbox(label="ข้อมูล")
        listen_button.click(hear, [ear, recording], [heard, heard_info])
        clips = [c for c in ("outputs/eval/listen5/th0.wav", "outputs/eval/listen5/th1.wav",
                             "outputs/eval/listen5/en0.wav", "outputs/eval/listen5/en1.wav") if os.path.exists(c)]
        if clips:
            gr.Examples([[c] for c in clips], recording, label="ตัวอย่างเสียง (เสียงที่โมเดลสร้างเอง)")
    with gr.Tab("คุย"):
        gr.Markdown("พิมพ์หรืออัดเสียงถามได้ โมเดลเดียวฟัง คิด และพูดตอบ "
                    "(โมเดลนี้ยังไม่ได้สอนให้ทำตามคำสั่ง ตอบเป็นการต่อบทสนทนา คาดหวังความรู้และเหตุผลได้น้อย)")
        talker = gr.Dropdown(listeners, value=listeners[-1] if listeners else None, label="โมเดล (ต้องเป็น listen ที่ผ่านการกู้ text)")
        chatbot = gr.Chatbot(height=360, label="บทสนทนา")
        typed = gr.Textbox(label="พิมพ์ข้อความ", lines=2)
        mic = gr.Audio(label="หรืออัดเสียงถาม (ถ้ามีเสียง จะใช้เสียงแทนข้อความ)", sources=["microphone", "upload"], type="numpy")
        with gr.Row():
            say = gr.Checkbox(True, label="ให้โมเดลพูดตอบด้วย")
            warmth = gr.Slider(0, 1.2, value=0.7, step=0.05, label="temperature (0 = greedy)")
        send = gr.Button("ส่ง", variant="primary")
        voice_out = gr.Audio(label="เสียงตอบ", autoplay=True)
        gr.Examples([["สวัสดี คุณชื่ออะไร"], ["What is the capital of France?"], ["แนะนำเมนูมื้อเย็นหน่อย"],
                     ["ช่วยบอกวิธีทำไข่เจียวหน่อย"], ["Tell me a short story about a cat."], ["วันนี้อากาศเป็นอย่างไรบ้าง"]],
                    typed, label="ตัวอย่างข้อความ")
        send.click(talk, [talker, chatbot, typed, mic, say, warmth], [chatbot, typed, mic, voice_out])
        typed.submit(talk, [talker, chatbot, typed, mic, say, warmth], [chatbot, typed, mic, voice_out])

    with gr.Tab("คุยสด"):
        gr.Markdown("เปิดไมค์ทิ้งไว้ แล้วพูดได้เลย หยุดพูดประมาณ 1 วินาที โมเดลจะฟัง เขียนคำตอบ (เห็นทีละคำ) และพูดตอบทีละท่อน "
                    "ใช้หูฟังเพื่อไม่ให้ไมค์รับเสียงของโมเดลเอง ระหว่างที่มันพูดจะไม่ฟัง (ยังขัดจังหวะไม่ได้) "
                    "เสียงตอบใช้ภาษาพูดสั้นๆ ความรู้ภาษาไทยของโมเดลยังไม่แม่น")
        live_state = gr.State(None)
        full = [n for n in listeners if unified(n)]
        live_model = gr.Dropdown(full or listeners, value=(full or listeners)[-1] if (full or listeners) else None,
                                 label="โมเดล (Archa-speech-v1 = ฟัง คุย พูดในตัวเดียว)")
        with gr.Row():
            live_preset = gr.Dropdown(preset_choices(), value=(preset_choices()[1][1] if len(preset_choices()) > 1 else NO_PRESET),
                                      label="เสียงที่ใช้พูดตอบ")
            live_temp = gr.Slider(0, 1.0, value=0.4, step=0.05, label="temperature (0 = greedy)")
        live_chat = gr.Chatbot(height=380, label="บทสนทนา")
        live_status = gr.Textbox(label="สถานะ", interactive=False)
        live_mic = gr.Audio(label="ไมค์ (กดอัด แล้วพูดต่อเนื่อง)", sources=["microphone"], streaming=True, type="numpy")
        live_voice = gr.Textbox(visible="hidden")  # sound chunks as text, played by the script below
        live_clear_button = gr.Button("ล้างบทสนทนา")
        live_mic.stream(live, [live_state, live_mic, live_model, live_preset, live_temp], [live_state],
                        stream_every=0.3, time_limit=None, concurrency_limit=None, show_progress="hidden")
        live_timer = gr.Timer(0.25)
        live_timer.tick(live_poll, [live_state], [live_state, live_chat, live_status, live_voice], show_progress="hidden")
        live_voice.change(None, [live_voice], None, js=LIVE_PLAYER, show_progress="hidden")
        live_clear_button.click(live_clear, [live_state], [live_state, live_chat, live_status])

def warm_up():
    """Load the live-chat model and run each stage once, so the first real turn is not the slow one."""
    live_names = [n for n in listeners if unified(n)]
    if not live_names:
        return
    name = live_names[-1]
    clip, _ = speak(name, "auto", "สวัสดีครับ ยินดีที่ได้รู้จัก", 0.6, 0.9, 1.3, None)
    hear(name, clip)
    model = get_model(name)
    graph = model.qwen
    model.qwen = getattr(graph, "base", graph)
    try:
        chat.reply(model, tokenizer, [], "สวัสดี", new_tokens=8, temperature=0, template=True, voice=True)
    finally:
        model.qwen = graph
    print("warm", name, flush=True)


if __name__ == "__main__":
    warm_up()
    demo.launch(server_name="127.0.0.1")
