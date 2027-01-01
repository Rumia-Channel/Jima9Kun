"""字幕くん — OBS browser-source subtitles powered by chibi-asr-v2.

Mic -> resample to 16 kHz -> silero VAD utterance segmentation -> one chibi stream per
utterance (partials every 320 ms, final on end-of-speech) -> SSE -> overlay in OBS.

The wire protocol and the pages in static/ are shared with the original Rust implementation:
  SSE messages: {"type":"commit"|"partial"|"settings", ...}
  GET /api/settings -> {"fontSize","maxLines","clearSeconds"}; POST same JSON
  GET /api/dict -> raw dict text; POST raw dict text
"""
import argparse
import asyncio
import json
import queue
import re
import sys
import threading
from math import gcd
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(max(1, torch.get_num_threads() // 2) or 1)

SETTINGS_PATH = Path("settings.json")
DICT_PATH = Path("dict.txt")
SR = 16000

# ---------------------------------------------------------------- settings / dictionary

def load_settings():
    s = {"fontSize": 34, "maxLines": 3, "clearSeconds": 8.0}
    try:
        s.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass
    return s


def sanitize_settings(s):
    return {
        "fontSize": int(min(200, max(8, int(s.get("fontSize", 34))))),
        "maxLines": int(min(20, max(1, int(s.get("maxLines", 3))))),
        "clearSeconds": float(min(600.0, max(0.0, float(s.get("clearSeconds", 8.0))))),
    }


class Dict:
    """dict.txt: plain line = word chibi prefers; 誤=>正 = display replacement (longest first)."""

    def __init__(self, raw=""):
        self.generation = 0
        self.words = []
        self.replacements = []
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=>" in line:
                frm, to = line.split("=>", 1)
                if frm:
                    self.replacements.append((frm, to))
            else:
                self.words.append(line)
        self.replacements.sort(key=lambda ft: -len(ft[0]))

    def apply(self, text):
        for frm, to in self.replacements:
            if frm in text:
                text = text.replace(frm, to)
        return text


def load_dict():
    try:
        return Dict(DICT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return Dict()

# ---------------------------------------------------------------- event broadcast

class Hub:
    """Fan-out of SSE payloads; safe to publish from the ASR thread."""

    def __init__(self):
        self.loop = None
        self.subs = set()
        self.settings = load_settings()
        self.dict = load_dict()
        self.lock = threading.Lock()

    def attach(self, loop):
        self.loop = loop

    def publish(self, payload):
        if self.loop is None:
            return
        subs = list(self.subs)

        def fan():
            for q in subs:
                q.put_nowait(payload)

        self.loop.call_soon_threadsafe(fan)

    def commit(self, text):
        self.publish(json.dumps({"type": "commit", "text": text}, ensure_ascii=False))

    def partial(self, text):
        self.publish(json.dumps({"type": "partial", "text": text}, ensure_ascii=False))

    def send_settings(self):
        s = dict(self.settings)
        s["type"] = "settings"
        self.publish(json.dumps(s, ensure_ascii=False))

# ---------------------------------------------------------------- ASR pipeline (own thread)

def asr_loop(args, hub):
    import chibi_asr_v2
    import sounddevice as sd
    from scipy.signal import resample_poly
    from silero_vad import load_silero_vad

    print("loading models…", flush=True)
    rec = chibi_asr_v2.load(args.model_dir)
    vad = load_silero_vad(onnx=True)

    if args.file:
        run_file(args, hub, rec, vad)
        return

    idx, native = find_input_device(args.device)
    print(f"input sample rate: {native} Hz", flush=True)

    q = queue.Queue()
    stream = sd.InputStream(
        device=idx, samplerate=native, channels=1, dtype="float32",
        blocksize=int(native * 0.03), callback=lambda ind, f, t, s: q.put(ind[:, 0].copy()),
    )
    stream.start()
    print("recognizing with chibi-asr-v2", flush=True)

    g = gcd(native, SR)
    up, down = SR // g, native // g

    pump = Pump(rec, vad, hub, up, down)
    while True:
        pump.feed(q.get())


class Pump:
    """Resampled-sample consumer shared by mic and file modes: VAD segmentation, per-utterance
    chibi streams, partial/commit publishing, dictionary application."""

    SPEECH_ON = 0.5
    SPEECH_OFF = 0.35
    HANGOVER_MS = 600
    PREROLL_MS = 300
    FRAME = 512  # silero window at 16 kHz (32 ms)

    def __init__(self, rec, vad, hub, up=1, down=1):
        self.rec, self.vad, self.hub = rec, vad, hub
        self.up, self.down = up, down
        self.buf = np.zeros(0, dtype=np.float32)
        self.state = "silence"
        self.below_ms = 0
        self.preroll = np.zeros(0, dtype=np.float32)
        self.cur = None
        self.dict_gen = -1

    def open_stream(self):
        with self.hub.lock:
            d = self.hub.dict
            words = list(d.words)
            self.dict_gen = d.generation
        self.cur = self.rec.stream(words=words or None, fillers=False)

    def feed(self, block):
        from scipy.signal import resample_poly

        x = resample_poly(block, self.up, self.down).astype(np.float32) if self.up != self.down else block
        self.buf = np.concatenate([self.buf, x])
        n = len(self.buf) // self.FRAME * self.FRAME
        frames, self.buf = self.buf[:n], self.buf[n:]
        for off in range(0, len(frames), self.FRAME):
            self.frame(frames[off:off + self.FRAME])

    def frame(self, frame):
        prob = self.vad(torch.tensor(frame), SR).item()
        if self.state == "silence":
            keep = int(SR * self.PREROLL_MS / 1000)
            self.preroll = np.concatenate([self.preroll, frame])[-keep:]
            if prob >= self.SPEECH_ON:
                self.state = "speech"
                self.below_ms = 0
                self.open_stream()
                for _ in self.cur.accept(self.preroll):
                    pass
                self.preroll = np.zeros(0, dtype=np.float32)
        else:
            texts = self.cur.accept(frame)
            self.below_ms = self.below_ms + 32 if prob < self.SPEECH_OFF else 0
            if texts:
                self.hub.partial(self.hub.dict.apply(texts[-1]))
            if self.below_ms >= self.HANGOVER_MS:
                self.finish()

    def finish(self):
        text = self.cur.finish() if self.cur else ""
        text = self.hub.dict.apply(text).strip()
        if text:
            print(f"+ {text}", flush=True)
            self.hub.commit(text)
        self.hub.partial("")
        self.cur = None
        self.state = "silence"


def find_input_device(substring):
    import sounddevice as sd

    best = None
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] <= 0 or "Out" in d["name"]:
            continue
        if substring and substring not in d["name"]:
            continue
        api = sd.query_hostapis(d["hostapi"])["name"]
        if api == "Windows WASAPI":
            print(f"input device: {d['name']}", flush=True)
            return i, int(d["default_samplerate"])
        best = best or (i, int(d["default_samplerate"]), d["name"])
    if best:
        print(f"input device: {best[2]}", flush=True)
        return best[0], best[1]
    raise SystemExit(f"input device not found: {substring!r}")


def run_file(args, hub, rec, vad):
    """Feed a wav at realtime pace through the same pipeline (16/44.1/48 kHz, mono)."""
    import wave

    with wave.open(str(args.file)) as w:
        rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise SystemExit("16-bit PCM wav only")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    print(f"input sample rate: {rate} Hz", flush=True)
    print("recognizing with chibi-asr-v2", flush=True)
    g = gcd(rate, SR)
    pump = Pump(rec, vad, hub, SR // g, rate // g)
    block = int(rate * 0.03)
    import time

    for off in range(0, len(x), block):
        pump.feed(x[off:off + block].copy())
        time.sleep(0.03)
    while True:  # trailing silence: lets the last utterance's hangover elapse
        pump.feed(np.zeros(block, dtype=np.float32))
        time.sleep(0.03)

# ---------------------------------------------------------------- HTTP/SSE server (main thread)

async def serve(args, hub):
    from aiohttp import web

    static = Path(__file__).parent / "static"

    async def overlay(_):
        return web.FileResponse(static / "index.html")

    async def control(_):
        return web.FileResponse(static / "control.html")

    async def events(request):
        resp = web.StreamResponse()
        resp.headers.update({
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
        })
        await resp.prepare(request)
        q = asyncio.Queue()
        hub.subs.add(q)
        try:
            while True:
                await resp.write(f"data: {await q.get()}\n\n".encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            hub.subs.discard(q)
        return resp

    async def get_settings(_):
        return web.json_response(hub.settings)

    async def post_settings(request):
        s = sanitize_settings(await request.json())
        hub.settings = s
        SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        hub.send_settings()
        return web.Response(status=204)

    async def get_dict(_):
        raw = DICT_PATH.read_text(encoding="utf-8") if DICT_PATH.exists() else ""
        return web.Response(text=raw, content_type="text/plain")

    async def post_dict(request):
        raw = await request.text()
        DICT_PATH.write_text(raw, encoding="utf-8")
        with hub.lock:
            d = Dict(raw)
            d.generation = hub.dict.generation + 1
            hub.dict = d
        print(f"dictionary: {len(d.words)} words, {len(d.replacements)} replacements", flush=True)
        return web.Response(status=204)

    app = web.Application()
    app.router.add_get("/", overlay)
    app.router.add_get("/control", control)
    app.router.add_get("/events", events)
    app.router.add_get("/api/settings", get_settings)
    app.router.add_post("/api/settings", post_settings)
    app.router.add_get("/api/dict", get_dict)
    app.router.add_post("/api/dict", post_dict)

    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", args.port).start()
    print(f"overlay:  http://localhost:{args.port}/", flush=True)
    print(f"control:  http://localhost:{args.port}/control", flush=True)
    print("add the overlay URL as a browser source in OBS", flush=True)
    await asyncio.Event().wait()


def main():
    ap = argparse.ArgumentParser(description="OBS browser-source subtitles powered by chibi-asr-v2")
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--device", default=None, help="input device name substring; default: first WASAPI input")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--file", type=Path, default=None, help="read this wav instead of the microphone")
    ap.add_argument("--model-dir", default="models/chibi")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd

        for d in sd.query_devices():
            if d["max_input_channels"] > 0 and "Out" not in d["name"]:
                print(f"{d['name']}  [{sd.query_hostapis(d['hostapi'])['name']}]")
        return

    hub = Hub()
    worker = threading.Thread(target=asr_loop, args=(args, hub), daemon=True)
    worker.start()

    loop = asyncio.new_event_loop()
    hub.attach(loop)
    try:
        loop.run_until_complete(serve(args, hub))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
