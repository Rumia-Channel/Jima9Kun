"""Realtime mic test: sounddevice -> resample -> silero VAD segments -> chibi-asr-v2 streams."""
import sys, time, queue, threading
import numpy as np
import sounddevice as sd
import chibi_asr_v2
from silero_vad import load_silero_vad
from scipy.signal import resample_poly

DEVICE_SUB = "M-Track"
WORDS = ["もちキング"]
SR = 16000

def find_device():
    best = None
    for i, d in enumerate(sd.query_devices()):
        if DEVICE_SUB in d["name"] and d["max_input_channels"] > 0 and "Out" not in d["name"]:
            api = sd.query_hostapis(d["hostapi"])["name"]
            if api == "Windows WASAPI":
                return i, d
            best = best or (i, d)
    if best:
        return best
    raise SystemExit("device not found")

idx, dev = find_device()
native = int(dev["default_samplerate"])
print(f"device: {dev['name']} @ {native} Hz", flush=True)

print("loading models…", flush=True)
rec = chibi_asr_v2.load("models/chibi")
vad = load_silero_vad(onnx=True)

q = queue.Queue()
def cb(indata, frames, t, status):
    q.put(indata[:, 0].copy())

stream_in = sd.InputStream(device=idx, samplerate=native, channels=1, dtype="float32",
                           blocksize=int(native * 0.03), callback=cb)
stream_in.start()
print("listening — speak! (Ctrl+C to stop)", flush=True)

# resample ratio
from math import gcd
g = gcd(native, SR)
up, down = SR // g, native // g

SPEECH_ON, SPEECH_OFF = 0.5, 0.35
HANGOVER_MS = 600
PREROLL_MS = 300

state = "silence"
below_ms = 0
preroll = np.zeros(0, dtype=np.float32)
cur = None            # current chibi Stream
committed = []

def emit_final(text):
    if text.strip():
        print(f"\n+ {text}", flush=True)

buf = np.zeros(0, dtype=np.float32)
try:
    while True:
        block = q.get()
        x = resample_poly(block, up, down).astype(np.float32)
        buf = np.concatenate([buf, x])
        nfr = len(buf) // 512 * 512
        frames, buf = buf[:nfr], buf[nfr:]
        for off in range(0, len(frames), 512):
            frame = frames[off:off+512]
            prob = vad(torch_tensor := __import__("torch").tensor(frame), SR).item()
            if state == "silence":
                preroll = np.concatenate([preroll, frame])[-int(SR*PREROLL_MS/1000):]
                if prob >= SPEECH_ON:
                    state = "speech"
                    below_ms = 0
                    cur = rec.stream(words=WORDS, fillers=False)
                    for t in cur.accept(preroll):
                        pass
                    preroll = np.zeros(0, dtype=np.float32)
            else:
                texts = cur.accept(frame) if cur else []
                if prob < SPEECH_OFF:
                    below_ms += 32
                else:
                    below_ms = 0
                if texts:
                    sys.stdout.write(f"\r… {texts[-1][:80]}   ")
                    sys.stdout.flush()
                if below_ms >= HANGOVER_MS:
                    fin = cur.finish()
                    emit_final(fin)
                    sys.stdout.write(" " * 90 + "\r")
                    cur = None
                    state = "silence"
except KeyboardInterrupt:
    if cur:
        emit_final(cur.finish())
    stream_in.stop()
    print("\nbye")
