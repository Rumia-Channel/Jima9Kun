import queue, numpy as np, torch
import sounddevice as sd
from silero_vad import load_silero_vad
from scipy.signal import resample_poly
from math import gcd
import time

idx = 74  # WASAPI M-Track input
native = 48000
vad = load_silero_vad(onnx=True)
q = queue.Queue()
ncalls = [0]
def cb(ind, f, t, s):
    ncalls[0] += 1
    q.put(ind[:, 0].copy())
st = sd.InputStream(device=idx, samplerate=native, channels=1, dtype="float32",
                    blocksize=int(native*0.03), callback=cb)
st.start()
print("active:", st.active, flush=True)
g = gcd(native, 16000); up, down = 16000//g, native//g
t0 = time.time()
lines = []
while time.time() - t0 < 8:
    try:
        block = q.get(timeout=1)
    except queue.Empty:
        print("NO CALLBACK DATA", flush=True)
        break
    x = resample_poly(block, up, down).astype(np.float32)
    for off in range(0, len(x)-512+1, 512):
        frame = x[off:off+512]
        rms = float(np.sqrt((frame.astype(np.float64)**2).mean()))
        prob = vad(torch.tensor(frame), 16000).item()
        if rms > 0.005 or prob > 0.1:
            lines.append(f"rms {rms:.4f} prob {prob:.2f}")
st.stop()
print(f"callback count: {ncalls[0]}")
print("\n".join(lines[:25]))
print("...total interesting frames:", len(lines))
