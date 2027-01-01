import queue, numpy as np
import sounddevice as sd
import time

q = queue.Queue()
st = sd.InputStream(device=74, samplerate=48000, channels=2, dtype="float32",
                    blocksize=int(48000*0.05), callback=lambda ind,f,t,s: q.put(ind.copy()))
st.start()
print("SPEAK NOW — 8s", flush=True)
t0 = time.time()
acc = []
while time.time() - t0 < 8:
    try:
        block = q.get(timeout=1)
    except queue.Empty:
        print("no data"); break
    for ch in range(2):
        rms = float(np.sqrt((block[:, ch].astype(np.float64)**2).mean()))
        pk = float(np.abs(block[:, ch]).max())
        acc.append((ch, rms, pk))
st.stop()
for ch in range(2):
    rows = [a for a in acc if a[0] == ch]
    mx = max(a[2] for a in rows)
    mr = max(a[1] for a in rows)
    print(f"ch{ch}: max peak {mx:.4f} max rms {mr:.4f}")
