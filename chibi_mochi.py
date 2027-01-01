import wave, numpy as np, time
import chibi_asr_v2

def readwav(p):
    o = wave.open(p)
    d = np.frombuffer(o.readframes(o.getnframes()), dtype=np.int16).astype(np.float32)/32768
    return d

rec = chibi_asr_v2.load("models/chibi")
samples = readwav("testdata/mochi.wav")
print(f"len {len(samples)/16000:.1f}s")
t0 = time.time()
r = rec.recognize(samples, fillers=False)
print(f"plain:    {r.text!r}  ({time.time()-t0:.2f}s)")
# registered words path: does the API take words on recognize or only on stream?
try:
    r2 = rec.recognize(samples, fillers=False, words=["もちキング"])
    print(f"words:    {r2.text!r}")
except TypeError as e:
    print(f"recognize has no words param: {e}")
    s = rec.stream(words=["もちキング"])
    out = []
    for i in range(0, len(samples), 5120):
        for t in s.accept(samples[i:i+5120]):
            out.append(t)
    print(f"stream final: {s.finish()!r}")
