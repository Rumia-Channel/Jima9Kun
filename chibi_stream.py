import wave, numpy as np, time
import chibi_asr_v2

def readwav(p):
    o = wave.open(p)
    d = np.frombuffer(o.readframes(o.getnframes()), dtype=np.int16).astype(np.float32)/32768
    return d

rec = chibi_asr_v2.load("models/chibi")
samples = readwav("testdata/mochi.wav")
# streaming simulation: 320ms blocks, collect final hypotheses per chunk
s = rec.stream(fillers=False)
t0 = time.time()
last = ""
nblocks = 0
for i in range(0, len(samples), 5120):
    for t in s.accept(samples[i:i+5120]):
        last = t
        nblocks += 1
fin = s.finish()
print(f"stream: {fin!r}")
print(f"blocks={nblocks} wallclock={time.time()-t0:.2f}s (audio 7.1s)")
# silence/noise hallucination check: 3s digital silence + faint noise
silence = np.zeros(16000*3, dtype=np.float32)
noise = (np.random.randn(16000*3).astype(np.float32)*0.002)
for name, x in [("silence", silence), ("faint-noise", noise)]:
    r = rec.recognize(x, fillers=False)
    print(f"{name} beam: {r.text!r}")
