import sys, wave, numpy as np
import chibi_asr_v2

def readwav(p):
    o = wave.open(p)
    assert o.getframerate() == 16000 and o.getnchannels() == 1, p
    d = np.frombuffer(o.readframes(o.getnframes()), dtype=np.int16).astype(np.float32)/32768
    return d

rec = chibi_asr_v2.load("models/chibi")
for wav in ["testdata/test_spaced.wav", "testdata/hw.wav", "testdata/test_ja.wav"]:
    try:
        samples = readwav(wav)
        r = rec.recognize(samples, fillers=False)
        print(f"== {wav}: {r.text!r}")
    except Exception as e:
        print(f"== {wav}: ERROR {e}")
