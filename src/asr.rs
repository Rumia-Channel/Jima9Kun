use std::sync::mpsc::Receiver;

use anyhow::Result;
use audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType, WindowFunction};

use crate::dict::Dict;
use crate::server::Shared;

/// Recognition pump: mono f32 chunks at `src_rate` in, subtitle JSON events broadcast out.
/// Runs forever; meant to live on its own thread.
pub fn run(
    models: tinyasr::Models,
    lang: &str,
    rx: Receiver<Vec<f32>>,
    src_rate: u32,
    shared: Shared,
    record: Option<std::path::PathBuf>,
    gate_open: Option<f32>,
) -> Result<()> {
    let mut session = tinyasr::Session::new(&models, lang, tinyasr::Options {
        clock: None,
        decode_rtf: 0.1,
        beam: tinyasr::DEFAULT_BEAM,
        low_cpu: false,
    })
    .map_err(|e| anyhow::anyhow!("session: {e}"))?;
    println!("recognizing in {}", session.lang());

    // initial dictionary → context biasing
    let mut dict_generation = u64::MAX;
    let mut resampler = To16k::new(src_rate)?;
    let mut samples: Vec<f32> = Vec::new();
    let mut gate = Gate::new(gate_open);
    let mut gated: Vec<f32> = Vec::new();
    // raw s16le mono at 16 kHz: headerless on purpose, a killed process must not corrupt the capture
    let mut wav = record.map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("record file")));

    while let Ok(chunk) = rx.recv() {
        // hot-reload dictionary when the control page saves a new one
        {
            let dict = shared.dict.read().unwrap();
            if dict.generation != dict_generation {
                dict_generation = dict.generation;
                let phrases: Vec<&str> = dict.phrases.iter().map(|s| s.as_str()).collect();
                session.set_context_phrases(&phrases, 0.0);
                if !phrases.is_empty() {
                    println!("dictionary: {} hotwords, {} replacements", phrases.len(), dict.replacements.len());
                }
            }
        }

        resampler.push(&chunk, &mut samples);
        if samples.is_empty() {
            continue;
        }
        if let Some(w) = wav.as_mut() {
            use std::io::Write;
            for &s in &samples {
                w.write_all(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).ok();
            }
        }
        gate.push(&samples, &mut gated);
        samples.clear();
        if gated.is_empty() {
            continue;
        }
        let events = session.push(&gated);
        gated.clear();
        if events.is_empty() {
            continue;
        }
        let dict_snapshot: Dict = clone_dict(&shared);
        for event in events {
            match event {
                tinyasr::Event::Commit(words) => {
                    let text = dict_snapshot.apply(&join_words(&words));
                    if !text.trim().is_empty() {
                        shared.send_commit(&text);
                        println!("+ {text}");
                    }
                }
                tinyasr::Event::Partial { open, tail } => {
                    let mut all = open;
                    all.extend(tail);
                    let text = dict_snapshot.apply(&join_words(&all));
                    shared.send_partial(&text);
                }
                tinyasr::Event::Replace(_) | tinyasr::Event::Eou { .. } => {}
            }
        }
    }
    Ok(())
}

fn clone_dict(shared: &Shared) -> Dict {
    let d = shared.dict.read().unwrap();
    Dict {
        generation: d.generation,
        phrases: d.phrases.clone(),
        replacements: d.replacements.clone(),
    }
}

/// Display text of words: a space before every word unless the model says it joins the previous one.
fn join_words(words: &[tinyasr::Word]) -> String {
    let mut s = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !w.join {
            s.push(' ');
        }
        s.push_str(&w.text);
    }
    s
}

/// Noise gate: without one, silero + the decoder hallucinate short replies ("はい。", "うん。")
/// out of plain microphone hiss, which would spam phantom subtitles whenever the streamer is quiet.
/// Gated frames are replaced with zeros, never dropped: pauses must stay in the timeline or
/// sentence-end detection has nothing to see.
///
/// Lookahead design: output trails input by 15 frames (300 ms), while the open/close decision looks
/// at the incoming frame. The gate therefore opens 300 ms before loud audio reaches the output, so
/// quiet consonants at speech onset survive with zero timeline distortion. Opens after 2 frames
/// (40 ms) above `t_open`, closes after 15 frames (300 ms) below `t_close` (half of t_open).
struct Gate {
    t_open: f32,
    t_close: f32,
    open: bool,
    above: usize,
    below: usize,
    rem: Vec<f32>,   // input not yet making a whole frame
    delay: Vec<f32>, // ring of the newest frames; output is its oldest
    head: usize,
}

const GATE_FRAME: usize = 320; // 20 ms at 16 kHz
const GATE_DELAY: usize = 15; // frames of lookahead = pre-roll at onset
const GATE_OPEN_FRAMES: usize = 2;
const GATE_CLOSE_FRAMES: usize = 15;

impl Gate {
    /// `t_open` of 0 disables gating; None uses the default for typical desktop mic noise floors.
    fn new(t_open: Option<f32>) -> Gate {
        let t_open = t_open.unwrap_or(0.010);
        Gate {
            t_open,
            t_close: t_open * 0.5,
            open: true, // a session's first seconds carry the greeting; floor is unmeasured
            above: 0,
            below: 0,
            rem: Vec::new(),
            delay: vec![0.0; GATE_DELAY * GATE_FRAME],
            head: 0,
        }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.t_open <= 0.0 {
            out.extend_from_slice(input);
            return;
        }
        self.rem.extend_from_slice(input);
        let n = self.rem.len() / GATE_FRAME * GATE_FRAME;
        let frames: Vec<f32> = self.rem.drain(..n).collect();
        let cap = self.delay.len();
        for frame in frames.chunks_exact(GATE_FRAME) {
            // decide on the incoming (future) frame…
            let rms = (frame.iter().map(|x| x * x).sum::<f32>() / GATE_FRAME as f32).sqrt();
            if self.open {
                self.below = if rms < self.t_close { self.below + 1 } else { 0 };
                if self.below >= GATE_CLOSE_FRAMES {
                    self.open = false;
                    self.below = 0;
                }
            } else {
                self.above = if rms > self.t_open { self.above + 1 } else { 0 };
                if self.above >= GATE_OPEN_FRAMES {
                    self.open = true;
                    self.above = 0;
                }
            }
            // …then emit the frame from GATE_DELAY frames ago with the current state
            let at = self.head % cap;
            if self.open {
                out.extend_from_slice(&self.delay[at..at + GATE_FRAME]);
            } else {
                out.extend(std::iter::repeat(0.0).take(GATE_FRAME));
            }
            self.delay[at..at + GATE_FRAME].copy_from_slice(frame);
            self.head = (self.head + GATE_FRAME) % cap;
        }
    }
}

/// Streaming resampler to 16 kHz. Input chunks are arbitrary length; rubato works on fixed-size
/// chunks, so input is buffered and consumed in exact slices. Leftover tail samples flush out
/// naturally because live audio (or the file feeder's trailing silence) never stops.
struct To16k {
    inner: Option<Async<f32>>,
    inbuf: Vec<f32>,
    outbuf: Vec<f32>,
}

impl To16k {
    fn new(src_rate: u32) -> Result<To16k> {
        if src_rate == tinyasr::SAMPLE_RATE {
            return Ok(To16k { inner: None, inbuf: Vec::new(), outbuf: Vec::new() });
        }
        let ratio = tinyasr::SAMPLE_RATE as f64 / src_rate as f64;
        let params = SincInterpolationParameters::new(160, WindowFunction::BlackmanHarris2)
            .interpolation(SincInterpolationType::Linear);
        let chunk = 1024;
        let resampler = Async::<f32>::new_sinc(ratio, 1.0, &params, chunk, 1, FixedAsync::Input)
            .map_err(|e| anyhow::anyhow!("resampler: {e}"))?;
        let outcap = resampler.output_frames_max();
        Ok(To16k { inner: Some(resampler), inbuf: Vec::new(), outbuf: vec![0.0; outcap] })
    }

    /// Consume input samples; append whatever 16 kHz output they produce to `out`.
    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let Some(resampler) = self.inner.as_mut() else {
            out.extend_from_slice(input);
            return;
        };
        self.inbuf.extend_from_slice(input);
        loop {
            let need = resampler.input_frames_next();
            if self.inbuf.len() < need {
                break;
            }
            let frames = need;
            let indata: Vec<f32> = self.inbuf.drain(..frames).collect();
            let input_adapter = match InterleavedSlice::new(&indata, 1, frames) {
                Ok(a) => a,
                Err(_) => break,
            };
            let outcap = self.outbuf.len();
            let mut output_adapter = match InterleavedSlice::new_mut(&mut self.outbuf, 1, outcap) {
                Ok(a) => a,
                Err(_) => break,
            };
            match resampler.process_into_buffer(&input_adapter, &mut output_adapter, None) {
                Ok((_read, written)) => {
                    out.extend_from_slice(&self.outbuf[..written]);
                }
                Err(e) => {
                    eprintln!("resample error: {e}");
                    break;
                }
            }
        }
    }
}
