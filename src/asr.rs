//! chibi-asr-v2 recognition pipeline.
//!
//! Resampled 16 kHz audio is segmented into utterances by an energy VAD; each utterance gets its
//! own streaming decode for live partials and, once the speaker pauses, a full-context re-recognize
//! for the committed line (the same trick the author's v1 used: full context picks kanji and
//! punctuation better than the streaming search).
use std::rc::Rc;
use std::sync::mpsc::Receiver;

use anyhow::Result;
use chibi_asr_v2::recognize::{Mode, Model, Options};
use rubato::Resampler as _;

use crate::audio::AudioMsg;
use crate::server::Shared;

pub const SR: u32 = 16000;

fn nfkc(s: &str) -> String {
    s.to_string()
}

#[allow(clippy::too_many_arguments)]
/// The v2 int8 model baked into the executable so a bare copy of Jima9Kun.exe runs anywhere.
/// An on-disk model file (default path or --model) takes precedence when present.
static EMBEDDED_MODEL: &[u8] = include_bytes!("../models/chibi/chibi-runtime/chibi-asr-v2-int8.gguf");

pub fn run(
    gguf_path: &std::path::Path,
    lang_beam: usize,
    rx: Receiver<AudioMsg>,
    src_rate: u32,
    shared: Shared,
    record: Option<std::path::PathBuf>,
) -> Result<()> {
    // leak_aligned copies into its own aligned process-lifetime allocation, so no leak needed here
    let bytes = match std::fs::read(gguf_path) {
        Ok(v) => chibi_core::memory::leak_aligned(&v),
        Err(e) => {
            eprintln!("model file {} unreadable ({e}); using the model embedded in the exe", gguf_path.display());
            chibi_core::memory::leak_aligned(EMBEDDED_MODEL)
        }
    };
    let file = chibi_core::gguf::read(bytes).map_err(|e| anyhow::anyhow!("gguf: {e}"))?;
    let model = Rc::new(Model::new(&file).map_err(|e| anyhow::anyhow!("model: {e}"))?);
    eprintln!("model loaded (chibi-asr-v2)");

    let mut resampler = To16k::new(src_rate)?;
    let mut samples: Vec<f32> = Vec::new();
    let mut vad = Vad::new();
    // raw s16le mono at 16 kHz: headerless on purpose, a killed process must not corrupt the capture
    let mut wav = record.map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("record file")));
    let mut dict_generation = u64::MAX;
    let mut words: Vec<String> = Vec::new();
    let mut engine = Engine::new(model, lang_beam);

    while let Ok(msg) = rx.recv() {
        let chunk = match msg {
            AudioMsg::Rate(rate) => {
                // device (re)started, possibly at a different rate: rebuild the resampler
                resampler = To16k::new(rate)?;
                println!("input sample rate: {rate} Hz");
                continue;
            }
            AudioMsg::Samples(c) => c,
        };

        // hot-reload the dictionary once per chunk; applies from the next utterance
        {
            let dict = shared.dict.read().unwrap();
            if dict.generation != dict_generation {
                dict_generation = dict.generation;
                words = dict.phrases.clone();
                eprintln!("dictionary: {} words, {} replacements", words.len(), dict.replacements.len());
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
        for event in vad.feed(&samples) {
            match event {
                VadEvent::Begin => engine.begin(&words),
                VadEvent::Frame(frame) => engine.frame(&frame, &shared),
                VadEvent::End => engine.end(&shared),
            }
        }
        samples.clear();
    }
    Ok(())
}

/// One utterance's decode session: the stream feeding partials live, the raw samples kept so the
/// pause can trigger a full-context re-recognition for the committed text.
struct Engine<'a> {
    model: Rc<Model<'a>>,
    beam: usize,
    stream: Option<chibi_asr_v2::recognize::Stream<'a>>,
    audio: Vec<f32>,
    words: Vec<String>,
}

impl<'a> Engine<'a> {
    fn new(model: Rc<Model<'a>>, beam: usize) -> Self {
        Engine { model, beam, stream: None, audio: Vec::new(), words: Vec::new() }
    }

    fn options(&self, words: &[String]) -> Options {
        Options { beam: Some(self.beam), words: words.to_vec(), fillers: Some(false), ..Options::default() }
    }

    fn begin(&mut self, words: &[String]) {
        self.words = words.to_vec();
        let search = match self.model.search(Mode::Stream, &self.options(words), &nfkc) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("search: {e}");
                return;
            }
        };
        self.stream = Some(self.model.clone().stream(search, Some(false)));
        self.audio.clear();
    }

    fn frame(&mut self, frame: &[f32], shared: &Shared) {
        self.audio.extend_from_slice(frame);
        let Some(stream) = self.stream.as_mut() else { return };
        match stream.accept(frame, &mut |_, _| {}) {
            Ok(texts) => {
                if let Some(last) = texts.last() {
                    let text = shared.dict.read().unwrap().apply(last);
                    shared.send_partial(&text);
                }
            }
            Err(e) => eprintln!("stream accept: {e}"),
        }
    }

    fn end(&mut self, shared: &Shared) {
        let Some(mut stream) = self.stream.take() else { return };
        let fallback = stream.finish(&mut |_, _| {}).unwrap_or_default();
        let text = if self.audio.len() as f32 / SR as f32 > 20.0 {
            // recognize's memory grows quadratically with length and training saw at most 20 s
            fallback
        } else {
            let options = Options { beam: Some(self.beam), words: self.words.clone(), fillers: Some(false), ..Options::default() };
            match self.model.search(Mode::Full, &options, &nfkc) {
                Ok(search) => match self.model.recognize(&self.audio, search, &|| 0.0, &mut |_, _| {}) {
                    Ok((tokens, _)) if !tokens.is_empty() => self.model.text(&tokens, Some(false)),
                    _ => fallback,
                },
                Err(_) => fallback,
            }
        };
        let text = shared.dict.read().unwrap().apply(&text);
        let text = text.trim();
        if !text.is_empty() {
            println!("+ {text}");
            shared.send_commit(text);
        }
    }
}

// ---------------------------------------------------------------- energy VAD

pub enum VadEvent {
    Begin,
    Frame(Vec<f32>),
    End,
}

/// Energy VAD with hysteresis, pre-roll and an adaptive noise floor. The microphone noise floor on a
/// typical desktop setup sits below RMS 0.005 while speech vowels exceed 0.02; the floor tracker
/// keeps the thresholds honest when the room hums or the user cranks the gain.
///
/// Frames inside speech — including its intra-utterance pauses — flow to the recognizer untouched;
/// frames outside never reach it, so neither digital silence nor hiss can be hallucinated into text.
struct Vad {
    open_rms: f32,
    close_rms: f32,
    floor: f32,
    speaking: bool,
    below: usize,
    open_run: usize,
    preroll: Vec<f32>,
    rem: Vec<f32>,
}

const VAD_FRAME: usize = 320; // 20 ms
const VAD_HANGOVER: usize = 30; // frames (600 ms) of quiet that end an utterance
const VAD_MIN_OPEN: usize = 2; // consecutive loud frames to open (clicks don't)
const VAD_PREROLL: usize = 10 * VAD_FRAME; // 200 ms of context before the onset

impl Vad {
    fn new() -> Vad {
        Vad {
            open_rms: 0.012,
            close_rms: 0.006,
            floor: 0.001,
            speaking: false,
            below: 0,
            open_run: 0,
            preroll: Vec::new(),
            rem: Vec::new(),
        }
    }

    fn feed(&mut self, input: &[f32]) -> Vec<VadEvent> {
        let mut out = Vec::new();
        self.rem.extend_from_slice(input);
        let n = self.rem.len() / VAD_FRAME * VAD_FRAME;
        let frames: Vec<f32> = self.rem.drain(..n).collect();
        for frame in frames.chunks_exact(VAD_FRAME) {
            let rms = (frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32).sqrt();
            if self.speaking {
                out.push(VadEvent::Frame(frame.to_vec()));
                if rms < self.close_rms {
                    self.below += 1;
                    if self.below >= VAD_HANGOVER {
                        self.speaking = false;
                        self.below = 0;
                        // hangover frames went into the utterance; that is fine, they are quiet
                        out.push(VadEvent::End);
                        self.track_floor();
                    }
                } else {
                    self.below = 0;
                }
            } else {
                self.floor = self.floor.min(rms).max(0.0002);
                self.preroll.extend_from_slice(frame);
                if self.preroll.len() > VAD_PREROLL {
                    let drop = self.preroll.len() - VAD_PREROLL;
                    self.preroll.drain(..drop);
                }
                self.open_run = if rms > self.open_rms { self.open_run + 1 } else { 0 };
                if self.open_run >= VAD_MIN_OPEN {
                    self.speaking = true;
                    self.below = 0;
                    out.push(VadEvent::Begin);
                    let pre = std::mem::take(&mut self.preroll);
                    out.push(VadEvent::Frame(pre));
                    self.open_run = 0;
                }
            }
        }
        out
    }

    /// Re-derive the open threshold from the quietest floor seen; bounded so a loud room can not
    /// push it into speech territory nor a silent booth make it trigger on breathing.
    fn track_floor(&mut self) {
        let f = self.floor.clamp(0.0005, 0.004);
        self.open_rms = (f * 8.0).clamp(0.008, 0.03);
        self.close_rms = self.open_rms * 0.5;
        self.floor = 0.001;
    }
}

// ---------------------------------------------------------------- resampling (unchanged)

/// Streaming resampler to 16 kHz. Input chunks are arbitrary length; rubato works on fixed-size
/// chunks, so input is buffered and consumed in exact slices. Leftover tail samples flush out
/// when the input cadence is steady, keeping at most one chunk of latency.
pub struct To16k {
    inner: Option<rubato::Async<f32>>,
    inbuf: Vec<f32>,
    outbuf: Vec<f32>,
}

impl To16k {
    pub fn new(src_rate: u32) -> Result<Self> {
        if src_rate == SR {
            return Ok(To16k { inner: None, inbuf: Vec::new(), outbuf: Vec::new() });
        }
        let ratio = SR as f64 / src_rate as f64;
        let params = rubato::SincInterpolationParameters::new(160, rubato::WindowFunction::BlackmanHarris2)
            .interpolation(rubato::SincInterpolationType::Linear);
        let chunk = 1024;
        let resampler = rubato::Async::<f32>::new_sinc(ratio, 1.0, &params, chunk, 1, rubato::FixedAsync::Input)
            .map_err(|e| anyhow::anyhow!("resampler: {e}"))?;
        let outcap = resampler.output_frames_max();
        Ok(To16k { inner: Some(resampler), inbuf: Vec::new(), outbuf: vec![0.0; outcap] })
    }

    /// Consume input samples; append whatever 16 kHz output they produce to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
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
            let indata: Vec<f32> = self.inbuf.drain(..need).collect();
            let input_adapter = match audioadapter_buffers::direct::InterleavedSlice::new(&indata, 1, need) {
                Ok(a) => a,
                Err(_) => break,
            };
            let outcap = self.outbuf.len();
            let mut output_adapter = match audioadapter_buffers::direct::InterleavedSlice::new_mut(&mut self.outbuf, 1, outcap) {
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
