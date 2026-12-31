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
        let events = session.push(&samples);
        samples.clear();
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
