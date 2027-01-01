//! Offline probe for the vendored chibi-asr-v2: probe2 <wav> [words,csv] [beam]
//! Prints stream-mode text and timing to stdout, diagnostics to stderr.
use std::rc::Rc;
use std::time::Instant;

use chibi_asr_v2::recognize::{Mode, Model, Options};

fn read_wav(p: &str) -> (Vec<f32>, u32) {
    let mut r = hound::WavReader::open(p).expect("wav open");
    let spec = r.spec();
    assert_eq!(spec.channels, 1, "mono wav only");
    let rate = spec.sample_rate;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect(),
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
    };
    (samples, rate)
}

fn nfkc(s: &str) -> String {
    s.to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let wav = args.get(1).map(|s| s.as_str()).unwrap_or("testdata/mochi.wav");
    let words: Vec<String> = args.get(2).map(|c| c.split(',').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect()).unwrap_or_default();
    let beam: usize = args.get(3).and_then(|b| b.parse().ok()).unwrap_or(8);

    let bytes = chibi_core::memory::leak_aligned(&std::fs::read("models/chibi/chibi-runtime/chibi-asr-v2-int8.gguf").expect("gguf"));
    let file = chibi_core::gguf::read(bytes).expect("gguf parse");
    let model = Rc::new(Model::new(&file).expect("model"));
    eprintln!("model loaded");

    let (samples, rate) = read_wav(wav);
    assert_eq!(rate, 16000, "16kHz wav only in this probe");
    eprintln!("audio {:.1}s beam={} words={:?}", samples.len() as f32 / 16000.0, beam, words);

    let options = Options { beam: Some(beam), words, fillers: Some(false), ..Options::default() };

    // streaming mode, 20ms blocks like the realtime pipeline
    let t0 = Instant::now();
    let search = model.search(Mode::Stream, &options, &nfkc).expect("search");
    let mut stream = model.stream(search, Some(false));
    let mut last = String::new();
    let block = 320;
    for off in (0..samples.len()).step_by(block) {
        let end = (off + block).min(samples.len());
        for text in stream.accept(&samples[off..end], &mut |_, _| {}).expect("accept") {
            last = text;
        }
    }
    let fin = stream.finish(&mut |_, _| {}).expect("finish");
    let dt = t0.elapsed();
    println!("stream: {fin}");
    eprintln!("stream wallclock: {:.2}s ({:.1}x realtime)", dt.as_secs_f32(), samples.len() as f32 / 16000.0 / dt.as_secs_f32());

    // full-context mode for comparison
    let t0 = Instant::now();
    let search = model.search(Mode::Full, &options, &nfkc).expect("search");
    let (tokens, _time) = model.recognize(&samples, search, &|| 0.0, &mut |_, _| {}).expect("recognize");
    let text = model.text(&tokens, Some(false));
    let dt = t0.elapsed();
    println!("full:   {text}");
    eprintln!("full wallclock: {:.2}s", dt.as_secs_f32());
}
