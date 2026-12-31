// Offline-transcription probe: compare the chunked full-context pass against live Session output.
// usage: probe <wav> [hotwords comma separated]
fn main() {
    let wav = std::env::args().nth(1).expect("usage: probe <wav>");
    let mut reader = hound::WavReader::open(&wav).unwrap();
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16000, "probe expects 16 kHz wav");
    let ch = spec.channels as usize;
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect::<Vec<_>>()
        .chunks_exact(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect();

    let mut models = tinyasr::Models::load_file("models/ja.tzf", "models/silero_vad.onnx").unwrap();
    models.set_threads(4);
    let beam: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(tinyasr::DEFAULT_BEAM);
    let mut t = tinyasr::Transcription::new(&models, "ja", beam).unwrap();
    if let Some(hw) = std::env::args().nth(2) {
        let phrases: Vec<&str> = hw.split(',').collect();
        t.set_context_phrases(&phrases, 0.0);
    }
    t.push(&samples);
    t.finish();
    for (pi, piece) in t.enumerate() {
        let t0 = piece.first().map(|w| w.start).unwrap_or(0.0);
        let t1 = piece.last().map(|w| w.end).unwrap_or(0.0);
        eprintln!("[piece {pi}: {} words, {t0:.2}s..{t1:.2}s]", piece.len());
        for (i, w) in piece.iter().enumerate() {
            if i > 0 && !w.join {
                print!(" ");
            }
            print!("{}", w.text);
        }
        println!();
    }
}
