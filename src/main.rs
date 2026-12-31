mod asr;
mod audio;
mod dict;
mod server;
mod settings;

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result, bail};
use clap::Parser;

#[derive(Parser)]
#[command(name = "jima9kun", about = "OBS browser-source subtitles powered by tinyasr")]
struct Cli {
    /// HTTP port for the overlay (/), control page (/control) and SSE events
    #[arg(long, default_value_t = 8321)]
    port: u16,

    /// Input device name (substring match); default: OS default input
    #[arg(long)]
    device: Option<String>,

    /// List input devices and exit
    #[arg(long)]
    list_devices: bool,

    /// Language code of the model (see startup log for the list)
    #[arg(long, default_value = "ja")]
    lang: String,

    /// Recognition threads
    #[arg(long, default_value_t = 4)]
    threads: usize,

    /// Directory with ja.tzf(.gz) and silero_vad.onnx(.gz)
    #[arg(long, default_value = "models")]
    model_dir: PathBuf,

    /// Read this WAV instead of the microphone (test input)
    #[arg(long)]
    file: Option<PathBuf>,

    /// Record the recognizer's 16 kHz input to this WAV (diagnostics)
    #[arg(long)]
    record: Option<PathBuf>,

    /// Noise gate open threshold (input RMS, e.g. 0.008); 0 disables the gate
    #[arg(long)]
    gate: Option<f32>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.list_devices {
        for name in audio::input_device_names() {
            println!("{name}");
        }
        return Ok(());
    }

    let asr_path = inflate_if_needed(&cli.model_dir, format!("{}.tzf", cli.lang).as_str())?;
    let vad_path = inflate_if_needed(&cli.model_dir, "silero_vad.onnx")?;

    println!("loading models…");
    let mut models = tinyasr::Models::load_file(&asr_path, &vad_path)
        .map_err(|e| anyhow::anyhow!("model load: {e}"))?;
    models.set_threads(cli.threads);
    let langs = models.langs().join(", ");
    println!("model languages: {langs}");

    let settings = settings::Settings::load();
    let dict = dict::Dict::load_or_default();
    let (tx, _) = tokio::sync::broadcast::channel::<String>(256);

    let shared = server::Shared {
        tx: tx.clone(),
        settings: Arc::new(RwLock::new(settings)),
        dict: Arc::new(RwLock::new(dict)),
    };

    // audio input: microphone or test wav, both end up as mono f32 chunks at their own rate
    let (audio_rx, src_rate, _stream) = if let Some(wav) = &cli.file {
        let (rx, rate) = audio::feed_file(wav).context("wav input")?;
        (rx, rate, None)
    } else {
        let (rx, rate, stream) = audio::capture(cli.device.as_deref()).context("microphone")?;
        (rx, rate, Some(stream))
    };
    println!("input sample rate: {src_rate} Hz");

    {
        let shared = shared.clone();
        let lang = cli.lang.clone();
        let record = cli.record.clone();
        std::thread::spawn(move || {
            if let Err(e) = asr::run(models, &lang, audio_rx, src_rate, shared, record, cli.gate) {
                eprintln!("asr thread died: {e}");
                std::process::exit(1);
            }
        });
    }

    println!("overlay:  http://localhost:{}/", cli.port);
    println!("control:  http://localhost:{}/control", cli.port);
    println!("add the overlay URL as a browser source in OBS");

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(server::serve(cli.port, shared))
}

/// Inflate `dir/<name>.gz` to `dir/<name>` when only the gz exists; returns the plain file's path.
fn inflate_if_needed(dir: &std::path::Path, name: &str) -> Result<PathBuf> {
    let plain = dir.join(name);
    if plain.exists() {
        return Ok(plain);
    }
    let gz = dir.join(format!("{name}.gz"));
    if !gz.exists() {
        bail!(
            "{} not found (neither {} nor {}.gz). Download with:\n  hf download TelegramMessenger/TinyASR models/{name}.gz models/silero_vad.onnx.gz --local-dir models",
            plain.display(),
            plain.display(),
            plain.display()
        );
    }
    println!("inflating {}…", gz.display());
    let mut input = flate2::read::GzDecoder::new(std::fs::File::open(&gz)?);
    let mut output = std::fs::File::create(&plain)?;
    std::io::copy(&mut input, &mut output)?;
    Ok(plain)
}
