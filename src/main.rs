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
#[command(name = "jima9kun", about = "OBS browser-source subtitles powered by chibi-asr-v2")]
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

    /// Beam width of the search; 1 is greedy (less accurate, never hallucinates on noise)
    #[arg(long, default_value_t = 8)]
    beam: usize,

    /// chibi-asr-v2 GGUF file
    #[arg(long, default_value = "models/chibi/chibi-runtime/chibi-asr-v2-int8.gguf")]
    model: PathBuf,

    /// Read this WAV instead of the microphone (test input)
    #[arg(long)]
    file: Option<PathBuf>,

    /// Record the recognizer's 16 kHz input to this raw PCM (diagnostics)
    #[arg(long)]
    record: Option<PathBuf>,

    /// Do not open the control page in the default browser on startup
    #[arg(long)]
    no_open: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.list_devices {
        for name in audio::input_device_names() {
            println!("{name}");
        }
        return Ok(());
    }

    // the default model is embedded in the exe; only an explicit --model path must exist
    if cli.model != PathBuf::from("models/chibi/chibi-runtime/chibi-asr-v2-int8.gguf") && !cli.model.exists() {
        bail!("{} not found", cli.model.display());
    }

    let settings = settings::Settings::load();
    let dict = dict::Dict::load_or_default();
    let (tx, _) = tokio::sync::broadcast::channel::<String>(256);

    // audio input: microphone or test wav; mic capture can switch devices live via /control
    let device_setting = cli.device.clone().unwrap_or_else(|| settings.device.clone());
    let (audio_rx, capture_cmd) = if let Some(wav) = &cli.file {
        let (rx, _rate) = audio::feed_file(wav).context("wav input")?;
        (rx, None)
    } else {
        let dev = if device_setting.is_empty() { None } else { Some(device_setting.as_str()) };
        let (rx, cmd) = audio::supervise(dev).context("microphone")?;
        (rx, Some(cmd))
    };

    let shared = server::Shared {
        tx: tx.clone(),
        settings: Arc::new(RwLock::new(settings)),
        dict: Arc::new(RwLock::new(dict)),
        capture_cmd,
    };

    {
        let shared = shared.clone();
        let model = cli.model.clone();
        let beam = cli.beam;
        let record = cli.record.clone();
        std::thread::spawn(move || {
            if let Err(e) = asr::run(&model, beam, audio_rx, asr::SR, shared, record) {
                eprintln!("asr thread died: {e}");
                std::process::exit(1);
            }
        });
    }

    println!("overlay:  http://localhost:{}/", cli.port);
    println!("control:  http://localhost:{}/control", cli.port);
    println!("add the overlay URL as a browser source in OBS");

    if !cli.no_open {
        let url = format!("http://localhost:{}/control", cli.port);
        std::thread::spawn(move || {
            // give the listener a moment to bind so the browser does not hit a dead port
            std::thread::sleep(std::time::Duration::from_millis(700));
            // cmd's start treats the first quoted argument as a window title, hence the empty one
            std::process::Command::new("cmd")
                .args(["/c", "start", "", &url])
                .spawn()
                .ok();
        });
    }

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(server::serve(cli.port, shared))
}
