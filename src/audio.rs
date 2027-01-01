use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// What the recognition thread consumes.
pub enum AudioMsg {
    /// Mono f32 samples at the current capture rate.
    Samples(Vec<f32>),
    /// The capture (re)started on a device at this rate; rebuild rate-dependent state.
    Rate(u32),
}

/// Commands the capture supervisor accepts; device switching is live, no restart needed.
pub enum CaptureCmd {
    /// Device name substring; empty string = OS default input.
    Switch(String),
}

pub fn input_device_names() -> Vec<String> {
    let host = cpal::default_host();
    host.input_devices()
        .map(|devs| devs.filter_map(|d| d.description().ok().map(|x| x.name().to_string())).collect())
        .unwrap_or_default()
}

/// Spawn the capture supervisor: owns the cpal stream, forwards audio as AudioMsg, rebuilds the
/// stream when a Switch command arrives. The initial device opens before this returns, so a bad
/// CLI/setting device name fails at startup rather than silently in the thread.
pub fn supervise(initial: Option<&str>) -> Result<(Receiver<AudioMsg>, Sender<CaptureCmd>)> {
    let (audio_tx, audio_rx) = mpsc::channel::<AudioMsg>();
    let (cmd_tx, cmd_rx) = mpsc::channel::<CaptureCmd>();

    let first = open_stream(initial, audio_tx.clone())?;
    audio_tx.send(AudioMsg::Rate(first.rate)).ok();
    let initial_owned = initial.map(|s| s.to_string());

    std::thread::spawn(move || {
        let mut current = first;
        let mut device_match = initial_owned;
        let mut last_errors = 0usize;
        let mut last_rebuild = std::time::Instant::now() - std::time::Duration::from_secs(60);
        loop {
            // poll for commands while watching the stream's health once per tick
            match cmd_rx.recv_timeout(std::time::Duration::from_secs(2)) {
                Ok(CaptureCmd::Switch(name)) => {
                    let want = if name.is_empty() { None } else { Some(name) };
                    if want == device_match {
                        continue;
                    }
                    device_match = want.clone();
                    match open_stream(want.as_deref(), audio_tx.clone()) {
                        Ok(new) => {
                            drop(current.stream); // stop the old capture only after the new one plays
                            audio_tx.send(AudioMsg::Rate(new.rate)).ok();
                            current = new;
                            last_errors = 0;
                        }
                        Err(e) => eprintln!("device switch failed: {e:#}"),
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }

            // watchdog: pro audio interfaces flip their hardware clock when another app grabs
            // them at a different rate, which leaves this client in permanent discontinuity.
            // Reopening renegotiates the rate and heals it; throttle to one rebuild per 10 s.
            let errors = current.errors.load(std::sync::atomic::Ordering::Relaxed);
            let delta = errors.saturating_sub(last_errors);
            last_errors = errors;
            if delta >= 10 && last_rebuild.elapsed() >= std::time::Duration::from_secs(10) {
                eprintln!("input stream unstable ({delta} errors in 2s) - restarting capture");
                last_rebuild = std::time::Instant::now();
                match open_stream(device_match.as_deref(), audio_tx.clone()) {
                    Ok(new) => {
                        drop(current.stream);
                        audio_tx.send(AudioMsg::Rate(new.rate)).ok();
                        current = new;
                        last_errors = 0;
                    }
                    Err(e) => eprintln!("capture restart failed: {e:#}"),
                }
            }
        }
    });
    Ok((audio_rx, cmd_tx))
}

struct Live {
    stream: cpal::Stream,
    rate: u32,
    errors: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// Error callback factory: a single buffer glitch right after stream start is a known
/// WASAPI/pro-audio-device artifact and harmless. Repetition means audio is genuinely
/// being dropped, so those stay loud. Type inference: cpal's error type is unnamed here
/// and unified at the three use sites below.
fn stream_error_logger(count: std::sync::Arc<std::sync::atomic::AtomicUsize>) -> impl FnMut(cpal::Error) + Clone + Send + 'static {
    move |e: cpal::Error| {
        let n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // stay quiet during a spam storm; the supervisor's watchdog reports and rebuilds
        if n == 0 {
            eprintln!("input stream: {e} (one glitch right after startup is harmless on some devices)");
        } else if n < 3 || n % 100 == 0 {
            eprintln!("input stream error ({}x): {e}", n + 1);
        }
    }
}

fn open_stream(device_match: Option<&str>, tx: Sender<AudioMsg>) -> Result<Live> {
    let host = cpal::default_host();
    let device = match device_match {
        Some(pat) => {
            let pat = pat.to_lowercase();
            host.input_devices()?
                .find(|d| {
                    d.description().map(|x| x.name().to_lowercase().contains(&pat)).unwrap_or(false)
                })
                .ok_or_else(|| anyhow!("no input device matching {pat:?}"))?
        }
        None => host.default_input_device().ok_or_else(|| anyhow!("no default input device"))?,
    };
    let name = device.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "?".into());
    let config = device.default_input_config().context("input config")?;
    let rate = config.sample_rate();
    let channels = config.channels() as usize;
    // WASAPI shared capture often picks a tiny device buffer (a few ms); every scheduling
    // jitter then overruns and audio is dropped continuously. 100 ms of slack is irrelevant
    // latency for subtitles but absorbs any realistic scheduling delay.
    let buffer = (rate / 10).max(2048);
    let stream_config = cpal::StreamConfig {
        channels: config.channels(),
        sample_rate: config.sample_rate(),
        buffer_size: cpal::BufferSize::Fixed(buffer),
    };
    println!("input device: {name} ({rate} Hz, {channels} ch, {:?}, buffer {buffer})", config.sample_format());

    let errors = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => {
            let tx = tx.clone();
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<f32> = if channels <= 1 {
                        data.to_vec()
                    } else {
                        data.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()
                    };
                    let _ = tx.send(AudioMsg::Samples(mono));
                },
                stream_error_logger(errors.clone()),
                None,
            )?
        }
        cpal::SampleFormat::I16 => {
            let tx = tx.clone();
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<f32> = data
                        .chunks_exact(channels.max(1))
                        .map(|f| f.iter().map(|&x| x as f32 / 32768.0).sum::<f32>() / f.len() as f32)
                        .collect();
                    let _ = tx.send(AudioMsg::Samples(mono));
                },
                stream_error_logger(errors.clone()),
                None,
            )?
        }
        cpal::SampleFormat::U16 => {
            let tx = tx.clone();
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<f32> = data
                        .chunks_exact(channels.max(1))
                        .map(|f| {
                            f.iter().map(|&x| (x as f32 - 32768.0) / 32768.0).sum::<f32>() / f.len() as f32
                        })
                        .collect();
                    let _ = tx.send(AudioMsg::Samples(mono));
                },
                stream_error_logger(errors.clone()),
                None,
            )?
        }
        other => bail!("unsupported input sample format {other:?}"),
    };
    stream.play()?;
    Ok(Live { stream, rate, errors })
}

/// Test input: stream a WAV file as pseudo-live mono chunks at its own rate,
/// then keep sending silence so utterance end detection fires as with a quiet mic.
pub fn feed_file(path: &Path) -> Result<(Receiver<AudioMsg>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    if spec.bits_per_sample != 16 || spec.sample_format != hound::SampleFormat::Int {
        bail!("wav must be 16-bit PCM (got {:?} {} bits)", spec.sample_format, spec.bits_per_sample);
    }
    let rate = spec.sample_rate;
    let channels = spec.channels as usize;
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .collect::<hound::Result<Vec<_>>>()?
        .into_iter()
        .map(|x| x as f32 / 32768.0)
        .collect();
    let mono: Vec<f32> = if channels <= 1 {
        samples
    } else {
        samples.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()
    };

    let (tx, rx) = mpsc::channel::<AudioMsg>();
    std::thread::spawn(move || {
        tx.send(AudioMsg::Rate(rate)).ok();
        let chunk = (rate as usize) / 50; // 20 ms per piece, fed in real time
        for piece in mono.chunks(chunk.max(1)) {
            if tx.send(AudioMsg::Samples(piece.to_vec())).is_err() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        loop {
            if tx.send(AudioMsg::Samples(vec![0.0; chunk.max(1)])).is_err() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    });
    Ok((rx, rate))
}
