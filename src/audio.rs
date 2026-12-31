use std::path::Path;
use std::sync::mpsc::{self, Receiver};

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Mono f32 chunks at the device's own sample rate.
pub type AudioRx = Receiver<Vec<f32>>;

pub fn input_device_names() -> Vec<String> {
    let host = cpal::default_host();
    host.input_devices()
        .map(|devs| devs.filter_map(|d| d.description().ok().map(|x| x.name().to_string())).collect())
        .unwrap_or_default()
}

/// Start capturing the microphone. Returns (chunk receiver, sample rate, stream to keep alive).
pub fn capture(device_match: Option<&str>) -> Result<(AudioRx, u32, cpal::Stream)> {
    let host = cpal::default_host();
    let device = match device_match {
        Some(pat) => {
            let pat = pat.to_lowercase();
            host.input_devices()?
                .find(|d| {
                    d.description().map(|x| x.name().to_lowercase().contains(&pat)).unwrap_or(false)
                })
                .ok_or_else(|| anyhow!("no input device matching {pat:?}; run with --list-devices"))?
        }
        None => host.default_input_device().ok_or_else(|| anyhow!("no default input device"))?,
    };
    let name = device.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "?".into());
    let config = device.default_input_config().context("input config")?;
    let rate = config.sample_rate();
    let channels = config.channels() as usize;
    println!("input device: {name} ({rate} Hz, {channels} ch, {:?})", config.sample_format());

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 =>         device.build_input_stream(
            config.config(),
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                let mono: Vec<f32> = if channels <= 1 {
                    data.to_vec()
                } else {
                    data.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()
                };
                let _ = tx.send(mono);
            },
            |e| eprintln!("input stream error: {e}"),
            None,
        )?,
        cpal::SampleFormat::I16 =>         device.build_input_stream(
            config.config(),
            move |data: &[i16], _: &cpal::InputCallbackInfo| {
                let mono: Vec<f32> = data
                    .chunks_exact(channels.max(1))
                    .map(|f| f.iter().map(|&x| x as f32 / 32768.0).sum::<f32>() / f.len() as f32)
                    .collect();
                let _ = tx.send(mono);
            },
            |e| eprintln!("input stream error: {e}"),
            None,
        )?,
        cpal::SampleFormat::U16 =>         device.build_input_stream(
            config.config(),
            move |data: &[u16], _: &cpal::InputCallbackInfo| {
                let mono: Vec<f32> = data
                    .chunks_exact(channels.max(1))
                    .map(|f| {
                        f.iter().map(|&x| (x as f32 - 32768.0) / 32768.0).sum::<f32>() / f.len() as f32
                    })
                    .collect();
                let _ = tx.send(mono);
            },
            |e| eprintln!("input stream error: {e}"),
            None,
        )?,
        other => bail!("unsupported input sample format {other:?}"),
    };
    stream.play()?;
    Ok((rx, rate, stream))
}

/// Test input: stream a WAV file as pseudo-live mono chunks at its own rate,
/// then keep sending silence so end-of-turn detection fires as with a quiet mic.
pub fn feed_file(path: &Path) -> Result<(AudioRx, u32)> {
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

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    std::thread::spawn(move || {
        let chunk = (rate as usize / 50).max(1); // 20 ms pieces
        for piece in mono.chunks(chunk) {
            if tx.send(piece.to_vec()).is_err() {
                return;
            }
            // realtime pacing: the recognizer budgets wall-clock work against audio position,
            // so a test file must arrive at the speed a microphone would deliver it
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // trailing silence, forever: lets VAD + end-of-turn close the last sentence
        let silence = vec![0.0f32; chunk];
        loop {
            if tx.send(silence.clone()).is_err() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    });
    Ok((rx, rate))
}
