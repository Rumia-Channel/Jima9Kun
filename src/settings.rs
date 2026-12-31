use serde::{Deserialize, Serialize};

pub const PATH: &str = "settings.json";

#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    /// Subtitle font size, px
    #[serde(default = "d_font")]
    pub font_size: u32,
    /// Max committed sentences shown at once
    #[serde(default = "d_lines")]
    pub max_lines: u32,
    /// Seconds of no activity after which subtitles clear; 0 = never
    #[serde(default = "d_clear")]
    pub clear_seconds: f32,
}

fn d_font() -> u32 {
    34
}
fn d_lines() -> u32 {
    3
}
fn d_clear() -> f32 {
    8.0
}

impl Default for Settings {
    fn default() -> Self {
        Settings { font_size: d_font(), max_lines: d_lines(), clear_seconds: d_clear() }
    }
}

impl Settings {
    pub fn load() -> Settings {
        std::fs::read_to_string(PATH)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(PATH, json);
        }
    }

    /// Clamp into sane ranges after external input.
    pub fn sanitized(mut self) -> Self {
        self.font_size = self.font_size.clamp(8, 200);
        self.max_lines = self.max_lines.clamp(1, 20);
        self.clear_seconds = self.clear_seconds.clamp(0.0, 600.0);
        self
    }
}
