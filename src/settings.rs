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
    /// Text color, hex
    #[serde(default = "d_text")]
    pub text_color: String,
    /// Outline (shadow) color, hex
    #[serde(default = "d_outline")]
    pub outline_color: String,
    /// Box color behind lines, hex
    #[serde(default = "d_box")]
    pub box_color: String,
    /// Box opacity, percent; 0 = no box
    #[serde(default)]
    pub box_opacity: u32,
    /// Text alignment: center | left
    #[serde(default = "d_align")]
    pub align: String,
    /// Font weight: bold | regular
    #[serde(default = "d_weight")]
    pub weight: String,
    /// Fade/slide-in animation on new lines
    #[serde(default = "d_true")]
    pub anim: bool,
    /// Only the newest line at full size; older lines shrink and dim
    #[serde(default)]
    pub focus_latest: bool,
    /// Input device name substring; empty = OS default
    #[serde(default)]
    pub device: String,
    /// Seconds a committed line stays before fading out even while speech continues; 0 = never
    #[serde(default)]
    pub line_seconds: f32,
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
fn d_text() -> String {
    "#ffffff".into()
}
fn d_outline() -> String {
    "#000000".into()
}
fn d_box() -> String {
    "#000000".into()
}
fn d_align() -> String {
    "center".into()
}
fn d_weight() -> String {
    "bold".into()
}
fn d_true() -> bool {
    true
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            font_size: d_font(),
            max_lines: d_lines(),
            clear_seconds: d_clear(),
            text_color: d_text(),
            outline_color: d_outline(),
            box_color: d_box(),
            box_opacity: 0,
            align: d_align(),
            weight: d_weight(),
            anim: true,
            focus_latest: false,
            device: String::new(),
            line_seconds: 0.0,
        }
    }
}

impl Settings {
    pub fn load() -> Settings {
        std::fs::read_to_string(crate::beside_exe(PATH))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(crate::beside_exe(PATH), json);
        }
    }

    /// Clamp into sane ranges after external input.
    pub fn sanitized(mut self) -> Self {
        self.font_size = self.font_size.clamp(8, 200);
        self.max_lines = self.max_lines.clamp(1, 20);
        self.clear_seconds = self.clear_seconds.clamp(0.0, 600.0);
        self.line_seconds = self.line_seconds.clamp(0.0, 600.0);
        self.box_opacity = self.box_opacity.clamp(0, 100);
        if !valid_hex(&self.text_color) {
            self.text_color = d_text();
        }
        if !valid_hex(&self.outline_color) {
            self.outline_color = d_outline();
        }
        if !valid_hex(&self.box_color) {
            self.box_color = d_box();
        }
        if self.align != "left" && self.align != "center" {
            self.align = d_align();
        }
        if self.weight != "regular" && self.weight != "bold" {
            self.weight = d_weight();
        }
        self
    }
}

fn valid_hex(s: &str) -> bool {
    let h = s.strip_prefix('#').unwrap_or("");
    (h.len() == 6 || h.len() == 3) && h.chars().all(|c| c.is_ascii_hexdigit())
}
