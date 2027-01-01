/// User dictionary: hotword phrases biasing recognition, and replacement rules
/// fixing systematic misreadings before display.
///
/// File format (dict.txt), one entry per line:
///   原神                    -> hotword phrase (context biasing)
///   げんしん=>原神           -> replacement applied to output text
///   # comment / empty lines are ignored
pub struct Dict {
    pub generation: u64,
    pub phrases: Vec<String>,
    /// (from, to), longest `from` first so overlapping rules behave predictably
    pub replacements: Vec<(String, String)>,
}

pub const PATH: &str = "dict.txt";

impl Dict {
    pub fn load_or_default() -> Dict {
        let raw = std::fs::read_to_string(crate::beside_exe(PATH)).unwrap_or_default();
        Dict::parse(raw)
    }

    pub fn parse(raw: String) -> Dict {
        let mut phrases = Vec::new();
        let mut replacements = Vec::new();
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((from, to)) = line.split_once("=>") {
                let (from, to) = (from.trim(), to.trim());
                if !from.is_empty() {
                    replacements.push((from.to_string(), to.to_string()));
                }
            } else {
                phrases.push(line.to_string());
            }
        }
        replacements.sort_by_key(|(f, _)| std::cmp::Reverse(f.chars().count()));
        Dict { generation: 0, phrases, replacements }
    }

    /// Save raw text to disk; the reloaded dict gets a bumped generation.
    pub fn update(raw: String) -> std::io::Result<Dict> {
        std::fs::write(crate::beside_exe(PATH), &raw)?;
        Ok(Dict::parse(raw))
    }

    pub fn apply(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (from, to) in &self.replacements {
            if out.contains(from.as_str()) {
                out = out.replace(from.as_str(), to);
            }
        }
        out
    }
}
