use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self {
            x1: x1.min(x2),
            y1: y1.min(y2),
            x2: x1.max(x2),
            y2: y1.max(y2),
        }
    }

    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }
}

#[derive(Debug, Clone)]
pub struct WordBox {
    pub text: String,
    pub bbox: BBox,
    pub confidence: f32,
    pub line_text: String,
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone)]
pub struct TextRegion {
    pub text: String,
    pub bbox: BBox,
    pub confidence: f32,
    pub words: Vec<WordBox>,
}

#[derive(Debug, Clone)]
pub struct SpellingError {
    pub index: usize,
    pub word: String,
    pub bbox: BBox,
    pub line_text: String,
    pub suggestions: Vec<String>,
    pub confidence: f32,
    pub verified_zoom: bool,
    pub ignored: bool,
}

#[derive(Debug, Clone)]
pub struct AnalysisResult {
    pub image_width: u32,
    pub image_height: u32,
    pub regions: Vec<TextRegion>,
    pub errors: Vec<SpellingError>,
    pub total_words_checked: usize,
    pub elapsed_seconds: f64,
    pub extracted_text: String,
}

impl AnalysisResult {
    pub fn active_errors(&self) -> Vec<&SpellingError> {
        self.errors.iter().filter(|e| !e.ignored).collect()
    }
}

/// Locate the `assets/` folder relative to the executable first (prevents CWD hijacking).
pub fn resolve_assets_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for ancestor in dir.ancestors().take(4) {
            let candidate = ancestor.join("assets");
            if candidate.is_dir() {
                return candidate;
            }
        }
    }
    #[cfg(any(debug_assertions, test))]
    {
        let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
        if manifest_candidate.is_dir() {
            return manifest_candidate;
        }
    }
    let cwd_candidate = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("assets");
    if cwd_candidate.is_dir() {
        return cwd_candidate;
    }
    PathBuf::from("assets")
}
