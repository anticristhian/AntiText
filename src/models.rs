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

    pub fn from_quad(quad: &[(f32, f32); 4]) -> Self {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in quad {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        Self::new(min_x, min_y, max_x, max_y)
    }
}

pub fn quad_dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// Linearly slice an oriented quad `[tl, tr, br, bl]` along its reading axis (`tl->tr`, `bl->br`).
pub fn sub_quad(quad: [(f32, f32); 4], f1: f32, f2: f32) -> [(f32, f32); 4] {
    let f1 = f1.clamp(0.0, 1.0);
    let f2 = f2.clamp(f1, 1.0);
    let lerp = |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
    [
        lerp(quad[0], quad[1], f1),
        lerp(quad[0], quad[1], f2),
        lerp(quad[3], quad[2], f2),
        lerp(quad[3], quad[2], f1),
    ]
}

/// Return `true` when edge `tl -> tr` deviates more than ~3 degrees from horizontal or vertical.
pub fn quad_is_tilted(quad: &[(f32, f32); 4]) -> bool {
    let dx = quad[1].0 - quad[0].0;
    let dy = quad[1].1 - quad[0].1;
    let len = (dx * dx + dy * dy).sqrt();
    len > 1e-3 && dx.abs().min(dy.abs()) > 0.055 * len
}

/// Expand an oriented quad `[tl, tr, br, bl]` outward along its local `(u, v)` axes.
pub fn expand_quad(quad: [(f32, f32); 4], pad_u: f32, pad_v: f32) -> [(f32, f32); 4] {
    let w = quad_dist(quad[0], quad[1]).max(1e-6);
    let h = quad_dist(quad[0], quad[3]).max(1e-6);
    let ux = (quad[1].0 - quad[0].0) / w;
    let uy = (quad[1].1 - quad[0].1) / w;
    let vx = (quad[3].0 - quad[0].0) / h;
    let vy = (quad[3].1 - quad[0].1) / h;
    [
        (
            quad[0].0 - ux * pad_u - vx * pad_v,
            quad[0].1 - uy * pad_u - vy * pad_v,
        ),
        (
            quad[1].0 + ux * pad_u - vx * pad_v,
            quad[1].1 + uy * pad_u - vy * pad_v,
        ),
        (
            quad[2].0 + ux * pad_u + vx * pad_v,
            quad[2].1 + uy * pad_u + vy * pad_v,
        ),
        (
            quad[3].0 - ux * pad_u + vx * pad_v,
            quad[3].1 - uy * pad_u + vy * pad_v,
        ),
    ]
}

/// Test whether a point lies inside (or on the boundary of) a convex quad.
pub fn point_in_quad(pt: (f32, f32), quad: &[(f32, f32); 4]) -> bool {
    let mut all_non_neg = true;
    let mut all_non_pos = true;
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let cross = (b.0 - a.0) * (pt.1 - a.1) - (b.1 - a.1) * (pt.0 - a.0);
        if cross < -1e-4 {
            all_non_neg = false;
        }
        if cross > 1e-4 {
            all_non_pos = false;
        }
    }
    all_non_neg || all_non_pos
}

#[derive(Debug, Clone)]
pub struct WordBox {
    pub text: String,
    pub bbox: BBox,
    pub quad: [(f32, f32); 4],
    pub confidence: f32,
    pub line_text: String,
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone)]
pub struct TextRegion {
    pub text: String,
    pub bbox: BBox,
    pub quad: [(f32, f32); 4],
    pub confidence: f32,
    pub words: Vec<WordBox>,
}

#[derive(Debug, Clone)]
pub struct SpellingError {
    pub index: usize,
    pub word: String,
    pub bbox: BBox,
    pub quad: [(f32, f32); 4],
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bbox_basics_and_from_quad() {
        let b = BBox::new(50.0, 40.0, 10.0, 20.0);
        assert_eq!(b.x1, 10.0);
        assert_eq!(b.y1, 20.0);
        assert_eq!(b.x2, 50.0);
        assert_eq!(b.y2, 40.0);
        assert_eq!(b.width(), 40.0);
        assert_eq!(b.height(), 20.0);
        assert_eq!(b.center(), (30.0, 30.0));

        let q = [(10.0, 20.0), (50.0, 15.0), (55.0, 45.0), (5.0, 40.0)];
        let fb = BBox::from_quad(&q);
        assert_eq!(fb, BBox::new(5.0, 15.0, 55.0, 45.0));
    }

    #[test]
    fn test_sub_quad_and_expand_quad() {
        let q = [(0.0, 0.0), (100.0, 0.0), (100.0, 20.0), (0.0, 20.0)];
        let sq = sub_quad(q, 0.25, 0.75);
        assert_eq!(sq, [(25.0, 0.0), (75.0, 0.0), (75.0, 20.0), (25.0, 20.0)]);

        let eq = expand_quad(q, 5.0, 2.0);
        assert_eq!(eq, [(-5.0, -2.0), (105.0, -2.0), (105.0, 22.0), (-5.0, 22.0)]);
    }

    #[test]
    fn test_point_in_quad_and_tilted() {
        let axis_aligned = [(10.0, 10.0), (110.0, 10.0), (110.0, 30.0), (10.0, 30.0)];
        assert!(!quad_is_tilted(&axis_aligned));
        assert!(point_in_quad((50.0, 20.0), &axis_aligned));
        assert!(!point_in_quad((5.0, 20.0), &axis_aligned));

        let vertical = [(10.0, 100.0), (10.0, 10.0), (30.0, 10.0), (30.0, 100.0)];
        assert!(!quad_is_tilted(&vertical));

        let diagonal = [(10.0, 10.0), (90.0, 60.0), (80.0, 75.0), (0.0, 25.0)];
        assert!(quad_is_tilted(&diagonal));
        assert!(point_in_quad((45.0, 42.0), &diagonal));
        assert!(!point_in_quad((90.0, 10.0), &diagonal));
    }
}
