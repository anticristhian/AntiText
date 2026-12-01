use std::path::{Path, PathBuf};
use std::time::Instant;

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_filled_circle_mut, draw_hollow_rect_mut, draw_text_mut};
use imageproc::rect::Rect;

use crate::models::{AnalysisResult, BBox, SpellingError, TextRegion};
use crate::ocr::PaddleOcrEngine;
use crate::preprocess::{extract_zoom_crop, load_image_rgb};
use crate::spellcheck::PortugueseSpellChecker;

fn locate_word_bbox(region: &TextRegion, span_start: usize, span_end: usize) -> (BBox, f32) {
    let mut x1 = f32::INFINITY;
    let mut y1 = f32::INFINITY;
    let mut x2 = 0.0f32;
    let mut y2 = 0.0f32;
    let mut conf_sum = 0.0f32;
    let mut count = 0usize;

    for wb in &region.words {
        let ov_start = span_start.max(wb.char_start);
        let ov_end = span_end.min(wb.char_end);
        if ov_end > ov_start {
            let wb_len = (wb.char_end - wb.char_start).max(1) as f32;
            let f1 = (ov_start - wb.char_start) as f32 / wb_len;
            let f2 = (ov_end - wb.char_start) as f32 / wb_len;
            let w = wb.bbox.width();
            x1 = x1.min(wb.bbox.x1 + w * f1);
            x2 = x2.max(wb.bbox.x1 + w * f2);
            y1 = y1.min(wb.bbox.y1);
            y2 = y2.max(wb.bbox.y2);
            conf_sum += wb.confidence;
            count += 1;
        }
    }

    if count > 0 {
        return (BBox::new(x1, y1, x2, y2), conf_sum / count as f32);
    }

    let total = region.text.len().max(1) as f32;
    let f1 = (span_start as f32 / total).clamp(0.0, 1.0);
    let f2 = (span_end as f32 / total).clamp(f1, 1.0);
    let w = region.bbox.width();
    (
        BBox::new(
            region.bbox.x1 + w * f1,
            region.bbox.y1,
            region.bbox.x1 + w * f2,
            region.bbox.y2,
        ),
        region.confidence,
    )
}

pub struct ImageSpellAnalyzer {
    pub ocr: PaddleOcrEngine,
    pub spellchecker: PortugueseSpellChecker,
}

impl ImageSpellAnalyzer {
    pub fn load(assets_dir: &Path, user_dict_path: Option<PathBuf>) -> Result<Self> {
        let spellchecker = PortugueseSpellChecker::load(assets_dir, user_dict_path)?;
        let ocr = PaddleOcrEngine::load(assets_dir)?;
        Ok(Self { ocr, spellchecker })
    }

    pub fn analyze_path<F>(&self, path: &Path, progress_cb: F) -> Result<AnalysisResult>
    where
        F: FnMut(f32, &str),
    {
        let rgb = load_image_rgb(path)?;
        self.analyze_rgb(&rgb, progress_cb)
    }

    pub fn analyze_rgb<F>(&self, rgb: &RgbImage, mut progress_cb: F) -> Result<AnalysisResult>
    where
        F: FnMut(f32, &str),
    {
        let t0 = Instant::now();
        let (orig_w, orig_h) = rgb.dimensions();

        progress_cb(0.15, "Reconhecendo textos na imagem (alta precisão)...");
        let regions = self.ocr.recognize(rgb)?;

        if regions.is_empty() {
            progress_cb(1.0, "Análise concluída.");
            return Ok(AnalysisResult {
                image_width: orig_w,
                image_height: orig_h,
                regions: Vec::new(),
                errors: Vec::new(),
                total_words_checked: 0,
                elapsed_seconds: t0.elapsed().as_secs_f64(),
                extracted_text: String::new(),
            });
        }

        progress_cb(0.60, "Verificando ortografia e acentuação...");
        struct Candidate<'a> {
            region: &'a TextRegion,
            word: String,
            bbox: BBox,
            conf: f32,
        }

        let mut candidates = Vec::new();
        let mut total_words_checked = 0usize;

        for region in &regions {
            for (word, start, end) in self.spellchecker.extract_candidate_words(&region.text) {
                total_words_checked += 1;
                if !self.spellchecker.is_valid(&word) {
                    let (w_bbox, w_conf) = locate_word_bbox(region, start, end);
                    // Ignore tiny low-confidence decorative logo/icon fragments
                    if w_conf < 0.72 && (w_bbox.height() < 16.0 || w_bbox.width() < 20.0) {
                        continue;
                    }
                    candidates.push(Candidate {
                        region,
                        word,
                        bbox: w_bbox,
                        conf: w_conf,
                    });
                }
            }
        }

        let total_cands = candidates.len();
        let mut verified_errors = Vec::new();

        for (idx, cand) in candidates.into_iter().enumerate() {
            if total_cands > 0 {
                let pct = 0.65 + 0.30 * ((idx + 1) as f32 / total_cands as f32);
                let msg = format!(
                    "Confirmando palavra suspeita ({}/{}): {}",
                    idx + 1,
                    total_cands,
                    cand.word
                );
                progress_cb(pct, &msg);
            }

            let mut is_false_positive = false;
            let crop = extract_zoom_crop(rgb, &cand.bbox, 72);
            if let Ok((reread, _)) = self.ocr.verify_crop(&crop)
                && !reread.is_empty()
            {
                for (rw, _, _) in self.spellchecker.extract_candidate_words(&reread) {
                    if self.spellchecker.is_ocr_accent_or_glyph_fix(&cand.word, &rw) {
                        is_false_positive = true;
                        break;
                    }
                }
            }

            if is_false_positive {
                continue;
            }

            let suggestions = self.spellchecker.suggest(&cand.word, 5);
            verified_errors.push(SpellingError {
                index: 0,
                word: cand.word,
                bbox: cand.bbox,
                line_text: cand.region.text.clone(),
                suggestions,
                confidence: cand.conf,
                verified_zoom: true,
                ignored: false,
            });
        }

        verified_errors.sort_by(|a, b| {
            let ay = (a.bbox.y1 / 12.0).round() as i32;
            let by = (b.bbox.y1 / 12.0).round() as i32;
            ay.cmp(&by)
                .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
        });

        for (i, err) in verified_errors.iter_mut().enumerate() {
            err.index = i + 1;
        }

        let extracted_text = regions
            .iter()
            .map(|r| r.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        progress_cb(1.0, "Análise concluída.");

        Ok(AnalysisResult {
            image_width: orig_w,
            image_height: orig_h,
            regions,
            errors: verified_errors,
            total_words_checked,
            elapsed_seconds: t0.elapsed().as_secs_f64(),
            extracted_text,
        })
    }
}

fn load_ui_font() -> Option<Vec<u8>> {
    for candidate in [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ] {
        if let Ok(bytes) = std::fs::read(candidate) {
            return Some(bytes);
        }
    }
    None
}

/// Export the original image with active red error boxes and numbered circular badges.
pub fn export_annotated_image(
    orig: &RgbImage,
    errors: &[SpellingError],
    output_path: &Path,
) -> Result<()> {
    let mut canvas = orig.clone();
    let (w, h) = canvas.dimensions();
    let img_ref = w.max(h) as f32;
    let stroke_w = (img_ref * 0.0025).clamp(2.0, 6.0).round() as i32;
    let badge_r = (img_ref * 0.014).clamp(11.0, 22.0).round() as i32;
    let red = Rgb([220u8, 38u8, 38u8]);
    let white = Rgb([255u8, 255u8, 255u8]);

    let font_bytes = load_ui_font();
    let font = font_bytes
        .as_deref()
        .and_then(|b| FontRef::try_from_slice(b).ok());

    for err in errors {
        if err.ignored {
            continue;
        }
        let pad = (err.bbox.height() * 0.14).clamp(3.0, 8.0);
        let x1 = (err.bbox.x1 - pad).max(0.0).round() as i32;
        let y1 = (err.bbox.y1 - pad).max(0.0).round() as i32;
        let x2 = (err.bbox.x2 + pad).min(w as f32 - 1.0).round() as i32;
        let y2 = (err.bbox.y2 + pad).min(h as f32 - 1.0).round() as i32;
        let bw = (x2 - x1).max(8) as u32;
        let bh = (y2 - y1).max(8) as u32;

        // Soft translucent red fill inside box
        for py in y1..(y1 + bh as i32).min(h as i32) {
            for px in x1..(x1 + bw as i32).min(w as i32) {
                let p = canvas.get_pixel_mut(px as u32, py as u32);
                p[0] = ((p[0] as f32 * 0.82) + 239.0 * 0.18).round() as u8;
                p[1] = ((p[1] as f32 * 0.82) + 68.0 * 0.18).round() as u8;
                p[2] = ((p[2] as f32 * 0.82) + 68.0 * 0.18).round() as u8;
            }
        }

        for s in 0..stroke_w {
            let rx = (x1 - s).max(0);
            let ry = (y1 - s).max(0);
            let rw = (bw as i32 + 2 * s).min(w as i32 - rx).max(1) as u32;
            let rh = (bh as i32 + 2 * s).min(h as i32 - ry).max(1) as u32;
            draw_hollow_rect_mut(&mut canvas, Rect::at(rx, ry).of_size(rw, rh), red);
        }

        let bx = (x1 - (badge_r as f32 * 0.35) as i32).max(badge_r + 2);
        let by = (y1 - (badge_r as f32 * 0.55) as i32).max(badge_r + 2);
        draw_filled_circle_mut(&mut canvas, (bx, by), badge_r + 2, white);
        draw_filled_circle_mut(&mut canvas, (bx, by), badge_r, red);

        if let Some(ref f) = font {
            let label = err.index.to_string();
            let scale = PxScale::from((badge_r as f32) * 1.35);
            let scaled = f.as_scaled(scale);
            let mut text_w = 0.0f32;
            for ch in label.chars() {
                text_w += scaled.h_advance(f.glyph_id(ch));
            }
            let tx = (bx as f32 - text_w * 0.5).round() as i32;
            let ty = (by as f32 - scale.y * 0.52).round() as i32;
            draw_text_mut(&mut canvas, white, tx, ty, scale, f, &label);
        }
    }

    canvas
        .save(output_path)
        .with_context(|| format!("Falha ao salvar imagem marcada em {}", output_path.display()))?;
    Ok(())
}
