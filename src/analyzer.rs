use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use imageproc::drawing::{
    draw_filled_circle_mut, draw_hollow_rect_mut, draw_line_segment_mut, draw_text_mut,
};
use imageproc::rect::Rect;

use crate::models::{
    AnalysisResult, BBox, SpellingError, TextRegion, expand_quad, point_in_quad, quad_dist,
    quad_is_tilted, sub_quad,
};
use crate::ocr::{AnalysisCancelled, PaddleOcrEngine};
use crate::preprocess::{extract_zoom_quad_crop, load_image_rgb};
use crate::spellcheck::PortugueseSpellChecker;

fn byte_to_char_idx(s: &str, byte_idx: usize) -> usize {
    let mut safe = byte_idx.min(s.len());
    while safe > 0 && !s.is_char_boundary(safe) {
        safe -= 1;
    }
    s[..safe].chars().count()
}

fn locate_word_quad(
    region: &TextRegion,
    span_start: usize,
    span_end: usize,
) -> ([(f32, f32); 4], BBox, f32) {
    let mut first_quad: Option<[(f32, f32); 4]> = None;
    let mut last_quad: Option<[(f32, f32); 4]> = None;
    let mut conf_sum = 0.0f32;
    let mut count = 0usize;

    for wb in &region.words {
        let ov_start = span_start.max(wb.char_start);
        let ov_end = span_end.min(wb.char_end);
        if ov_end > ov_start {
            let wb_cstart = byte_to_char_idx(&region.text, wb.char_start);
            let wb_cend = byte_to_char_idx(&region.text, wb.char_end);
            let ov_cstart = byte_to_char_idx(&region.text, ov_start);
            let ov_cend = byte_to_char_idx(&region.text, ov_end);
            let wb_len = wb_cend.saturating_sub(wb_cstart).max(1) as f32;
            let f1 = ov_cstart.saturating_sub(wb_cstart) as f32 / wb_len;
            let f2 = ov_cend.saturating_sub(wb_cstart) as f32 / wb_len;
            let slice = sub_quad(wb.quad, f1, f2);
            if first_quad.is_none() {
                first_quad = Some(slice);
            }
            last_quad = Some(slice);
            conf_sum += wb.confidence;
            count += 1;
        }
    }

    if let (Some(fq), Some(lq)) = (first_quad, last_quad)
        && count > 0
    {
        let quad = [fq[0], lq[1], lq[2], fq[3]];
        return (quad, BBox::from_quad(&quad), conf_sum / count as f32);
    }

    let total = region.text.chars().count().max(1) as f32;
    let c_start = byte_to_char_idx(&region.text, span_start);
    let c_end = byte_to_char_idx(&region.text, span_end);
    let f1 = (c_start as f32 / total).clamp(0.0, 1.0);
    let f2 = (c_end as f32 / total).clamp(f1, 1.0);
    let quad = sub_quad(region.quad, f1, f2);
    (quad, BBox::from_quad(&quad), region.confidence)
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

    pub fn analyze_rgb<F>(&self, rgb: &RgbImage, progress_cb: F) -> Result<AnalysisResult>
    where
        F: FnMut(f32, &str),
    {
        self.analyze_rgb_cancellable(rgb, progress_cb, || false)
    }

    pub fn analyze_rgb_cancellable<F, C>(
        &self,
        rgb: &RgbImage,
        mut progress_cb: F,
        is_cancelled: C,
    ) -> Result<AnalysisResult>
    where
        F: FnMut(f32, &str),
        C: Fn() -> bool,
    {
        let t0 = Instant::now();
        let (orig_w, orig_h) = rgb.dimensions();

        progress_cb(0.15, "Reconhecendo textos na imagem (alta precisão)...");
        let regions = self.ocr.recognize_with_scorer_cancellable(
            rgb,
            Some(&|line| self.spellchecker.orientation_plausibility(line)),
            Some(&is_cancelled),
        )?;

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

        let mut res = self.recheck_regions(rgb, regions, 0.0, progress_cb, is_cancelled)?;
        res.elapsed_seconds = t0.elapsed().as_secs_f64();
        Ok(res)
    }

    /// Re-run spellcheck and batched 2nd-pass verification on already-recognized `regions`.
    pub fn recheck_regions<F, C>(
        &self,
        rgb: &RgbImage,
        regions: Vec<TextRegion>,
        elapsed_seconds: f64,
        mut progress_cb: F,
        is_cancelled: C,
    ) -> Result<AnalysisResult>
    where
        F: FnMut(f32, &str),
        C: Fn() -> bool,
    {
        let t0 = Instant::now();
        let (orig_w, orig_h) = rgb.dimensions();

        if is_cancelled() {
            return Err(AnalysisCancelled.into());
        }

        progress_cb(0.60, "Verificando ortografia e acentuação...");
        struct Candidate {
            line_text: String,
            word: String,
            bbox: BBox,
            quad: [(f32, f32); 4],
            conf: f32,
        }

        let mut candidates = Vec::new();
        let mut total_words_checked = 0usize;

        for region in &regions {
            for (word, start, end) in self.spellchecker.extract_candidate_words(&region.text) {
                total_words_checked += 1;
                if !self.spellchecker.is_valid(&word) {
                    let (w_quad, w_bbox, w_conf) = locate_word_quad(region, start, end);
                    let qw = quad_dist(w_quad[0], w_quad[1]);
                    let qh = quad_dist(w_quad[0], w_quad[3]);
                    // Ignore tiny low-confidence decorative logo/icon fragments
                    if w_conf < 0.72 && (qw.min(qh) < 16.0 || qw.max(qh) < 20.0) {
                        continue;
                    }
                    candidates.push(Candidate {
                        line_text: region.text.clone(),
                        word,
                        bbox: w_bbox,
                        quad: w_quad,
                        conf: w_conf,
                    });
                }
            }
        }

        let mut verified_errors = Vec::new();
        if !candidates.is_empty() {
            let mut zoom_crops = Vec::with_capacity(candidates.len());
            for cand in &candidates {
                if is_cancelled() {
                    return Err(AnalysisCancelled.into());
                }
                zoom_crops.push(extract_zoom_quad_crop(rgb, &cand.quad, 72));
            }

            let msg = format!(
                "Confirmando {} palavra(s) suspeita(s) em lote...",
                candidates.len()
            );
            progress_cb(0.75, &msg);

            let reread_results = self
                .ocr
                .verify_crops_batch(&zoom_crops, Some(&is_cancelled))?;

            progress_cb(0.92, "Gerando sugestões ortográficas...");
            for (cand, (reread, _)) in candidates.into_iter().zip(reread_results) {
                if is_cancelled() {
                    return Err(AnalysisCancelled.into());
                }

                let mut is_false_positive = false;
                if !reread.is_empty() {
                    if self.spellchecker.is_ocr_merged_words_fix(&cand.word, &reread) {
                        is_false_positive = true;
                    } else {
                        for (rw, _, _) in self.spellchecker.extract_candidate_words(&reread) {
                            if self.spellchecker.is_ocr_accent_or_glyph_fix(&cand.word, &rw) {
                                is_false_positive = true;
                                break;
                            }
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
                    quad: cand.quad,
                    line_text: cand.line_text,
                    suggestions,
                    confidence: cand.conf,
                    verified_zoom: true,
                    ignored: false,
                });
            }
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
            elapsed_seconds: if elapsed_seconds > 0.0 {
                elapsed_seconds
            } else {
                t0.elapsed().as_secs_f64()
            },
            extracted_text,
        })
    }
}

fn load_ui_font_bytes() -> Option<Vec<u8>> {
    let sys_root = std::env::var("SystemRoot")
        .or_else(|_| std::env::var("WINDIR"))
        .unwrap_or_else(|_| r"C:\Windows".to_string());
    let fonts_dir = PathBuf::from(sys_root).join("Fonts");
    for name in [
        "arialbd.ttf",
        "segoeuib.ttf",
        "arial.ttf",
        "segoeui.ttf",
        "tahoma.ttf",
    ] {
        let cand = fonts_dir.join(name);
        if let Ok(bytes) = std::fs::read(&cand) {
            return Some(bytes);
        }
    }
    None
}

fn get_ui_font() -> Option<FontRef<'static>> {
    static UI_FONT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    let bytes = UI_FONT.get_or_init(load_ui_font_bytes).as_deref()?;
    FontRef::try_from_slice(bytes).ok()
}

/// Render a copy of `orig` with active red error boxes and numbered circular badges.
pub fn render_annotated_image(orig: &RgbImage, errors: &[SpellingError]) -> RgbImage {
    let mut canvas = orig.clone();
    let (w, h) = canvas.dimensions();
    let img_ref = w.max(h) as f32;
    let stroke_w = (img_ref * 0.0025).clamp(2.0, 6.0).round() as i32;
    let badge_r = (img_ref * 0.014).clamp(11.0, 22.0).round() as i32;
    let red = Rgb([220u8, 38u8, 38u8]);
    let white = Rgb([255u8, 255u8, 255u8]);
    let font = get_ui_font();

    for err in errors {
        if err.ignored {
            continue;
        }
        let qw = quad_dist(err.quad[0], err.quad[1]);
        let qh = quad_dist(err.quad[0], err.quad[3]);
        let pad = (qw.min(qh) * 0.14).clamp(3.0, 8.0);

        let (bx, by) = if quad_is_tilted(&err.quad) {
            let padded = expand_quad(err.quad, pad, pad);
            let pbox = BBox::from_quad(&padded);
            let px1 = (pbox.x1.floor() as i32).max(0);
            let py1 = (pbox.y1.floor() as i32).max(0);
            let px2 = (pbox.x2.ceil() as i32).min(w as i32 - 1);
            let py2 = (pbox.y2.ceil() as i32).min(h as i32 - 1);

            for py in py1..=py2 {
                for px in px1..=px2 {
                    if point_in_quad((px as f32 + 0.5, py as f32 + 0.5), &padded) {
                        let p = canvas.get_pixel_mut(px as u32, py as u32);
                        p[0] = ((p[0] as f32 * 0.82) + 239.0 * 0.18).round() as u8;
                        p[1] = ((p[1] as f32 * 0.82) + 68.0 * 0.18).round() as u8;
                        p[2] = ((p[2] as f32 * 0.82) + 68.0 * 0.18).round() as u8;
                    }
                }
            }

            let cx = padded.iter().map(|p| p.0).sum::<f32>() * 0.25;
            let cy = padded.iter().map(|p| p.1).sum::<f32>() * 0.25;
            for e in 0..4 {
                let a = padded[e];
                let b = padded[(e + 1) % 4];
                let ex = b.0 - a.0;
                let ey = b.1 - a.1;
                let elen = (ex * ex + ey * ey).sqrt().max(1e-6);
                let mut nx = -ey / elen;
                let mut ny = ex / elen;
                let mid_x = (a.0 + b.0) * 0.5;
                let mid_y = (a.1 + b.1) * 0.5;
                if nx * (mid_x - cx) + ny * (mid_y - cy) < 0.0 {
                    nx = -nx;
                    ny = -ny;
                }
                for s in 0..stroke_w {
                    let off = s as f32;
                    draw_line_segment_mut(
                        &mut canvas,
                        (a.0 + nx * off, a.1 + ny * off),
                        (b.0 + nx * off, b.1 + ny * off),
                        red,
                    );
                }
            }

            let top_pt = padded
                .iter()
                .copied()
                .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)))
                .unwrap_or(padded[0]);
            (
                (top_pt.0.round() as i32 - (badge_r as f32 * 0.35) as i32)
                    .clamp(badge_r + 2, (w as i32 - badge_r - 3).max(badge_r + 2)),
                (top_pt.1.round() as i32 - (badge_r as f32 * 0.55) as i32)
                    .clamp(badge_r + 2, (h as i32 - badge_r - 3).max(badge_r + 2)),
            )
        } else {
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

            (
                (x1 - (badge_r as f32 * 0.35) as i32)
                    .clamp(badge_r + 2, (w as i32 - badge_r - 3).max(badge_r + 2)),
                (y1 - (badge_r as f32 * 0.55) as i32)
                    .clamp(badge_r + 2, (h as i32 - badge_r - 3).max(badge_r + 2)),
            )
        };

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
}

/// Export the original image with active red error boxes and numbered circular badges.
pub fn export_annotated_image(
    orig: &RgbImage,
    errors: &[SpellingError],
    output_path: &Path,
) -> Result<()> {
    let canvas = render_annotated_image(orig, errors);
    canvas
        .save(output_path)
        .with_context(|| format!("Falha ao salvar imagem marcada em {}", output_path.display()))?;
    Ok(())
}
