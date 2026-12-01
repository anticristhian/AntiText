use std::path::Path;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow};
use image::{GrayImage, Luma, Rgb, RgbImage, imageops::FilterType};
use imageproc::contours::{BorderType, find_contours};
use imageproc::geometry::min_area_rect;
use imageproc::point::Point;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::models::{BBox, TextRegion, WordBox};
use crate::preprocess::{map_box_to_original, prepare_for_ocr};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn get_ort_env(dll_path: &Path) -> Result<Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init_from(dll_path)
        .map_err(|e| anyhow!("Falha ao inicializar onnxruntime.dll ({}): {e}", dll_path.display()))?
        .build()
        .map_err(|e| anyhow!("Falha ao criar ambiente ORT: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(ORT_ENV.get().cloned().unwrap_or(env))
}

#[derive(Debug, Clone)]
struct Quad {
    pts: [(f32, f32); 4], // ordered: tl, tr, br, bl
    bbox: BBox,
}

pub struct PaddleOcrEngine {
    det_session: Mutex<Session>,
    cls_session: Mutex<Session>,
    rec_session: Mutex<Session>,
    vocab: Vec<String>,
}

impl PaddleOcrEngine {
    /// Load all 3 ONNX models (`PP-OCRv6_det_small`, `ch_ppocr_mobile_v2.0_cls_mobile`,
    /// `latin_PP-OCRv5_rec_mobile`) and the Latin character dictionary from `assets_dir`.
    pub fn load(assets_dir: &Path) -> Result<Self> {
        let dll_path = assets_dir.join("bin").join("onnxruntime.dll");
        let env = get_ort_env(&dll_path)?;

        let models_dir = assets_dir.join("models");
        let det_path = models_dir.join("PP-OCRv6_det_small.onnx");
        let cls_path = models_dir.join("ch_ppocr_mobile_v2.0_cls_mobile.onnx");
        let rec_path = models_dir.join("latin_PP-OCRv5_rec_mobile.onnx");
        let dict_path = models_dir.join("latin_dict.txt");

        let det_session = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&det_path)
            .with_context(|| format!("Falha ao carregar {}", det_path.display()))?;

        let cls_session = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&cls_path)
            .with_context(|| format!("Falha ao carregar {}", cls_path.display()))?;

        let rec_session = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&rec_path)
            .with_context(|| format!("Falha ao carregar {}", rec_path.display()))?;

        let dict_raw = std::fs::read_to_string(&dict_path)
            .with_context(|| format!("Falha ao ler {}", dict_path.display()))?;
        let mut vocab = Vec::with_capacity(505);
        vocab.push("blank".to_string());
        for line in dict_raw.lines() {
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            vocab.push(trimmed.to_string());
        }
        vocab.push(" ".to_string());

        Ok(Self {
            det_session: Mutex::new(det_session),
            cls_session: Mutex::new(cls_session),
            rec_session: Mutex::new(rec_session),
            vocab,
        })
    }

    /// Recognize all text lines and word bounding boxes in `orig` (original image coordinates).
    pub fn recognize(&self, orig: &RgbImage) -> Result<Vec<TextRegion>> {
        let (orig_w, orig_h) = orig.dimensions();
        let (padded, scale, pad) = prepare_for_ocr(orig, 1800, 2240, 32);

        let quads = self.detect_boxes(&padded)?;
        if quads.is_empty() {
            return Ok(Vec::new());
        }

        let mut crops = Vec::with_capacity(quads.len());
        let mut orig_bboxes = Vec::with_capacity(quads.len());
        let mut was_vertical = Vec::with_capacity(quads.len());

        for q in &quads {
            let (crop, vertical) = extract_quad_crop(&padded, q);
            crops.push(crop);
            was_vertical.push(vertical);
            orig_bboxes.push(map_box_to_original(
                q.bbox.x1,
                q.bbox.y1,
                q.bbox.x2,
                q.bbox.y2,
                scale,
                pad,
                orig_w,
                orig_h,
            ));
        }

        self.classify_and_flip(&mut crops)?;
        let decoded = self.recognize_crops(&crops)?;

        let mut regions = Vec::new();
        for (idx, item) in decoded.into_iter().enumerate() {
            if item.text.trim().is_empty() || item.confidence < 0.50 {
                continue;
            }
            let line_bbox = orig_bboxes[idx];
            let vertical = was_vertical[idx];

            let mut words = Vec::with_capacity(item.words.len());
            for w in item.words {
                let w_bbox = if vertical {
                    let h = line_bbox.height();
                    BBox::new(
                        line_bbox.x1,
                        line_bbox.y1 + h * w.frac_start,
                        line_bbox.x2,
                        line_bbox.y1 + h * w.frac_end,
                    )
                } else {
                    let lw = line_bbox.width();
                    BBox::new(
                        line_bbox.x1 + lw * w.frac_start,
                        line_bbox.y1,
                        line_bbox.x1 + lw * w.frac_end,
                        line_bbox.y2,
                    )
                };
                words.push(WordBox {
                    text: w.text,
                    bbox: w_bbox,
                    confidence: w.confidence,
                    line_text: item.text.clone(),
                    char_start: w.char_start,
                    char_end: w.char_end,
                });
            }

            regions.push(TextRegion {
                text: item.text,
                bbox: line_bbox,
                confidence: item.confidence,
                words,
            });
        }

        regions.sort_by(|a, b| {
            let ay = (a.bbox.y1 / 12.0).round() as i32;
            let by = (b.bbox.y1 / 12.0).round() as i32;
            ay.cmp(&by)
                .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
        });

        Ok(regions)
    }

    /// Re-read a zoomed-in word crop for 2nd-pass accent/glyph verification.
    pub fn verify_crop(&self, crop: &RgbImage) -> Result<(String, f32)> {
        let quads = self.detect_boxes(crop)?;
        let mut strip_crops = if quads.is_empty() {
            vec![crop.clone()]
        } else {
            quads
                .iter()
                .map(|q| extract_quad_crop(crop, q).0)
                .collect()
        };

        self.classify_and_flip(&mut strip_crops)?;
        let decoded = self.recognize_crops(&strip_crops)?;

        let mut texts = Vec::new();
        let mut conf_sum = 0.0f32;
        let mut count = 0usize;
        for d in decoded {
            let t = d.text.trim();
            if !t.is_empty() && d.confidence >= 0.45 {
                texts.push(t.to_string());
                conf_sum += d.confidence;
                count += 1;
            }
        }
        if count == 0 {
            return Ok((String::new(), 0.0));
        }
        Ok((texts.join(" "), conf_sum / count as f32))
    }

    fn detect_boxes(&self, padded: &RgbImage) -> Result<Vec<Quad>> {
        let (pw, ph) = padded.dimensions();
        if pw < 4 || ph < 4 {
            return Ok(Vec::new());
        }

        let min_side = pw.min(ph) as f32;
        let max_side = pw.max(ph) as f32;
        let mut ratio = if min_side < 736.0 {
            736.0 / min_side
        } else {
            1.0
        };
        if max_side * ratio > 2240.0 {
            ratio = 2240.0 / max_side;
        }

        let det_w = (((pw as f32 * ratio) / 32.0).round() as u32 * 32).max(32);
        let det_h = (((ph as f32 * ratio) / 32.0).round() as u32 * 32).max(32);

        let resized = image::imageops::resize(padded, det_w, det_h, FilterType::Triangle);
        let plane = (det_w * det_h) as usize;
        let mut input_data = vec![0.0f32; 3 * plane];
        for (idx, px) in resized.pixels().enumerate() {
            // BGR channel order with mean=0.5, std=0.5
            input_data[idx] = (px[2] as f32 / 255.0 - 0.5) / 0.5;
            input_data[plane + idx] = (px[1] as f32 / 255.0 - 0.5) / 0.5;
            input_data[2 * plane + idx] = (px[0] as f32 / 255.0 - 0.5) / 0.5;
        }

        let tensor = Tensor::from_array((vec![1usize, 3, det_h as usize, det_w as usize], input_data))?;
        let mut session = self
            .det_session
            .lock()
            .map_err(|_| anyhow!("Lock det_session falhou"))?;
        let outputs = session.run(ort::inputs![tensor])?;
        let (shape, pred_slice) = outputs[0].try_extract_tensor::<f32>()?;
        let out_h = shape.get(2).copied().unwrap_or(det_h as i64) as u32;
        let out_w = shape.get(3).copied().unwrap_or(det_w as i64) as u32;

        // Threshold > 0.3 and 2x2 dilation matching RapidOCR `use_dilation: true`
        let mut mask = GrayImage::new(out_w, out_h);
        for y in 0..out_h {
            let row = (y * out_w) as usize;
            for x in 0..out_w {
                let mut hit = pred_slice[row + x as usize] > 0.3;
                if !hit && x > 0 {
                    hit = pred_slice[row + x as usize - 1] > 0.3;
                }
                if !hit && y > 0 {
                    hit = pred_slice[((y - 1) * out_w + x) as usize] > 0.3;
                }
                if !hit && x > 0 && y > 0 {
                    hit = pred_slice[((y - 1) * out_w + x - 1) as usize] > 0.3;
                }
                if hit {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
        }

        let contours = find_contours::<i32>(&mask);
        let sx = pw as f32 / out_w as f32;
        let sy = ph as f32 / out_h as f32;
        let mut quads = Vec::new();

        for contour in contours.into_iter().take(1000) {
            if contour.border_type != BorderType::Outer || contour.points.len() < 4 {
                continue;
            }
            let rect = min_area_rect(&contour.points);
            let ordered = order_quad_points(rect);

            let w = dist(ordered[0], ordered[1]);
            let h = dist(ordered[0], ordered[3]);
            if w.min(h) < 3.0 {
                continue;
            }

            let score = box_score_fast(pred_slice, out_w, out_h, &ordered);
            if score < 0.5 {
                continue;
            }

            let unclipped = unclip_rect(&ordered, 1.6);
            let mut scaled_pts = [(0.0f32, 0.0f32); 4];
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = 0.0f32;
            let mut max_y = 0.0f32;

            for (i, (px, py)) in unclipped.iter().enumerate() {
                let ox = (*px * sx).clamp(0.0, pw as f32);
                let oy = (*py * sy).clamp(0.0, ph as f32);
                scaled_pts[i] = (ox, oy);
                min_x = min_x.min(ox);
                min_y = min_y.min(oy);
                max_x = max_x.max(ox);
                max_y = max_y.max(oy);
            }

            let rw = dist(scaled_pts[0], scaled_pts[1]);
            let rh = dist(scaled_pts[0], scaled_pts[3]);
            if rw < 4.0 || rh < 4.0 {
                continue;
            }

            quads.push(Quad {
                pts: scaled_pts,
                bbox: BBox::new(min_x, min_y, max_x, max_y),
            });
        }

        quads.sort_by(|a, b| {
            let ay = (a.bbox.y1 / 12.0).round() as i32;
            let by = (b.bbox.y1 / 12.0).round() as i32;
            ay.cmp(&by)
                .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
        });

        Ok(quads)
    }

    fn classify_and_flip(&self, crops: &mut [RgbImage]) -> Result<()> {
        if crops.is_empty() {
            return Ok(());
        }
        const CLS_H: u32 = 48;
        const CLS_W: u32 = 192;
        let plane = (CLS_H * CLS_W) as usize;

        for chunk_start in (0..crops.len()).step_by(6) {
            let chunk_end = (chunk_start + 6).min(crops.len());
            let batch_n = chunk_end - chunk_start;
            let mut batch_data = vec![0.0f32; batch_n * 3 * plane];

            for (bi, crop) in crops[chunk_start..chunk_end].iter().enumerate() {
                let (cw, ch) = crop.dimensions();
                let ratio = cw as f32 / ch.max(1) as f32;
                let resized_w = ((CLS_H as f32 * ratio).ceil() as u32).clamp(1, CLS_W);
                let resized = image::imageops::resize(crop, resized_w, CLS_H, FilterType::Triangle);

                let base = bi * 3 * plane;
                for y in 0..CLS_H {
                    for x in 0..resized_w {
                        let px = resized.get_pixel(x, y);
                        let off = (y * CLS_W + x) as usize;
                        batch_data[base + off] = (px[2] as f32 / 255.0 - 0.5) / 0.5;
                        batch_data[base + plane + off] = (px[1] as f32 / 255.0 - 0.5) / 0.5;
                        batch_data[base + 2 * plane + off] = (px[0] as f32 / 255.0 - 0.5) / 0.5;
                    }
                }
            }

            let tensor = Tensor::from_array((
                vec![batch_n, 3, CLS_H as usize, CLS_W as usize],
                batch_data,
            ))?;
            let mut session = self
                .cls_session
                .lock()
                .map_err(|_| anyhow!("Lock cls_session falhou"))?;
            let outputs = session.run(ort::inputs![tensor])?;
            let (_shape, probs) = outputs[0].try_extract_tensor::<f32>()?;

            for (bi, crop) in crops[chunk_start..chunk_end].iter_mut().enumerate() {
                let p0 = probs.get(bi * 2).copied().unwrap_or(1.0);
                let p1 = probs.get(bi * 2 + 1).copied().unwrap_or(0.0);
                if p1 > p0 && p1 >= 0.9 {
                    *crop = image::imageops::rotate180(crop);
                }
            }
        }

        Ok(())
    }

    fn recognize_crops(&self, crops: &[RgbImage]) -> Result<Vec<DecodedLine>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }

        const REC_H: u32 = 48;
        const BASE_MAX_WH: f32 = 320.0 / 48.0;

        let wh_ratios: Vec<f32> = crops
            .iter()
            .map(|c| {
                let (w, h) = c.dimensions();
                w as f32 / h.max(1) as f32
            })
            .collect();

        let mut indices: Vec<usize> = (0..crops.len()).collect();
        indices.sort_by(|&a, &b| wh_ratios[a].total_cmp(&wh_ratios[b]));

        let mut results: Vec<Option<DecodedLine>> = (0..crops.len()).map(|_| None).collect();

        for chunk in indices.chunks(6) {
            let mut max_wh = BASE_MAX_WH;
            for &idx in chunk {
                max_wh = max_wh.max(wh_ratios[idx]);
            }

            let batch_n = chunk.len();
            let target_w = ((REC_H as f32 * max_wh).round() as u32).max(32);
            let plane = (REC_H * target_w) as usize;
            let mut batch_data = vec![0.0f32; batch_n * 3 * plane];

            for (bi, &idx) in chunk.iter().enumerate() {
                let crop = &crops[idx];
                let resized_w = ((REC_H as f32 * wh_ratios[idx]).ceil() as u32).clamp(1, target_w);
                let resized = image::imageops::resize(crop, resized_w, REC_H, FilterType::Triangle);

                let base = bi * 3 * plane;
                for y in 0..REC_H {
                    for x in 0..resized_w {
                        let px = resized.get_pixel(x, y);
                        let off = (y * target_w + x) as usize;
                        batch_data[base + off] = (px[2] as f32 / 255.0 - 0.5) / 0.5;
                        batch_data[base + plane + off] = (px[1] as f32 / 255.0 - 0.5) / 0.5;
                        batch_data[base + 2 * plane + off] = (px[0] as f32 / 255.0 - 0.5) / 0.5;
                    }
                }
            }

            let tensor = Tensor::from_array((
                vec![batch_n, 3, REC_H as usize, target_w as usize],
                batch_data,
            ))?;
            let mut session = self
                .rec_session
                .lock()
                .map_err(|_| anyhow!("Lock rec_session falhou"))?;
            let outputs = session.run(ort::inputs![tensor])?;
            let (shape, logits) = outputs[0].try_extract_tensor::<f32>()?;

            let t_steps = shape.get(1).copied().unwrap_or(1) as usize;
            let vocab_dim = shape.get(2).copied().unwrap_or(self.vocab.len() as i64) as usize;

            for (bi, &idx) in chunk.iter().enumerate() {
                let row_base = bi * t_steps * vocab_dim;
                let decoded = ctc_decode(
                    &logits[row_base..row_base + t_steps * vocab_dim],
                    t_steps,
                    vocab_dim,
                    &self.vocab,
                    wh_ratios[idx],
                    max_wh,
                );
                results[idx] = Some(decoded);
            }
        }

        Ok(results
            .into_iter()
            .map(|r| r.unwrap_or_default())
            .collect())
    }
}

#[derive(Debug, Default)]
struct DecodedWord {
    text: String,
    frac_start: f32,
    frac_end: f32,
    char_start: usize,
    char_end: usize,
    confidence: f32,
}

#[derive(Debug, Default)]
struct DecodedLine {
    text: String,
    confidence: f32,
    words: Vec<DecodedWord>,
}

fn ctc_decode(
    data: &[f32],
    t_steps: usize,
    vocab_dim: usize,
    vocab: &[String],
    wh_ratio: f32,
    max_wh: f32,
) -> DecodedLine {
    let mut prev_idx: Option<usize> = None;
    let mut chars: Vec<(String, usize, f32)> = Vec::new();

    for t in 0..t_steps {
        let step = &data[t * vocab_dim..(t + 1) * vocab_dim];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (vi, &v) in step.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = vi;
            }
        }

        // Convert to probability if outputs are raw logits (sum != ~1.0)
        let prob = if (0.0..=1.001).contains(&best_v) && step.iter().take(10).all(|&v| v >= 0.0) {
            best_v
        } else {
            let mut sum_exp = 0.0f32;
            for &v in step {
                sum_exp += (v - best_v).exp();
            }
            if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 }
        };

        let is_dup = prev_idx == Some(best_i);
        prev_idx = Some(best_i);
        if is_dup || best_i == 0 {
            continue;
        }
        if let Some(tok) = vocab.get(best_i) {
            chars.push((tok.clone(), t, prob));
        }
    }

    if chars.is_empty() {
        return DecodedLine::default();
    }

    let mut full_text = String::new();
    let mut non_ws_conf_sum = 0.0f32;
    let mut non_ws_count = 0usize;
    let mut char_spans: Vec<(String, usize, usize, usize, f32)> = Vec::with_capacity(chars.len());

    for (tok, t, prob) in chars {
        let byte_start = full_text.len();
        full_text.push_str(&tok);
        let byte_end = full_text.len();
        if !tok.chars().all(|c| c.is_whitespace()) {
            non_ws_conf_sum += prob;
            non_ws_count += 1;
        }
        char_spans.push((tok, t, byte_start, byte_end, prob));
    }

    if non_ws_count == 0 {
        return DecodedLine::default();
    }
    let avg_conf = non_ws_conf_sum / non_ws_count as f32;
    let eff_t = (t_steps as f32 * (wh_ratio / max_wh.max(1e-6))).max(1.0);

    // Group non-whitespace tokens into words with exact CTC timestep bounds
    let mut words = Vec::new();
    let mut cur_word = String::new();
    let mut cur_t_start = 0usize;
    let mut cur_t_end = 0usize;
    let mut cur_byte_start = 0usize;
    let mut cur_byte_end = 0usize;
    let mut cur_conf_sum = 0.0f32;
    let mut cur_count = 0usize;

    for (tok, t, b_start, b_end, prob) in char_spans {
        if tok.chars().all(|c| c.is_whitespace()) {
            if !cur_word.is_empty() {
                words.push(DecodedWord {
                    text: std::mem::take(&mut cur_word),
                    frac_start: (cur_t_start as f32 / eff_t).clamp(0.0, 1.0),
                    frac_end: (((cur_t_end + 1) as f32) / eff_t).clamp(0.0, 1.0),
                    char_start: cur_byte_start,
                    char_end: cur_byte_end,
                    confidence: cur_conf_sum / cur_count as f32,
                });
                cur_conf_sum = 0.0;
                cur_count = 0;
            }
            continue;
        }
        if cur_word.is_empty() {
            cur_t_start = t;
            cur_byte_start = b_start;
        }
        cur_t_end = t;
        cur_byte_end = b_end;
        cur_conf_sum += prob;
        cur_count += 1;
        cur_word.push_str(&tok);
    }

    if !cur_word.is_empty() {
        words.push(DecodedWord {
            text: cur_word,
            frac_start: (cur_t_start as f32 / eff_t).clamp(0.0, 1.0),
            frac_end: (((cur_t_end + 1) as f32) / eff_t).clamp(0.0, 1.0),
            char_start: cur_byte_start,
            char_end: cur_byte_end,
            confidence: cur_conf_sum / cur_count as f32,
        });
    }

    DecodedLine {
        text: full_text,
        confidence: avg_conf,
        words,
    }
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// Order 4 arbitrary rectangle corners into `[tl, tr, br, bl]` matching PaddleOCR's `order_points_clockwise`.
fn order_quad_points(pts: [Point<i32>; 4]) -> [(f32, f32); 4] {
    let mut fpts: Vec<(f32, f32)> = pts.iter().map(|p| (p.x as f32, p.y as f32)).collect();
    fpts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let (tl, bl) = if fpts[0].1 <= fpts[1].1 {
        (fpts[0], fpts[1])
    } else {
        (fpts[1], fpts[0])
    };
    let (tr, br) = if fpts[2].1 <= fpts[3].1 {
        (fpts[2], fpts[3])
    } else {
        (fpts[3], fpts[2])
    };
    [tl, tr, br, bl]
}

fn box_score_fast(pred: &[f32], w: u32, h: u32, quad: &[(f32, f32); 4]) -> f32 {
    let xmin = quad.iter().map(|p| p.0).fold(f32::INFINITY, f32::min).floor().max(0.0) as u32;
    let xmax = quad.iter().map(|p| p.0).fold(0.0f32, f32::max).ceil().min((w - 1) as f32) as u32;
    let ymin = quad.iter().map(|p| p.1).fold(f32::INFINITY, f32::min).floor().max(0.0) as u32;
    let ymax = quad.iter().map(|p| p.1).fold(0.0f32, f32::max).ceil().min((h - 1) as f32) as u32;

    if xmax < xmin || ymax < ymin {
        return 0.0;
    }

    let mut sum = 0.0f32;
    let mut count = 0u32;
    for y in ymin..=ymax {
        let row = (y * w) as usize;
        for x in xmin..=xmax {
            sum += pred[row + x as usize];
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f32 }
}

fn unclip_rect(quad: &[(f32, f32); 4], unclip_ratio: f32) -> [(f32, f32); 4] {
    let w = dist(quad[0], quad[1]).max(1e-6);
    let h = dist(quad[0], quad[3]).max(1e-6);
    let area = w * h;
    let perim = 2.0 * (w + h);
    let d = (area * unclip_ratio) / perim;

    let ux = (quad[1].0 - quad[0].0) / w;
    let uy = (quad[1].1 - quad[0].1) / w;
    let vx = (quad[3].0 - quad[0].0) / h;
    let vy = (quad[3].1 - quad[0].1) / h;

    [
        (quad[0].0 - ux * d - vx * d, quad[0].1 - uy * d - vy * d),
        (quad[1].0 + ux * d - vx * d, quad[1].1 + uy * d - vy * d),
        (quad[2].0 + ux * d + vx * d, quad[2].1 + uy * d + vy * d),
        (quad[3].0 - ux * d + vx * d, quad[3].1 - uy * d + vy * d),
    ]
}

/// Bilinearly warp an oriented quad into an upright horizontal strip, rotating 90° CCW if tall/vertical.
fn extract_quad_crop(src: &RgbImage, q: &Quad) -> (RgbImage, bool) {
    let [tl, tr, br, bl] = q.pts;
    let crop_w = dist(tl, tr).max(dist(bl, br)).round().max(1.0) as u32;
    let crop_h = dist(tl, bl).max(dist(tr, br)).round().max(1.0) as u32;

    let (sw, sh) = src.dimensions();
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    let mut out = RgbImage::new(crop_w, crop_h);

    for cy in 0..crop_h {
        let v = if crop_h > 1 {
            cy as f32 / (crop_h - 1) as f32
        } else {
            0.0
        };
        let lx = tl.0 + (bl.0 - tl.0) * v;
        let ly = tl.1 + (bl.1 - tl.1) * v;
        let rx = tr.0 + (br.0 - tr.0) * v;
        let ry = tr.1 + (br.1 - tr.1) * v;

        for cx in 0..crop_w {
            let u = if crop_w > 1 {
                cx as f32 / (crop_w - 1) as f32
            } else {
                0.0
            };
            let sx = (lx + (rx - lx) * u).clamp(0.0, max_x);
            let sy = (ly + (ry - ly) * u).clamp(0.0, max_y);

            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = src.get_pixel(x0, y0).0;
            let p10 = src.get_pixel(x1, y0).0;
            let p01 = src.get_pixel(x0, y1).0;
            let p11 = src.get_pixel(x1, y1).0;

            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                rgb[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(cx, cy, Rgb(rgb));
        }
    }

    if crop_h as f32 / crop_w.max(1) as f32 >= 1.5 {
        (image::imageops::rotate270(&out), true)
    } else {
        (out, false)
    }
}
