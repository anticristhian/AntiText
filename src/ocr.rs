use std::borrow::Cow;
use std::fmt;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow};
use image::{GrayImage, Luma, RgbImage, imageops::FilterType};
use imageproc::contours::{BorderType, find_contours};
use imageproc::geometry::min_area_rect;
use imageproc::point::Point;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::models::{BBox, TextRegion, WordBox, point_in_quad, quad_dist, sub_quad};
use crate::preprocess::{prepare_for_ocr, warp_quad_bilinear};

#[derive(Debug)]
pub struct AnalysisCancelled;

impl fmt::Display for AnalysisCancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Análise cancelada.")
    }
}

impl std::error::Error for AnalysisCancelled {}

pub fn is_cancelled_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<AnalysisCancelled>().is_some()
}

fn check_cancelled(is_cancelled: Option<&dyn Fn() -> bool>) -> Result<()> {
    if is_cancelled.is_some_and(|f| f()) {
        return Err(AnalysisCancelled.into());
    }
    Ok(())
}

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

        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let heavy_threads = cores.clamp(1, 6);
        let light_threads = (cores / 2).clamp(1, 4);

        let det_session = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(heavy_threads)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&det_path)
            .with_context(|| format!("Falha ao carregar {}", det_path.display()))?;

        let cls_session = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(light_threads)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&cls_path)
            .with_context(|| format!("Falha ao carregar {}", cls_path.display()))?;

        let rec_session = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(heavy_threads)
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
        self.recognize_with_scorer_cancellable(orig, None, None)
    }

    /// Recognize all text lines using an optional language plausibility scorer for orientation disambiguation.
    pub fn recognize_with_scorer(
        &self,
        orig: &RgbImage,
        scorer: Option<&dyn Fn(&str) -> f32>,
    ) -> Result<Vec<TextRegion>> {
        self.recognize_with_scorer_cancellable(orig, scorer, None)
    }

    /// Recognize all text lines with optional plausibility scorer and cooperative cancellation check.
    pub fn recognize_with_scorer_cancellable(
        &self,
        orig: &RgbImage,
        scorer: Option<&dyn Fn(&str) -> f32>,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<Vec<TextRegion>> {
        check_cancelled(is_cancelled)?;
        let (orig_w, orig_h) = orig.dimensions();
        let (padded, scale, pad) = prepare_for_ocr(orig, 1800, 2240, 32);

        check_cancelled(is_cancelled)?;
        let quads = self.detect_boxes(&padded)?;
        if quads.is_empty() {
            return Ok(Vec::new());
        }

        struct QuadMeta {
            crop0: RgbImage,
            is_tilted: bool,
            is_near_square: bool,
            aspect: f32,
            tried: [bool; 4],
        }

        struct CandEval {
            quad_idx: usize,
            shift: u8,
            crop: RgbImage,
            cls_p0: f32,
            decoded: DecodedLine,
        }

        let mut metas = Vec::with_capacity(quads.len());
        let mut cands: Vec<CandEval> = Vec::with_capacity(quads.len() * 2);

        for (qi, q) in quads.iter().enumerate() {
            let crop0 = warp_quad(&padded, &q.pts);
            let (cw, ch) = crop0.dimensions();
            let aspect = cw as f32 / ch.max(1) as f32;
            let dx = q.pts[1].0 - q.pts[0].0;
            let dy = q.pts[1].1 - q.pts[0].1;
            let angle_deg = dy.atan2(dx).to_degrees();
            let is_tilted = angle_deg.abs() > 12.0;
            let is_near_square = aspect < 1.45;

            let mut tried = [false; 4];
            tried[0] = true;
            cands.push(CandEval {
                quad_idx: qi,
                shift: 0,
                crop: crop0.clone(),
                cls_p0: 0.5,
                decoded: DecodedLine::default(),
            });

            if is_tilted || is_near_square {
                tried[2] = true;
                cands.push(CandEval {
                    quad_idx: qi,
                    shift: 2,
                    crop: image::imageops::rotate180(&crop0),
                    cls_p0: 0.5,
                    decoded: DecodedLine::default(),
                });
            }

            if is_near_square {
                tried[1] = true;
                cands.push(CandEval {
                    quad_idx: qi,
                    shift: 1,
                    crop: image::imageops::rotate270(&crop0),
                    cls_p0: 0.5,
                    decoded: DecodedLine::default(),
                });
                tried[3] = true;
                cands.push(CandEval {
                    quad_idx: qi,
                    shift: 3,
                    crop: image::imageops::rotate90(&crop0),
                    cls_p0: 0.5,
                    decoded: DecodedLine::default(),
                });
            }

            metas.push(QuadMeta {
                crop0,
                is_tilted,
                is_near_square,
                aspect,
                tried,
            });
        }

        // Stage 1: classify initial candidates
        check_cancelled(is_cancelled)?;
        let stage1_crops: Vec<&RgbImage> = cands.iter().map(|c| &c.crop).collect();
        let stage1_p0s = self.classify_batch(&stage1_crops)?;
        for (c, p0) in cands.iter_mut().zip(stage1_p0s) {
            c.cls_p0 = p0;
        }

        // If any horizontal non-square crop had low upright confidence, also test 180° flip
        let mut cls_flip_new = Vec::new();
        for cand in &cands {
            let qi = cand.quad_idx;
            if cand.shift == 0
                && !metas[qi].is_tilted
                && !metas[qi].is_near_square
                && !metas[qi].tried[2]
                && cand.cls_p0 < 0.90
            {
                metas[qi].tried[2] = true;
                cls_flip_new.push(CandEval {
                    quad_idx: qi,
                    shift: 2,
                    crop: image::imageops::rotate180(&metas[qi].crop0),
                    cls_p0: 0.5,
                    decoded: DecodedLine::default(),
                });
            }
        }
        if !cls_flip_new.is_empty() {
            check_cancelled(is_cancelled)?;
            let extra_crops: Vec<&RgbImage> = cls_flip_new.iter().map(|c| &c.crop).collect();
            let extra_p0s = self.classify_batch(&extra_crops)?;
            for (c, p0) in cls_flip_new.iter_mut().zip(extra_p0s) {
                c.cls_p0 = p0;
            }
            cands.extend(cls_flip_new);
        }

        // Recognize all Stage 1 candidates
        check_cancelled(is_cancelled)?;
        let rec_crops: Vec<&RgbImage> = cands.iter().map(|c| &c.crop).collect();
        let rec_decoded = self.recognize_crops(&rec_crops)?;
        for (c, dec) in cands.iter_mut().zip(rec_decoded) {
            c.decoded = dec;
        }

        // Stage 2 rescue: if a horizontal non-square line still only tried Shift 0 and looks suspicious,
        // evaluate 180° (and 90°/270° if aspect < 1.7)
        let mut rescue = Vec::new();
        for cand in &cands {
            if cand.shift != 0 {
                continue;
            }
            let qi = cand.quad_idx;
            let meta = &mut metas[qi];
            if meta.is_tilted || meta.is_near_square || meta.tried[2] {
                continue;
            }
            let dec = &cand.decoded;
            let low_plausibility = scorer.is_some_and(|s| s(&dec.text) < 0.0);
            if dec.text.trim().is_empty() || dec.confidence < 0.88 || low_plausibility {
                meta.tried[2] = true;
                rescue.push(CandEval {
                    quad_idx: qi,
                    shift: 2,
                    crop: image::imageops::rotate180(&meta.crop0),
                    cls_p0: 0.5,
                    decoded: DecodedLine::default(),
                });
                if meta.aspect < 1.7 {
                    if !meta.tried[1] {
                        meta.tried[1] = true;
                        rescue.push(CandEval {
                            quad_idx: qi,
                            shift: 1,
                            crop: image::imageops::rotate270(&meta.crop0),
                            cls_p0: 0.5,
                            decoded: DecodedLine::default(),
                        });
                    }
                    if !meta.tried[3] {
                        meta.tried[3] = true;
                        rescue.push(CandEval {
                            quad_idx: qi,
                            shift: 3,
                            crop: image::imageops::rotate90(&meta.crop0),
                            cls_p0: 0.5,
                            decoded: DecodedLine::default(),
                        });
                    }
                }
            }
        }
        if !rescue.is_empty() {
            check_cancelled(is_cancelled)?;
            let r_crops: Vec<&RgbImage> = rescue.iter().map(|c| &c.crop).collect();
            let r_p0s = self.classify_batch(&r_crops)?;
            check_cancelled(is_cancelled)?;
            let r_dec = self.recognize_crops(&r_crops)?;
            for ((c, p0), dec) in rescue.iter_mut().zip(r_p0s).zip(r_dec) {
                c.cls_p0 = p0;
                c.decoded = dec;
            }
            cands.extend(rescue);
        }

        // Pick best orientation candidate for each quad
        let mut best_for_quad: Vec<Option<(f32, usize)>> = vec![None; quads.len()];
        for (ci, cand) in cands.iter().enumerate() {
            let dec = &cand.decoded;
            let meta = &metas[cand.quad_idx];
            let score = if dec.text.trim().is_empty() || dec.confidence < 0.35 {
                -10.0
            } else {
                let plausibility = scorer.map_or(0.0, |s| s(&dec.text));
                let horiz_prior = if !meta.is_tilted && !meta.is_near_square && cand.shift == 0 {
                    0.20
                } else {
                    0.0
                };
                dec.confidence + 0.75 * cand.cls_p0 + plausibility + horiz_prior
            };

            let replace = match best_for_quad[cand.quad_idx] {
                None => true,
                Some((best_score, _)) => score > best_score,
            };
            if replace {
                best_for_quad[cand.quad_idx] = Some((score, ci));
            }
        }

        let mut regions = Vec::new();
        for (qi, best) in best_for_quad.into_iter().enumerate() {
            let Some((_, ci)) = best else {
                continue;
            };
            let cand = &cands[ci];
            let item = &cand.decoded;
            if item.text.trim().is_empty() || item.confidence < 0.50 {
                continue;
            }

            let win_pts = shift_quad(quads[qi].pts, cand.shift);
            let orig_quad = map_quad_to_original(&win_pts, scale, pad, orig_w, orig_h);
            let line_bbox = BBox::from_quad(&orig_quad);

            let mut words = Vec::with_capacity(item.words.len());
            for w in &item.words {
                let w_quad = sub_quad(orig_quad, w.frac_start, w.frac_end);
                let w_bbox = BBox::from_quad(&w_quad);
                words.push(WordBox {
                    text: w.text.clone(),
                    bbox: w_bbox,
                    quad: w_quad,
                    confidence: w.confidence,
                    line_text: item.text.clone(),
                    char_start: w.char_start,
                    char_end: w.char_end,
                });
            }

            regions.push(TextRegion {
                text: item.text.clone(),
                bbox: line_bbox,
                quad: orig_quad,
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

    /// Re-read a batch of zoomed-in upright word crops for 2nd-pass accent/glyph verification.
    pub fn verify_crops_batch(
        &self,
        crops: &[RgbImage],
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<Vec<(String, f32)>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }

        let mut strips: Vec<(usize, Cow<'_, RgbImage>)> = Vec::with_capacity(crops.len());
        for (i, crop) in crops.iter().enumerate() {
            check_cancelled(is_cancelled)?;
            let quads = self.detect_boxes_with_limits(crop, 0.0, 512.0)?;
            if quads.is_empty() {
                strips.push((i, Cow::Borrowed(crop)));
            } else {
                for q in quads {
                    // Keep the quad oriented along (+1, 0) because extract_zoom_quad_crop already uprighted it.
                    let mut best_pts = q.pts;
                    let mut best_dx = f32::NEG_INFINITY;
                    for shift in 0..4u8 {
                        let s_pts = shift_quad(q.pts, shift);
                        let len = quad_dist(s_pts[0], s_pts[1]).max(1e-6);
                        let cos_x = (s_pts[1].0 - s_pts[0].0) / len;
                        if cos_x > best_dx {
                            best_dx = cos_x;
                            best_pts = s_pts;
                        }
                    }
                    strips.push((i, Cow::Owned(warp_quad(crop, &best_pts))));
                }
            }
        }

        check_cancelled(is_cancelled)?;
        let strip_refs: Vec<&RgbImage> = strips.iter().map(|(_, img)| img.as_ref()).collect();
        let decoded = self.recognize_crops(&strip_refs)?;

        let mut texts: Vec<Vec<String>> = vec![Vec::new(); crops.len()];
        let mut conf_sums = vec![0.0f32; crops.len()];
        let mut counts = vec![0usize; crops.len()];

        for ((crop_idx, _), d) in strips.into_iter().zip(decoded) {
            let t = d.text.trim();
            if !t.is_empty() && d.confidence >= 0.45 {
                texts[crop_idx].push(t.to_string());
                conf_sums[crop_idx] += d.confidence;
                counts[crop_idx] += 1;
            }
        }

        Ok((0..crops.len())
            .map(|i| {
                if counts[i] == 0 {
                    (String::new(), 0.0)
                } else {
                    (texts[i].join(" "), conf_sums[i] / counts[i] as f32)
                }
            })
            .collect())
    }

    /// Re-read a zoomed-in upright word crop for 2nd-pass accent/glyph verification.
    pub fn verify_crop(&self, crop: &RgbImage) -> Result<(String, f32)> {
        let mut res = self.verify_crops_batch(std::slice::from_ref(crop), None)?;
        Ok(res.pop().unwrap_or_else(|| (String::new(), 0.0)))
    }

    fn detect_boxes(&self, padded: &RgbImage) -> Result<Vec<Quad>> {
        self.detect_boxes_with_limits(padded, 736.0, 2240.0)
    }

    fn detect_boxes_with_limits(
        &self,
        padded: &RgbImage,
        min_side_target: f32,
        max_side_target: f32,
    ) -> Result<Vec<Quad>> {
        let (pw, ph) = padded.dimensions();
        if pw < 4 || ph < 4 {
            return Ok(Vec::new());
        }

        let min_side = pw.min(ph) as f32;
        let max_side = pw.max(ph) as f32;
        let mut ratio = if min_side_target > 0.0 && min_side < min_side_target {
            min_side_target / min_side
        } else {
            1.0
        };
        if max_side * ratio > max_side_target {
            ratio = max_side_target / max_side;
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

            let w = quad_dist(ordered[0], ordered[1]);
            let h = quad_dist(ordered[0], ordered[3]);
            if w.min(h) < 3.0 {
                continue;
            }

            let score = box_score_fast(pred_slice, out_w, out_h, &ordered);
            if score < 0.5 {
                continue;
            }

            let unclipped = unclip_rect(&ordered, 1.6);
            let mut scaled_pts = [(0.0f32, 0.0f32); 4];
            for (i, (px, py)) in unclipped.iter().enumerate() {
                scaled_pts[i] = ((*px * sx).clamp(0.0, pw as f32), (*py * sy).clamp(0.0, ph as f32));
            }
            let scaled_pts = canonicalize_quad(scaled_pts);

            let rw = quad_dist(scaled_pts[0], scaled_pts[1]);
            let rh = quad_dist(scaled_pts[0], scaled_pts[3]);
            if rw < 4.0 || rh < 4.0 {
                continue;
            }

            quads.push(Quad {
                pts: scaled_pts,
                bbox: BBox::from_quad(&scaled_pts),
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

    fn classify_batch(&self, crops: &[&RgbImage]) -> Result<Vec<f32>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        const CLS_H: u32 = 48;
        const CLS_W: u32 = 192;
        let plane = (CLS_H * CLS_W) as usize;
        let mut p0_scores = Vec::with_capacity(crops.len());

        for chunk_start in (0..crops.len()).step_by(6) {
            let chunk_end = (chunk_start + 6).min(crops.len());
            let batch_n = chunk_end - chunk_start;
            let mut batch_data = vec![0.0f32; batch_n * 3 * plane];

            for (bi, crop) in crops[chunk_start..chunk_end].iter().enumerate() {
                let (cw, ch) = crop.dimensions();
                let ratio = cw as f32 / ch.max(1) as f32;
                let resized_w = ((CLS_H as f32 * ratio).ceil() as u32).clamp(1, CLS_W);
                let resized = image::imageops::resize(*crop, resized_w, CLS_H, FilterType::Triangle);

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

            for bi in 0..batch_n {
                let p0 = probs.get(bi * 2).copied().unwrap_or(0.5);
                let p1 = probs.get(bi * 2 + 1).copied().unwrap_or(0.5);
                let sum = p0 + p1;
                let norm_p0 = if sum > 1e-6 && p0 >= 0.0 && p1 >= 0.0 {
                    (p0 / sum).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                p0_scores.push(norm_p0);
            }
        }

        Ok(p0_scores)
    }

    fn recognize_crops(&self, crops: &[&RgbImage]) -> Result<Vec<DecodedLine>> {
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
                let crop = crops[idx];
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

/// Sort 4 rectangle corners clockwise around their centroid, then canonically orient `q[0] -> q[1]`
/// along the long edge (left-to-right when roughly horizontal, bottom-to-top when roughly vertical).
fn canonicalize_quad(pts: [(f32, f32); 4]) -> [(f32, f32); 4] {
    let cx = (pts[0].0 + pts[1].0 + pts[2].0 + pts[3].0) * 0.25;
    let cy = (pts[0].1 + pts[1].1 + pts[2].1 + pts[3].1) * 0.25;

    let mut cw = pts;
    cw.sort_by(|a, b| {
        let ang_a = (a.1 - cy).atan2(a.0 - cx);
        let ang_b = (b.1 - cy).atan2(b.0 - cx);
        ang_a.total_cmp(&ang_b)
    });

    let d01 = quad_dist(cw[0], cw[1]);
    let d12 = quad_dist(cw[1], cw[2]);
    let d23 = quad_dist(cw[2], cw[3]);
    let d30 = quad_dist(cw[3], cw[0]);
    let pair_a = (d01 + d23) * 0.5;
    let pair_b = (d12 + d30) * 0.5;

    let (s0, s1) = if pair_a >= pair_b { (0, 2) } else { (1, 3) };
    let dx = cw[(s0 + 1) % 4].0 - cw[s0].0;
    let dy = cw[(s0 + 1) % 4].1 - cw[s0].1;
    let prefer_s0 = if dx.abs() >= dy.abs() {
        dx >= 0.0
    } else {
        dy < 0.0
    };
    let start = if prefer_s0 { s0 } else { s1 };
    shift_quad(cw, start as u8)
}

fn order_quad_points(pts: [Point<i32>; 4]) -> [(f32, f32); 4] {
    canonicalize_quad([
        (pts[0].x as f32, pts[0].y as f32),
        (pts[1].x as f32, pts[1].y as f32),
        (pts[2].x as f32, pts[2].y as f32),
        (pts[3].x as f32, pts[3].y as f32),
    ])
}

fn shift_quad(pts: [(f32, f32); 4], shift: u8) -> [(f32, f32); 4] {
    match shift % 4 {
        0 => pts,
        1 => [pts[1], pts[2], pts[3], pts[0]],
        2 => [pts[2], pts[3], pts[0], pts[1]],
        _ => [pts[3], pts[0], pts[1], pts[2]],
    }
}

fn map_quad_to_original(
    pts: &[(f32, f32); 4],
    scale: f32,
    pad: u32,
    orig_w: u32,
    orig_h: u32,
) -> [(f32, f32); 4] {
    let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
    let pf = pad as f32;
    let max_w = orig_w as f32;
    let max_h = orig_h as f32;
    [
        (((pts[0].0 - pf) * inv).clamp(0.0, max_w), ((pts[0].1 - pf) * inv).clamp(0.0, max_h)),
        (((pts[1].0 - pf) * inv).clamp(0.0, max_w), ((pts[1].1 - pf) * inv).clamp(0.0, max_h)),
        (((pts[2].0 - pf) * inv).clamp(0.0, max_w), ((pts[2].1 - pf) * inv).clamp(0.0, max_h)),
        (((pts[3].0 - pf) * inv).clamp(0.0, max_w), ((pts[3].1 - pf) * inv).clamp(0.0, max_h)),
    ]
}

fn box_score_fast(pred: &[f32], w: u32, h: u32, quad: &[(f32, f32); 4]) -> f32 {
    let xmin = quad.iter().map(|p| p.0).fold(f32::INFINITY, f32::min).floor().max(0.0) as u32;
    let xmax = quad.iter().map(|p| p.0).fold(0.0f32, f32::max).ceil().min((w - 1) as f32) as u32;
    let ymin = quad.iter().map(|p| p.1).fold(f32::INFINITY, f32::min).floor().max(0.0) as u32;
    let ymax = quad.iter().map(|p| p.1).fold(0.0f32, f32::max).ceil().min((h - 1) as f32) as u32;

    if xmax < xmin || ymax < ymin {
        return 0.0;
    }

    let mut sum_in = 0.0f32;
    let mut count_in = 0u32;
    let mut sum_all = 0.0f32;
    let mut count_all = 0u32;

    for y in ymin..=ymax {
        let row = (y * w) as usize;
        let py = y as f32 + 0.5;
        for x in xmin..=xmax {
            let v = pred[row + x as usize];
            sum_all += v;
            count_all += 1;
            if point_in_quad((x as f32 + 0.5, py), quad) {
                sum_in += v;
                count_in += 1;
            }
        }
    }

    if count_in > 0 {
        sum_in / count_in as f32
    } else if count_all > 0 {
        sum_all / count_all as f32
    } else {
        0.0
    }
}

fn unclip_rect(quad: &[(f32, f32); 4], unclip_ratio: f32) -> [(f32, f32); 4] {
    let w = quad_dist(quad[0], quad[1]).max(1e-6);
    let h = quad_dist(quad[0], quad[3]).max(1e-6);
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

fn warp_quad(src: &RgbImage, pts: &[(f32, f32); 4]) -> RgbImage {
    let crop_w = quad_dist(pts[0], pts[1])
        .max(quad_dist(pts[3], pts[2]))
        .round()
        .max(1.0) as u32;
    let crop_h = quad_dist(pts[0], pts[3])
        .max(quad_dist(pts[1], pts[2]))
        .round()
        .max(1.0) as u32;
    warp_quad_bilinear(src, pts, crop_w, crop_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ctc_decode_probs_and_raw_logits() {
        let vocab = vec![
            "blank".to_string(),
            "o".to_string(),
            "i".to_string(),
            " ".to_string(),
            "a".to_string(),
        ];
        // Probability inputs across 6 timesteps: "o" (t=0,1), blank (t=2), "i" (t=3), " " (t=4), "a" (t=5)
        let probs = vec![
            0.05, 0.90, 0.02, 0.01, 0.02, // t=0 -> o
            0.05, 0.88, 0.02, 0.03, 0.02, // t=1 -> o (collapsed)
            0.92, 0.02, 0.02, 0.02, 0.02, // t=2 -> blank
            0.05, 0.02, 0.90, 0.01, 0.02, // t=3 -> i
            0.02, 0.02, 0.02, 0.92, 0.02, // t=4 -> ' '
            0.04, 0.02, 0.02, 0.02, 0.90, // t=5 -> a
        ];
        let dec = ctc_decode(&probs, 6, 5, &vocab, 4.0, 4.0);
        assert_eq!(dec.text, "oi a");
        assert!(dec.confidence > 0.85);
        assert_eq!(dec.words.len(), 2);
        assert_eq!(dec.words[0].text, "oi");
        assert_eq!(dec.words[1].text, "a");
        assert!(dec.words[0].frac_end < dec.words[1].frac_start);

        // Raw logits (negative values) trigger softmax
        let logits = vec![
            -5.0, 4.0, -5.0, -5.0, -5.0, // o
            -5.0, -5.0, 4.0, -5.0, -5.0, // i
        ];
        let dec_raw = ctc_decode(&logits, 2, 5, &vocab, 2.0, 2.0);
        assert_eq!(dec_raw.text, "oi");
        assert!(dec_raw.confidence > 0.95);
    }

    #[test]
    fn test_quad_canonicalize_unclip_and_map() {
        let scrambled = [(100.0, 40.0), (10.0, 20.0), (10.0, 40.0), (100.0, 20.0)];
        let canon = canonicalize_quad(scrambled);
        assert_eq!(canon[0], (10.0, 20.0));
        assert_eq!(canon[1], (100.0, 20.0));
        assert_eq!(canon[2], (100.0, 40.0));
        assert_eq!(canon[3], (10.0, 40.0));

        assert_eq!(shift_quad(canon, 2)[0], (100.0, 40.0));

        let unclipped = unclip_rect(&canon, 1.0);
        assert!(unclipped[0].0 < canon[0].0 && unclipped[0].1 < canon[0].1);
        assert!(unclipped[2].0 > canon[2].0 && unclipped[2].1 > canon[2].1);

        let mapped = map_quad_to_original(
            &[(32.0, 32.0), (232.0, 32.0), (232.0, 72.0), (32.0, 72.0)],
            2.0,
            32,
            200,
            100,
        );
        assert_eq!(mapped[0], (0.0, 0.0));
        assert_eq!(mapped[2], (100.0, 20.0));
    }
}
