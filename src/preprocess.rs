use std::path::Path;

use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView, Rgb, RgbImage, imageops::FilterType};

use crate::models::{BBox, expand_quad, quad_dist};

/// Convert any loaded `DynamicImage` to an opaque `RgbImage`, compositing transparent
/// images over dark gray (if light text) or white (if dark text) so lettering never vanishes.
pub fn normalize_dynamic_image(img: DynamicImage) -> RgbImage {
    match img {
        DynamicImage::ImageRgb8(rgb) => rgb,
        DynamicImage::ImageLuma8(gray) => DynamicImage::ImageLuma8(gray).to_rgb8(),
        other => {
            let rgba = other.to_rgba8();
            let (w, h) = rgba.dimensions();
            let mut has_transparency = false;
            let mut luma_sum = 0.0f64;
            let mut opaque_count = 0u64;

            for px in rgba.pixels() {
                let a = px[3];
                if a < 250 {
                    has_transparency = true;
                }
                if a > 128 {
                    let luma = 0.299 * px[0] as f64 + 0.587 * px[1] as f64 + 0.114 * px[2] as f64;
                    luma_sum += luma;
                    opaque_count += 1;
                }
            }

            if !has_transparency {
                return DynamicImage::ImageRgba8(rgba).to_rgb8();
            }

            let mean_luma = if opaque_count > 0 {
                luma_sum / opaque_count as f64
            } else {
                0.0
            };
            let bg: [f32; 3] = if mean_luma > 140.0 {
                [30.0, 30.0, 30.0]
            } else {
                [255.0, 255.0, 255.0]
            };

            let mut out = RgbImage::new(w, h);
            for (x, y, px) in rgba.enumerate_pixels() {
                let a = px[3] as f32 / 255.0;
                let inv = 1.0 - a;
                let r = (px[0] as f32 * a + bg[0] * inv).round().clamp(0.0, 255.0) as u8;
                let g = (px[1] as f32 * a + bg[1] * inv).round().clamp(0.0, 255.0) as u8;
                let b = (px[2] as f32 * a + bg[2] * inv).round().clamp(0.0, 255.0) as u8;
                out.put_pixel(x, y, Rgb([r, g, b]));
            }
            out
        }
    }
}

/// Open an image safely from disk (Unicode/accented Windows paths supported natively) and normalize to RGB.
pub fn load_image_rgb(path: &Path) -> Result<RgbImage> {
    let reader = image::ImageReader::open(path)
        .with_context(|| format!("Não foi possível abrir a imagem: {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("Formato de imagem inválido: {}", path.display()))?;
    let dyn_img = reader
        .decode()
        .with_context(|| format!("Não foi possível decodificar a imagem: {}", path.display()))?;
    Ok(normalize_dynamic_image(dyn_img))
}

/// Upscale small/medium images and replicate border padding so edge text and accents read cleanly.
pub fn prepare_for_ocr(
    rgb: &RgbImage,
    min_long_edge: u32,
    max_long_edge: u32,
    pad: u32,
) -> (RgbImage, f32, u32) {
    let (w, h) = rgb.dimensions();
    let long_edge = w.max(h);
    let mut scale = 1.0f32;

    let resized: RgbImage = if long_edge > 0 && long_edge < min_long_edge {
        scale = (max_long_edge as f32 / long_edge as f32).min(2.0);
        let new_w = ((w as f32 * scale).round() as u32).max(1);
        let new_h = ((h as f32 * scale).round() as u32).max(1);
        image::imageops::resize(rgb, new_w, new_h, FilterType::CatmullRom)
    } else {
        rgb.clone()
    };

    if pad == 0 {
        return (resized, scale, 0);
    }

    let (rw, rh) = resized.dimensions();
    let pw = rw + 2 * pad;
    let ph = rh + 2 * pad;
    let mut padded = RgbImage::new(pw, ph);
    for y in 0..ph {
        let sy = y.saturating_sub(pad).min(rh - 1);
        for x in 0..pw {
            let sx = x.saturating_sub(pad).min(rw - 1);
            padded.put_pixel(x, y, *resized.get_pixel(sx, sy));
        }
    }

    (padded, scale, pad)
}

/// Map a bounding box from padded/scaled OCR space back into original image pixel coordinates.
pub fn map_box_to_original(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    scale: f32,
    pad: u32,
    orig_w: u32,
    orig_h: u32,
) -> BBox {
    let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
    let pf = pad as f32;
    let max_w = orig_w as f32;
    let max_h = orig_h as f32;

    let ox1 = ((x1 - pf) * inv).clamp(0.0, max_w);
    let oy1 = ((y1 - pf) * inv).clamp(0.0, max_h);
    let ox2 = ((x2 - pf) * inv).clamp(0.0, max_w);
    let oy2 = ((y2 - pf) * inv).clamp(0.0, max_h);
    BBox::new(ox1, oy1, ox2, oy2)
}

fn replicate_border(img: &RgbImage, border: u32) -> RgbImage {
    if border == 0 {
        return img.clone();
    }
    let (uw, uh) = img.dimensions();
    if uw == 0 || uh == 0 {
        return img.clone();
    }
    let mut padded = RgbImage::new(uw + 2 * border, uh + 2 * border);
    for y in 0..uh + 2 * border {
        let sy = y.saturating_sub(border).min(uh - 1);
        for x in 0..uw + 2 * border {
            let sx = x.saturating_sub(border).min(uw - 1);
            padded.put_pixel(x, y, *img.get_pixel(sx, sy));
        }
    }
    padded
}

/// Bilinearly warp an oriented quad `[tl, tr, br, bl]` into an upright `(out_w, out_h)` RGB image.
pub fn warp_quad_bilinear(
    src: &RgbImage,
    pts: &[(f32, f32); 4],
    out_w: u32,
    out_h: u32,
) -> RgbImage {
    let (sw, sh) = src.dimensions();
    if sw == 0 || sh == 0 || out_w == 0 || out_h == 0 {
        return RgbImage::new(out_w.max(1), out_h.max(1));
    }
    let [tl, tr, br, bl] = *pts;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    let mut out = RgbImage::new(out_w, out_h);

    for cy in 0..out_h {
        let v = if out_h > 1 {
            cy as f32 / (out_h - 1) as f32
        } else {
            0.0
        };
        let lx = tl.0 + (bl.0 - tl.0) * v;
        let ly = tl.1 + (bl.1 - tl.1) * v;
        let rx = tr.0 + (br.0 - tr.0) * v;
        let ry = tr.1 + (br.1 - tr.1) * v;

        for cx in 0..out_w {
            let u = if out_w > 1 {
                cx as f32 / (out_w - 1) as f32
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

    out
}

/// Extract a zoomed upright horizontal crop around an oriented word quad for 2nd-pass OCR verification.
pub fn extract_zoom_quad_crop(
    orig: &RgbImage,
    quad: &[(f32, f32); 4],
    target_height: u32,
) -> RgbImage {
    let qw = quad_dist(quad[0], quad[1]).max(1.0);
    let qh = quad_dist(quad[0], quad[3]).max(1.0);

    let pad_v = (qh * 0.45).max(8.0);
    let pad_u = (qh * 0.6).max(qw * 0.15).max(12.0);
    let expanded = expand_quad(*quad, pad_u, pad_v);

    let exp_w = quad_dist(expanded[0], expanded[1]).max(1.0);
    let exp_h = quad_dist(expanded[0], expanded[3]).max(1.0);
    let scale = if qh < target_height as f32 {
        (target_height as f32 / qh).min(4.0)
    } else {
        1.0
    };

    let out_w = ((exp_w * scale).round() as u32).max(1);
    let out_h = ((exp_h * scale).round() as u32).max(1);
    let warped = warp_quad_bilinear(orig, &expanded, out_w, out_h);
    replicate_border(&warped, 16)
}

/// Extract a zoomed crop around a suspect word with context padding for 2nd-pass OCR verification.
pub fn extract_zoom_crop(orig: &RgbImage, bbox: &BBox, target_height: u32) -> RgbImage {
    let (orig_w, orig_h) = orig.dimensions();
    let bw = bbox.width().max(1.0);
    let bh = bbox.height().max(1.0);

    let pad_y = (bh * 0.45).round().max(8.0) as u32;
    let pad_x = (bh * 0.6).max(bw * 0.15).round().max(12.0) as u32;

    let cx1 = (bbox.x1.floor().max(0.0) as u32).saturating_sub(pad_x);
    let cy1 = (bbox.y1.floor().max(0.0) as u32).saturating_sub(pad_y);
    let cx2 = ((bbox.x2.ceil().max(0.0) as u32) + pad_x).min(orig_w);
    let cy2 = ((bbox.y2.ceil().max(0.0) as u32) + pad_y).min(orig_h);

    if cx2 <= cx1 || cy2 <= cy1 {
        return orig.clone();
    }

    let crop = orig.view(cx1, cy1, cx2 - cx1, cy2 - cy1).to_image();
    let (cw, ch) = crop.dimensions();
    let upscaled = if ch < target_height {
        let s = (target_height as f32 / ch.max(1) as f32).min(4.0);
        let nw = ((cw as f32 * s).round() as u32).max(1);
        let nh = ((ch as f32 * s).round() as u32).max(1);
        image::imageops::resize(&crop, nw, nh, FilterType::CatmullRom)
    } else {
        crop
    };

    replicate_border(&upscaled, 16)
}
