use std::path::Path;

use anyhow::{Context, Result};
use image::{
    DynamicImage, ImageDecoder, Rgb, RgbImage, imageops::FilterType, metadata::Orientation,
};

use crate::models::{expand_quad, quad_dist};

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

/// Open an image safely from disk (Unicode/accented Windows paths supported natively),
/// apply any EXIF orientation tag, and normalize to opaque RGB.
pub fn load_image_rgb(path: &Path) -> Result<RgbImage> {
    let reader = image::ImageReader::open(path)
        .with_context(|| format!("Não foi possível abrir a imagem: {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("Formato de imagem inválido: {}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("Não foi possível decodificar a imagem: {}", path.display()))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("Não foi possível decodificar a imagem: {}", path.display()))?;
    dyn_img.apply_orientation(orientation);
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

    if long_edge > 0 && long_edge < min_long_edge {
        let scale = (max_long_edge as f32 / long_edge as f32).min(2.0);
        let new_w = ((w as f32 * scale).round() as u32).max(1);
        let new_h = ((h as f32 * scale).round() as u32).max(1);
        let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::CatmullRom);
        if pad == 0 {
            return (resized, scale, 0);
        }
        return (replicate_border(&resized, pad), scale, pad);
    }

    if pad == 0 {
        (rgb.clone(), 1.0, 0)
    } else {
        (replicate_border(rgb, pad), 1.0, pad)
    }
}

fn replicate_border(img: &RgbImage, border: u32) -> RgbImage {
    if border == 0 {
        return img.clone();
    }
    let (uw, uh) = img.dimensions();
    if uw == 0 || uh == 0 {
        return img.clone();
    }
    let pw = uw + 2 * border;
    let ph = uh + 2 * border;
    let mut padded = RgbImage::new(pw, ph);
    let src_raw = img.as_raw();
    let dst_raw = padded.as_mut();
    let b = border as usize;
    let src_stride = uw as usize * 3;
    let dst_stride = pw as usize * 3;

    for y in 0..ph {
        let sy = y.saturating_sub(border).min(uh - 1) as usize;
        let src_row = &src_raw[sy * src_stride..(sy + 1) * src_stride];
        let dst_row = &mut dst_raw[y as usize * dst_stride..(y as usize + 1) * dst_stride];

        // Interior pixels via single slice copy
        dst_row[b * 3..b * 3 + src_stride].copy_from_slice(src_row);

        // Left and right replicated borders
        let left_px = &src_row[0..3];
        for x in 0..b {
            dst_row[x * 3..x * 3 + 3].copy_from_slice(left_px);
        }
        let right_px = &src_row[src_stride - 3..src_stride];
        let right_start = b + uw as usize;
        for x in right_start..pw as usize {
            dst_row[x * 3..x * 3 + 3].copy_from_slice(right_px);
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

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn test_normalize_transparent_light_and_dark_text() {
        // Light opaque pixels + transparency -> composited over dark gray [30, 30, 30]
        let mut light_rgba = RgbaImage::from_pixel(4, 4, Rgba([0, 0, 0, 0]));
        light_rgba.put_pixel(1, 1, Rgba([250, 250, 250, 255]));
        let light_rgb = normalize_dynamic_image(DynamicImage::ImageRgba8(light_rgba));
        assert_eq!(light_rgb.get_pixel(0, 0).0, [30, 30, 30]);
        assert_eq!(light_rgb.get_pixel(1, 1).0, [250, 250, 250]);

        // Dark opaque pixels + transparency -> composited over white [255, 255, 255]
        let mut dark_rgba = RgbaImage::from_pixel(4, 4, Rgba([0, 0, 0, 0]));
        dark_rgba.put_pixel(1, 1, Rgba([15, 15, 15, 255]));
        let dark_rgb = normalize_dynamic_image(DynamicImage::ImageRgba8(dark_rgba));
        assert_eq!(dark_rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(dark_rgb.get_pixel(1, 1).0, [15, 15, 15]);

        // Fully opaque RGBA preserves pixels directly
        let opaque_rgba = RgbaImage::from_pixel(3, 3, Rgba([10, 20, 30, 255]));
        let opaque_rgb = normalize_dynamic_image(DynamicImage::ImageRgba8(opaque_rgba));
        assert_eq!(opaque_rgb.get_pixel(0, 0).0, [10, 20, 30]);
    }

    #[test]
    fn test_prepare_for_ocr_scaling_and_padding() {
        // Small image gets upscaled up to 2x and padded
        let small = RgbImage::from_pixel(400, 200, Rgb([120, 130, 140]));
        let (out_small, scale_s, pad_s) = prepare_for_ocr(&small, 1800, 2240, 32);
        assert!((scale_s - 2.0).abs() < 1e-4);
        assert_eq!(pad_s, 32);
        assert_eq!(out_small.dimensions(), (864, 464));
        assert_eq!(out_small.get_pixel(0, 0).0, [120, 130, 140]);

        // Large image keeps scale 1.0 and only adds border padding
        let large = RgbImage::from_pixel(1900, 1000, Rgb([10, 20, 30]));
        let (out_large, scale_l, pad_l) = prepare_for_ocr(&large, 1800, 2240, 16);
        assert!((scale_l - 1.0).abs() < 1e-4);
        assert_eq!(pad_l, 16);
        assert_eq!(out_large.dimensions(), (1932, 1032));
    }

    #[test]
    fn test_warp_quad_bilinear_and_zoom_crop() {
        let mut src = RgbImage::from_pixel(40, 30, Rgb([255, 255, 255]));
        for y in 10..20 {
            for x in 10..30 {
                src.put_pixel(x, y, Rgb([10, 20, 30]));
            }
        }
        let quad = [(10.0, 10.0), (29.0, 10.0), (29.0, 19.0), (10.0, 19.0)];
        let warped = warp_quad_bilinear(&src, &quad, 20, 10);
        assert_eq!(warped.dimensions(), (20, 10));
        assert_eq!(warped.get_pixel(10, 5).0, [10, 20, 30]);

        let zoom = extract_zoom_quad_crop(&src, &quad, 72);
        assert!(zoom.height() >= 72);
        assert!(zoom.width() > zoom.height());
    }
}
