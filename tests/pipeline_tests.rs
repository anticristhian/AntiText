use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::OnceLock;

use ab_glyph::{FontRef, PxScale};
use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};
use imageproc::drawing::draw_text_mut;

use antitext::analyzer::{ImageSpellAnalyzer, export_annotated_image};
use antitext::models::resolve_assets_dir;
use antitext::preprocess::normalize_dynamic_image;
use antitext::spellcheck::SpellLanguage;

fn shared_analyzer() -> &'static ImageSpellAnalyzer {
    static ANALYZER: OnceLock<ImageSpellAnalyzer> = OnceLock::new();
    ANALYZER.get_or_init(|| {
        let tmp_dict = std::env::temp_dir().join("antitext_rust_test_user_dict.txt");
        let _ = std::fs::remove_file(&tmp_dict);
        ImageSpellAnalyzer::load(&resolve_assets_dir(), Some(tmp_dict))
            .expect("Failed to load ImageSpellAnalyzer")
    })
}

fn load_font(bold: bool) -> FontRef<'static> {
    let bytes: &'static [u8] = if bold {
        static BOLD: OnceLock<Vec<u8>> = OnceLock::new();
        BOLD.get_or_init(|| {
            std::fs::read(r"C:\Windows\Fonts\arialbd.ttf").expect("arialbd.ttf missing")
        })
    } else {
        static REG: OnceLock<Vec<u8>> = OnceLock::new();
        REG.get_or_init(|| {
            std::fs::read(r"C:\Windows\Fonts\arial.ttf").expect("arial.ttf missing")
        })
    };
    FontRef::try_from_slice(bytes).expect("Invalid font")
}

fn render_rgb_poster(lines: &[(&str, f32, bool)], width: u32, height: u32) -> RgbImage {
    let mut img = RgbImage::from_pixel(width, height, Rgb([255, 255, 255]));
    let mut y = 45i32;
    for &(text, size, bold) in lines {
        let font = load_font(bold);
        draw_text_mut(&mut img, Rgb([20, 20, 20]), 55, y, PxScale::from(size), &font, text);
        y += (size * 1.65) as i32;
    }
    img
}

#[test]
fn test_01_clean_portuguese_poster_zero_errors() {
    let img = render_rgb_poster(
        &[
            ("PROMOÇÃO IMPERDÍVEL", 52.0, true),
            ("Atenção: condições válidas até amanhã!", 34.0, false),
            ("Endereço: Avenida Paulista, 1000 — São Paulo", 32.0, false),
            ("Entrega grátis para todo o Brasil", 34.0, false),
        ],
        1200,
        520,
    );
    let res = shared_analyzer()
        .analyze_rgb(&img, |_, _| {})
        .expect("analyze failed");
    assert!(!res.regions.is_empty(), "Expected OCR to detect lines");
    assert!(res.total_words_checked > 10);
    assert!(
        res.errors.is_empty(),
        "Unexpected false positives on clean poster: {:?}\nExtracted:\n{}",
        res.errors,
        res.extracted_text
    );
}

#[test]
fn test_02_poster_with_spelling_and_accent_errors() {
    let img = render_rgb_poster(
        &[
            ("PROMOCAO IMPERDIVEL", 52.0, true),
            ("Voce nao pode perder esta exceçao!", 34.0, false),
            ("Produto impresindivel e disponivel hoje", 34.0, false),
        ],
        1200,
        420,
    );
    let res = shared_analyzer()
        .analyze_rgb(&img, |_, _| {})
        .expect("analyze failed");

    let mut found = HashMap::new();
    for err in &res.errors {
        found.insert(err.word.to_lowercase(), err);
    }

    let expected = [
        ("promocao", "promoção"),
        ("imperdivel", "imperdível"),
        ("voce", "você"),
        ("nao", "não"),
        ("exceçao", "exceção"),
        ("impresindivel", "imprescindível"),
        ("disponivel", "disponível"),
    ];

    for (bad, good) in expected {
        let err = found.get(bad).unwrap_or_else(|| {
            panic!(
                "Expected '{bad}' to be flagged. Got: {:?}\nExtracted:\n{}",
                found.keys().collect::<Vec<_>>(),
                res.extracted_text
            )
        });
        assert!(
            err.suggestions.iter().any(|s| s.to_lowercase() == good),
            "Expected '{good}' in suggestions for '{bad}', got {:?}",
            err.suggestions
        );
        assert!(err.bbox.width() > 5.0);
        assert!(err.bbox.height() > 5.0);
        assert!(err.bbox.x1 >= 0.0 && err.bbox.x2 <= res.image_width as f32);
    }
}

#[test]
fn test_03_marketing_artwork_zero_false_positives() {
    let img = render_rgb_poster(
        &[
            ("Pague com PIX • R$ 49,90 • 50% OFF", 36.0, true),
            ("WhatsApp: (11) 99999-9999", 34.0, false),
            ("@loja.oficial | www.minhaloja.com.br", 32.0, false),
            ("contato@minhaloja.com.br", 32.0, false),
        ],
        1200,
        460,
    );
    let res = shared_analyzer()
        .analyze_rgb(&img, |_, _| {})
        .expect("analyze failed");
    assert!(!res.regions.is_empty());
    assert!(
        res.errors.is_empty(),
        "Unexpected false positives in marketing artwork: {:?}\nExtracted:\n{}",
        res.errors,
        res.extracted_text
    );
}

#[test]
fn test_04_transparent_png_white_text() {
    let mut rgba = RgbaImage::from_pixel(1000, 200, Rgba([0, 0, 0, 0]));
    let font = load_font(true);
    draw_text_mut(
        &mut rgba,
        Rgba([255, 255, 255, 255]),
        50,
        60,
        PxScale::from(46.0),
        &font,
        "Atenção: Promoçao especial",
    );
    let rgb = normalize_dynamic_image(DynamicImage::ImageRgba8(rgba));
    let res = shared_analyzer()
        .analyze_rgb(&rgb, |_, _| {})
        .expect("analyze failed");
    assert!(!res.regions.is_empty(), "Transparent white text was not read");
    let found: HashSet<String> = res.errors.iter().map(|e| e.word.to_lowercase()).collect();
    assert!(
        found.contains("promoçao"),
        "Expected 'promoçao', got {:?}\nExtracted:\n{}",
        found,
        res.extracted_text
    );
    assert!(!found.contains("atenção"));
}

#[test]
fn test_05_accented_filename_and_export() {
    let img = render_rgb_poster(&[("Promocao valida ate hoje", 42.0, true)], 900, 180);
    let tmp = std::env::temp_dir().join("antitext_teste_promoção_ação.png");
    img.save(&tmp).expect("save temp image");

    let res = shared_analyzer()
        .analyze_path(&tmp, |_, _| {})
        .expect("analyze accented path failed");
    assert!(!res.regions.is_empty());
    assert!(!res.errors.is_empty());

    let out_path: PathBuf = std::env::temp_dir().join("antitext_teste_marcada.png");
    export_annotated_image(&img, &res.errors, &out_path).expect("export annotated failed");
    assert!(out_path.exists());
    assert!(std::fs::metadata(&out_path).unwrap().len() > 1000);

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&out_path);
}

fn paste_non_white(canvas: &mut RgbImage, tile: &RgbImage, ox: u32, oy: u32) {
    let (cw, ch) = canvas.dimensions();
    for (x, y, px) in tile.enumerate_pixels() {
        if px[0] < 250 || px[1] < 250 || px[2] < 250 {
            let tx = ox + x;
            let ty = oy + y;
            if tx < cw && ty < ch {
                canvas.put_pixel(tx, ty, *px);
            }
        }
    }
}

fn render_rotated_line(text: &str, font_size: f32, bold: bool, angle_deg: f32) -> RgbImage {
    let font = load_font(bold);
    let tile_w = ((text.chars().count() as f32 * font_size * 0.65) + 120.0).ceil() as u32;
    let tile_h = (font_size * 2.2 + 60.0).ceil() as u32;
    let mut tile = RgbImage::from_pixel(tile_w, tile_h, Rgb([255, 255, 255]));
    draw_text_mut(
        &mut tile,
        Rgb([20, 20, 20]),
        50,
        (tile_h as i32 - font_size as i32) / 2,
        PxScale::from(font_size),
        &font,
        text,
    );
    imageproc::geometric_transformations::rotate_about_center_no_crop(
        &tile,
        angle_deg.to_radians(),
        imageproc::geometric_transformations::Interpolation::Bilinear,
        imageproc::geometric_transformations::Border::Constant(Rgb([255, 255, 255])),
    )
}

#[test]
fn test_06_vertical_text_both_directions() {
    let mut canvas = RgbImage::from_pixel(1100, 900, Rgb([255, 255, 255]));
    let font = load_font(true);
    draw_text_mut(
        &mut canvas,
        Rgb([20, 20, 20]),
        380,
        40,
        PxScale::from(44.0),
        &font,
        "1100 mm",
    );

    // 90° CCW (bottom-to-top vertical)
    let v_ccw_mm = image::imageops::rotate270(&render_rgb_poster(&[("900 mm", 44.0, true)], 320, 140));
    paste_non_white(&mut canvas, &v_ccw_mm, 880, 300);

    let v_ccw_phrase = image::imageops::rotate270(&render_rgb_poster(
        &[("Atenção: entrega grátis", 38.0, false)],
        560,
        140,
    ));
    paste_non_white(&mut canvas, &v_ccw_phrase, 120, 180);

    // 90° CW (top-to-bottom vertical)
    let v_cw_phrase = image::imageops::rotate90(&render_rgb_poster(
        &[("Condições válidas hoje", 38.0, false)],
        560,
        140,
    ));
    paste_non_white(&mut canvas, &v_cw_phrase, 460, 180);

    let res = shared_analyzer()
        .analyze_rgb(&canvas, |_, _| {})
        .expect("analyze failed");

    let lower = res.extracted_text.to_lowercase();
    assert!(
        lower.contains("900"),
        "Expected '900 mm' to be read cleanly, got:\n{}",
        res.extracted_text
    );
    assert!(
        !lower.contains("ww") && !lower.contains("006"),
        "Did not expect upside-down misread of '900 mm', got:\n{}",
        res.extracted_text
    );
    assert!(
        lower.contains("entrega") && lower.contains("condições"),
        "Expected both vertical phrases to be extracted, got:\n{}",
        res.extracted_text
    );
    assert!(
        res.errors.is_empty(),
        "Expected 0 spelling errors on clean vertical text, got {:?}\nExtracted:\n{}",
        res.errors,
        res.extracted_text
    );
}

#[test]
fn test_07_vertical_text_with_spelling_errors() {
    let mut canvas = RgbImage::from_pixel(900, 820, Rgb([255, 255, 255]));

    // 90° CCW
    let v_ccw = image::imageops::rotate270(&render_rgb_poster(
        &[("Promocao imperdivel", 42.0, true)],
        620,
        140,
    ));
    paste_non_white(&mut canvas, &v_ccw, 120, 100);

    // 90° CW
    let v_cw = image::imageops::rotate90(&render_rgb_poster(
        &[("Exceçao disponivel", 42.0, true)],
        620,
        140,
    ));
    paste_non_white(&mut canvas, &v_cw, 480, 100);

    let res = shared_analyzer()
        .analyze_rgb(&canvas, |_, _| {})
        .expect("analyze failed");

    let found: HashMap<String, _> = res
        .errors
        .iter()
        .map(|e| (e.word.to_lowercase(), e))
        .collect();

    for (bad, good) in [
        ("promocao", "promoção"),
        ("imperdivel", "imperdível"),
        ("exceçao", "exceção"),
        ("disponivel", "disponível"),
    ] {
        let err = found.get(bad).unwrap_or_else(|| {
            panic!(
                "Expected vertical typo '{bad}' to be flagged. Got {:?}\nExtracted:\n{}",
                found.keys().collect::<Vec<_>>(),
                res.extracted_text
            )
        });
        assert!(
            err.suggestions.iter().any(|s| s.to_lowercase() == good),
            "Expected '{good}' in suggestions for '{bad}', got {:?}",
            err.suggestions
        );
        assert!(err.bbox.width() > 5.0 && err.bbox.height() > 5.0);
    }
}

#[test]
fn test_08_diagonal_and_upside_down_text() {
    let mut canvas = RgbImage::from_pixel(1400, 1100, Rgb([255, 255, 255]));

    let diag_err = render_rotated_line("PROMOCAO ESPECIAL", 40.0, true, 35.0);
    paste_non_white(&mut canvas, &diag_err, 60, 40);

    let diag_clean1 = render_rotated_line("Condições válidas", 38.0, false, -35.0);
    paste_non_white(&mut canvas, &diag_clean1, 680, 40);

    let diag_clean2 = render_rotated_line("Entrega grátis", 38.0, false, 45.0);
    paste_non_white(&mut canvas, &diag_clean2, 80, 540);

    let upside_down = image::imageops::rotate180(&render_rgb_poster(
        &[("Voce nao pode perder", 40.0, false)],
        640,
        140,
    ));
    paste_non_white(&mut canvas, &upside_down, 650, 720);

    let res = shared_analyzer()
        .analyze_rgb(&canvas, |_, _| {})
        .expect("analyze failed");

    let found: HashMap<String, _> = res
        .errors
        .iter()
        .map(|e| (e.word.to_lowercase(), e))
        .collect();

    for (bad, good) in [
        ("promocao", "promoção"),
        ("voce", "você"),
        ("nao", "não"),
    ] {
        let err = found.get(bad).unwrap_or_else(|| {
            panic!(
                "Expected '{bad}' to be flagged. Got {:?}\nExtracted:\n{}",
                found.keys().collect::<Vec<_>>(),
                res.extracted_text
            )
        });
        assert!(
            err.suggestions.iter().any(|s| s.to_lowercase() == good),
            "Expected '{good}' in suggestions for '{bad}', got {:?}",
            err.suggestions
        );
    }

    for clean_word in ["especial", "condições", "válidas", "entrega", "grátis"] {
        assert!(
            !found.contains_key(clean_word),
            "Unexpected false positive for clean rotated word '{clean_word}': {:?}",
            found.keys().collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_09_english_and_bilingual_posters() {
    let tmp_dict = std::env::temp_dir().join("antitext_rust_test_en_user_dict.txt");
    let _ = std::fs::remove_file(&tmp_dict);
    let analyzer = ImageSpellAnalyzer::load(&resolve_assets_dir(), Some(tmp_dict))
        .expect("Failed to load analyzer");

    // 1) Clean English poster in EN-US mode -> 0 errors
    analyzer.spellchecker.set_language(SpellLanguage::EnUs);
    let clean_en = render_rgb_poster(
        &[
            ("SPECIAL OFFER AVAILABLE TODAY", 46.0, true),
            ("Free delivery across the country until tomorrow!", 34.0, false),
            ("Open daily from 9 am to 6 pm", 34.0, false),
        ],
        1200,
        420,
    );
    let res_clean = analyzer
        .analyze_rgb(&clean_en, |_, _| {})
        .expect("analyze clean EN failed");
    assert!(!res_clean.regions.is_empty());
    assert!(
        res_clean.errors.is_empty(),
        "Unexpected false positives on clean English poster: {:?}\nExtracted:\n{}",
        res_clean.errors,
        res_clean.extracted_text
    );

    // 2) English poster with spelling errors in EN-US mode
    let typo_en = render_rgb_poster(
        &[
            ("SPECIAL OFFER AVAILBLE TODAY", 46.0, true),
            ("You will recieve a seperate confirmation", 34.0, false),
        ],
        1200,
        320,
    );
    let res_typo = analyzer
        .analyze_rgb(&typo_en, |_, _| {})
        .expect("analyze typo EN failed");
    let found_en: HashMap<String, _> = res_typo
        .errors
        .iter()
        .map(|e| (e.word.to_lowercase(), e))
        .collect();
    for (bad, good) in [
        ("availble", "available"),
        ("recieve", "receive"),
        ("seperate", "separate"),
    ] {
        let err = found_en.get(bad).unwrap_or_else(|| {
            panic!(
                "Expected EN typo '{bad}' to be flagged. Got {:?}\nExtracted:\n{}",
                found_en.keys().collect::<Vec<_>>(),
                res_typo.extracted_text
            )
        });
        assert!(
            err.suggestions.iter().any(|s| s.to_lowercase() == good),
            "Expected '{good}' in suggestions for '{bad}', got {:?}",
            err.suggestions
        );
    }

    // 3) Bilingual poster in Both (PT-BR + EN-US) mode
    analyzer.spellchecker.set_language(SpellLanguage::Both);
    let bilingual = render_rgb_poster(
        &[
            ("Entrega grátis e free delivery today", 36.0, false),
            ("Promocao especial: you will recieve a gift", 36.0, false),
        ],
        1200,
        320,
    );
    let res_bi = analyzer
        .analyze_rgb(&bilingual, |_, _| {})
        .expect("analyze bilingual failed");
    let found_bi: HashMap<String, _> = res_bi
        .errors
        .iter()
        .map(|e| (e.word.to_lowercase(), e))
        .collect();
    for (bad, good) in [("promocao", "promoção"), ("recieve", "receive")] {
        let err = found_bi.get(bad).unwrap_or_else(|| {
            panic!(
                "Expected bilingual typo '{bad}' to be flagged. Got {:?}\nExtracted:\n{}",
                found_bi.keys().collect::<Vec<_>>(),
                res_bi.extracted_text
            )
        });
        assert!(
            err.suggestions.iter().any(|s| s.to_lowercase() == good),
            "Expected '{good}' in suggestions for '{bad}', got {:?}",
            err.suggestions
        );
    }
    for clean in ["entrega", "grátis", "free", "delivery", "today", "especial", "gift"] {
        assert!(
            !found_bi.contains_key(clean),
            "Unexpected false positive for '{clean}' in bilingual mode: {:?}",
            found_bi.keys().collect::<Vec<_>>()
        );
    }
}
