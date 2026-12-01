use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::OnceLock;

use ab_glyph::{FontRef, PxScale};
use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};
use imageproc::drawing::draw_text_mut;

use antitext::analyzer::{ImageSpellAnalyzer, export_annotated_image};
use antitext::models::resolve_assets_dir;
use antitext::preprocess::normalize_dynamic_image;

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
