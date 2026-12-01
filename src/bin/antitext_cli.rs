use std::path::PathBuf;

use anyhow::Result;

use antitext::analyzer::ImageSpellAnalyzer;
use antitext::models::resolve_assets_dir;

fn main() -> Result<()> {
    let Some(arg) = std::env::args().nth(1) else {
        eprintln!("Uso: antitext_cli <caminho-da-imagem-ou-pasta>");
        std::process::exit(1);
    };
    let target = PathBuf::from(&arg);

    let assets_dir = resolve_assets_dir();
    let analyzer = ImageSpellAnalyzer::load(&assets_dir, None)?;

    let mut paths = Vec::new();
    if target.is_dir() {
        for entry in std::fs::read_dir(&target)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_file()
                && let Some(ext) = p.extension().and_then(|e| e.to_str())
            {
                let low = ext.to_lowercase();
                if matches!(
                    low.as_str(),
                    "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" | "gif"
                ) {
                    paths.push(p);
                }
            }
        }
        paths.sort();
    } else {
        paths.push(target);
    }

    println!("Total de imagens encontradas: {}", paths.len());
    for p in paths {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("imagem");
        match analyzer.analyze_path(&p, |_, _| {}) {
            Ok(res) => {
                println!(
                    "\n=== {} ({}x{}) | {} linhas | {} palavras | {:.2}s ===",
                    name,
                    res.image_width,
                    res.image_height,
                    res.regions.len(),
                    res.total_words_checked,
                    res.elapsed_seconds
                );
                if res.errors.is_empty() {
                    println!("  [OK] Nenhum erro de ortografia encontrado!");
                } else {
                    println!("  [ERROS: {}]", res.errors.len());
                    for err in &res.errors {
                        println!(
                            "    #{}: {:?} | sug={:?} | conf={:.2} | box=({:.0},{:.0},{:.0},{:.0}) | linha={:?}",
                            err.index,
                            err.word,
                            err.suggestions,
                            err.confidence,
                            err.bbox.x1,
                            err.bbox.y1,
                            err.bbox.x2,
                            err.bbox.y2,
                            err.line_text
                        );
                    }
                }
            }
            Err(e) => {
                eprintln!("\n=== {} === ERRO: {e:?}", name);
            }
        }
    }

    Ok(())
}
