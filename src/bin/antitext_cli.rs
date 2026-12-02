use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::Result;

use antitext::analyzer::{ImageSpellAnalyzer, export_annotated_image};
use antitext::models::resolve_assets_dir;
use antitext::spellcheck::SpellLanguage;

fn is_supported_image(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_lowercase().as_str(),
                    "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" | "gif"
                )
            })
}

fn collect_images(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            if recursive {
                collect_images(&p, true, out)?;
            }
        } else if is_supported_image(&p) {
            out.push(p);
        }
    }
    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn print_usage() {
    eprintln!(
        "Uso: antitext_cli [OPCOES] <caminho-da-imagem-ou-pasta>\n\
         Opções:\n  \
           -l, --lang <idioma>   Idioma de verificação: pt (padrão), en, both\n  \
           -r, --recursive       Procurar imagens em subpastas\n  \
           --json                Saída estruturada em JSON\n  \
           --exit-code           Retornar código 2 se houver erros ortográficos\n  \
           --export-dir <pasta>  Salvar imagens marcadas com erros na pasta informada\n  \
           --no-user-dict        Ignorar dicionário personalizado do usuário\n  \
           -h, --help            Exibir esta ajuda"
    );
}

fn build_export_path(
    export_dir: &Path,
    root_dir: Option<&Path>,
    img_path: &Path,
    used: &mut HashSet<PathBuf>,
) -> Result<PathBuf> {
    let subdir = root_dir
        .and_then(|root| img_path.strip_prefix(root).ok())
        .and_then(|rel| rel.parent())
        .filter(|p| !p.as_os_str().is_empty());

    let out_dir = match subdir {
        Some(sub) => {
            let dir = export_dir.join(sub);
            std::fs::create_dir_all(&dir)?;
            dir
        }
        None => export_dir.to_path_buf(),
    };

    let stem = img_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imagem");

    let mut candidate = out_dir.join(format!("{stem}_revisada.png"));
    let mut suffix = 2usize;
    while !used.insert(candidate.clone()) {
        candidate = out_dir.join(format!("{stem}_revisada_{suffix}.png"));
        suffix += 1;
    }
    Ok(candidate)
}

fn main() -> Result<()> {
    let mut language = SpellLanguage::PtBr;
    let mut recursive = false;
    let mut json_output = false;
    let mut exit_code_on_errors = false;
    let mut no_user_dict = false;
    let mut export_dir: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-l" | "--lang" => {
                let Some(val) = args.next() else {
                    eprintln!("Erro: --lang exige um valor (pt, en ou both).");
                    std::process::exit(1);
                };
                let Some(parsed) = SpellLanguage::parse_cli(&val) else {
                    eprintln!("Erro: idioma inválido '{val}'. Use: pt, en ou both.");
                    std::process::exit(1);
                };
                language = parsed;
            }
            "-r" | "--recursive" => recursive = true,
            "--json" => json_output = true,
            "--exit-code" => exit_code_on_errors = true,
            "--no-user-dict" => no_user_dict = true,
            "--export-dir" => {
                let Some(dir) = args.next() else {
                    eprintln!("Erro: --export-dir exige um caminho de pasta.");
                    std::process::exit(1);
                };
                export_dir = Some(PathBuf::from(dir));
            }
            a if a.starts_with('-') => {
                eprintln!("Opção desconhecida: {a}");
                print_usage();
                std::process::exit(1);
            }
            a => {
                if target.is_some() {
                    eprintln!("Argumento inesperado: {a}");
                    print_usage();
                    std::process::exit(1);
                }
                target = Some(PathBuf::from(a));
            }
        }
    }

    let Some(target) = target else {
        print_usage();
        std::process::exit(1);
    };

    if let Some(ref dir) = export_dir {
        std::fs::create_dir_all(dir)?;
    }

    let assets_dir = resolve_assets_dir();
    let user_dict_override = no_user_dict.then(|| {
        std::env::temp_dir().join(format!(
            "antitext_cli_empty_user_dict_{}.txt",
            std::process::id()
        ))
    });
    if let Some(ref p) = user_dict_override {
        let _ = std::fs::remove_file(p);
    }
    let analyzer = ImageSpellAnalyzer::load(&assets_dir, user_dict_override.clone())?;
    analyzer.spellchecker.set_language(language);

    let mut paths = Vec::new();
    let root_dir = if target.is_dir() {
        collect_images(&target, recursive, &mut paths)?;
        paths.sort();
        Some(target.as_path())
    } else {
        paths.push(target.clone());
        None
    };

    if !json_output {
        println!("Total de imagens encontradas: {}", paths.len());
    }

    let mut any_errors = false;
    let mut any_failures = false;
    let mut json_entries = Vec::new();
    let mut used_export_paths = HashSet::new();

    for p in &paths {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("imagem");
        match antitext::preprocess::load_image_rgb(p)
            .and_then(|rgb| analyzer.analyze_rgb(&rgb, |_, _| {}).map(|res| (rgb, res)))
        {
            Ok((rgb, res)) => {
                if !res.errors.is_empty() {
                    any_errors = true;
                    if let Some(ref dir) = export_dir {
                        let out_path =
                            build_export_path(dir, root_dir, p, &mut used_export_paths)?;
                        export_annotated_image(&rgb, &res.errors, &out_path)?;
                    }
                }

                if json_output {
                    let mut errs_json = Vec::new();
                    for err in &res.errors {
                        let sugs_json: Vec<String> =
                            err.suggestions.iter().map(|s| json_escape(s)).collect();
                        errs_json.push(format!(
                            "{{\"index\":{},\"word\":{},\"suggestions\":[{}],\"confidence\":{:.4},\"bbox\":[{:.1},{:.1},{:.1},{:.1}],\"line\":{}}}",
                            err.index,
                            json_escape(&err.word),
                            sugs_json.join(","),
                            err.confidence,
                            err.bbox.x1,
                            err.bbox.y1,
                            err.bbox.x2,
                            err.bbox.y2,
                            json_escape(&err.line_text)
                        ));
                    }
                    json_entries.push(format!(
                        "{{\"path\":{},\"width\":{},\"height\":{},\"lines\":{},\"words_checked\":{},\"elapsed_seconds\":{:.3},\"errors\":[{}]}}",
                        json_escape(&p.to_string_lossy()),
                        res.image_width,
                        res.image_height,
                        res.regions.len(),
                        res.total_words_checked,
                        res.elapsed_seconds,
                        errs_json.join(",")
                    ));
                } else {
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
            }
            Err(e) => {
                any_failures = true;
                if json_output {
                    json_entries.push(format!(
                        "{{\"path\":{},\"error\":{}}}",
                        json_escape(&p.to_string_lossy()),
                        json_escape(&format!("{e:#}"))
                    ));
                } else {
                    eprintln!("\n=== {} === ERRO: {e:?}", name);
                }
            }
        }
    }

    if let Some(ref p) = user_dict_override {
        let _ = std::fs::remove_file(p);
    }

    if json_output {
        println!("[{}]", json_entries.join(","));
    }

    if any_failures {
        std::process::exit(1);
    }

    if exit_code_on_errors && any_errors {
        std::process::exit(2);
    }

    Ok(())
}
