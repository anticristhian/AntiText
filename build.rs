use std::path::PathBuf;
use std::process::Command;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    println!("cargo:rerun-if-changed=installer/antitext.rc");
    println!("cargo:rerun-if-changed=assets/icon.ico");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR missing"));
    let res_obj = out_dir.join("antitext_res.o");

    let windres = find_windres().unwrap_or_else(|| PathBuf::from("windres"));
    let status = Command::new(&windres)
        .args([
            "-c",
            "65001",
            "-i",
            "installer/antitext.rc",
            "-o",
            res_obj.to_str().expect("invalid OUT_DIR path"),
        ])
        .status()
        .expect("Falha ao executar windres para compilar installer/antitext.rc");

    assert!(status.success(), "windres falhou ao compilar recursos do Windows");
    println!("cargo:rustc-link-arg-bin=antitext={}", res_obj.display());
}

fn find_windres() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("windres.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let pkg_root = PathBuf::from(local_app)
            .join("Microsoft")
            .join("WinGet")
            .join("Packages");
        if let Ok(entries) = std::fs::read_dir(pkg_root) {
            for entry in entries.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("BrechtSanders.WinLibs"))
                {
                    let cand = entry.path().join("mingw64").join("bin").join("windres.exe");
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}
