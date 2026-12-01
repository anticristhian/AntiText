use std::path::PathBuf;
use std::process::Command;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    println!("cargo:rerun-if-changed=installer/antitext.rc");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=Cargo.toml");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR missing"));

    let major = std::env::var("CARGO_PKG_VERSION_MAJOR").unwrap_or_else(|_| "1".to_string());
    let minor = std::env::var("CARGO_PKG_VERSION_MINOR").unwrap_or_else(|_| "0".to_string());
    let patch = std::env::var("CARGO_PKG_VERSION_PATCH").unwrap_or_else(|_| "0".to_string());
    let ver_header = out_dir.join("antitext_version.h");
    let header_content = format!(
        "#define ANTITEXT_VER_CSV {major},{minor},{patch},0\n#define ANTITEXT_VER_STR \"{major}.{minor}.{patch}.0\\0\"\n"
    );
    std::fs::write(&ver_header, header_content).expect("Falha ao gerar antitext_version.h");

    let is_msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if is_msvc {
        let res_file = out_dir.join("antitext.res");
        let rc = find_rc_exe().unwrap_or_else(|| PathBuf::from("rc.exe"));
        let status = Command::new(&rc)
            .args([
                "/nologo",
                "/c65001",
                "/I",
                out_dir.to_str().expect("invalid OUT_DIR path"),
                "/fo",
                res_file.to_str().expect("invalid OUT_DIR path"),
                "installer/antitext.rc",
            ])
            .status()
            .expect("Falha ao executar rc.exe para compilar installer/antitext.rc");
        assert!(status.success(), "rc.exe falhou ao compilar recursos do Windows");
        println!("cargo:rustc-link-arg-bin=antitext={}", res_file.display());
    } else {
        let res_obj = out_dir.join("antitext_res.o");
        let windres = find_windres().unwrap_or_else(|| PathBuf::from("windres"));
        let status = Command::new(&windres)
            .args([
                "-I",
                out_dir.to_str().expect("invalid OUT_DIR path"),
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
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("rc.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(pf86) = std::env::var("ProgramFiles(x86)") {
        let kits_bin = PathBuf::from(pf86).join("Windows Kits").join("10").join("bin");
        if let Ok(entries) = std::fs::read_dir(kits_bin) {
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("x64").join("rc.exe"))
                .filter(|p| p.is_file())
                .collect();
            dirs.sort();
            if let Some(latest) = dirs.pop() {
                return Some(latest);
            }
        }
    }
    None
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
