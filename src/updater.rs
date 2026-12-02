use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use directories::BaseDirs;
use serde::{Deserialize, Serialize};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const RELEASES_PAGE_URL: &str = "https://github.com/anticristhian/AntiText/releases";
const LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/anticristhian/AntiText/releases/latest";

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateSettings {
    #[serde(default = "default_true")]
    pub check_on_startup: bool,
    #[serde(default)]
    pub auto_update: bool,
    #[serde(default)]
    pub skipped_version: Option<String>,
}

impl Default for UpdateSettings {
    fn default() -> Self {
        Self {
            check_on_startup: true,
            auto_update: false,
            skipped_version: None,
        }
    }
}

pub fn get_update_settings_path() -> PathBuf {
    if let Some(dirs) = BaseDirs::new() {
        let dir = dirs.config_dir().join("AntiText");
        let _ = std::fs::create_dir_all(&dir);
        return dir.join("update_settings.json");
    }
    PathBuf::from("update_settings.json")
}

impl UpdateSettings {
    pub fn load() -> Self {
        Self::load_from(&get_update_settings_path())
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save(&self) {
        self.save_to(&get_update_settings_path());
    }

    pub fn save_to(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub version: String,
    pub tag_name: String,
    pub html_url: String,
    pub notes: String,
    pub installer_url: Option<String>,
    pub installer_name: Option<String>,
    pub installer_size: Option<u64>,
    pub portable_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

/// Parse `"v1.2.3"`, `"1.2.3"`, or `"1.2.3-rc.1"` into `(major, minor, patch)`.
pub fn parse_semver(version: &str) -> Option<(u32, u32, u32)> {
    let trimmed = version.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor, patch))
}

/// Return `true` when `candidate` is strictly newer than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_semver(current), parse_semver(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

/// Allow only official GitHub HTTPS URLs for downloads and release pages.
pub fn is_trusted_github_url(url: &str) -> bool {
    url.starts_with("https://github.com/anticristhian/AntiText/")
        || url.starts_with("https://objects.githubusercontent.com/")
        || url.starts_with("https://release-assets.githubusercontent.com/")
}

/// Detect whether the running executable is an Inno Setup installation (has `unins000.exe` next to it).
pub fn is_installed_mode() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|dir| dir.join("unins000.exe").is_file()))
        .unwrap_or(false)
}

fn parse_release_json(json_str: &str) -> Result<Option<ReleaseInfo>> {
    let gh: GithubRelease =
        serde_json::from_str(json_str).context("Resposta inválida da API de releases do GitHub")?;
    if gh.draft || gh.prerelease {
        return Ok(None);
    }

    let clean_ver = gh
        .tag_name
        .trim()
        .trim_start_matches(['v', 'V'])
        .to_string();
    if parse_semver(&clean_ver).is_none() {
        return Ok(None);
    }

    let mut installer_url = None;
    let mut installer_name = None;
    let mut installer_size = None;
    let mut portable_url = None;

    for asset in gh.assets {
        let lower = asset.name.to_lowercase();
        if lower.ends_with(".exe")
            && lower.contains("setup")
            && is_trusted_github_url(&asset.browser_download_url)
        {
            installer_url = Some(asset.browser_download_url);
            installer_name = Some(asset.name);
            installer_size = (asset.size > 0).then_some(asset.size);
        } else if lower.ends_with(".zip")
            && lower.contains("portable")
            && is_trusted_github_url(&asset.browser_download_url)
        {
            portable_url = Some(asset.browser_download_url);
        }
    }

    let html_url = if is_trusted_github_url(&gh.html_url) {
        gh.html_url
    } else {
        RELEASES_PAGE_URL.to_string()
    };

    Ok(Some(ReleaseInfo {
        version: clean_ver,
        tag_name: gh.tag_name,
        html_url,
        notes: gh.body.unwrap_or_default().trim().to_string(),
        installer_url,
        installer_name,
        installer_size,
        portable_url,
    }))
}

fn build_http_agent(read_timeout: Duration) -> Result<ureq::Agent> {
    let tls = native_tls::TlsConnector::new()
        .context("Falha ao inicializar TLS nativo para conexões HTTPS")?;
    Ok(ureq::AgentBuilder::new()
        .tls_connector(Arc::new(tls))
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(read_timeout)
        .user_agent(&format!("AntiText/{CURRENT_VERSION}"))
        .build())
}

/// Query GitHub Releases for a newer version than `CURRENT_VERSION`.
pub fn check_for_update() -> Result<Option<ReleaseInfo>> {
    let agent = build_http_agent(Duration::from_secs(15))?;
    let resp = agent
        .get(LATEST_RELEASE_API)
        .set("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| anyhow!("Não foi possível verificar atualizações: {e}"))?;

    let body = resp
        .into_string()
        .context("Falha ao ler resposta do servidor de atualizações")?;
    let Some(info) = parse_release_json(&body)? else {
        return Ok(None);
    };

    if is_newer_version(CURRENT_VERSION, &info.version) {
        Ok(Some(info))
    } else {
        Ok(None)
    }
}

/// Download the Windows installer `.exe` from GitHub Releases into the temp folder,
/// reporting `(downloaded_bytes, total_bytes)` progress.
pub fn download_installer<F>(info: &ReleaseInfo, mut on_progress: F) -> Result<PathBuf>
where
    F: FnMut(u64, Option<u64>),
{
    let Some(url) = info.installer_url.as_deref() else {
        bail!("Esta versão não possui instalador Windows anexado no GitHub.");
    };
    if !is_trusted_github_url(url) {
        bail!("URL de download não confiável bloqueada.");
    }

    let raw_name = info
        .installer_name
        .as_deref()
        .unwrap_or("AntiText-Setup-Update.exe");
    let safe_name: String = raw_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();

    let dest_path = std::env::temp_dir().join(&safe_name);
    let part_path = std::env::temp_dir().join(format!("{safe_name}.part"));

    let agent = build_http_agent(Duration::from_secs(300))?;
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| anyhow!("Falha ao baixar atualização: {e}"))?;

    let total_bytes = resp
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .or(info.installer_size);

    let mut reader = resp.into_reader();
    let mut file = File::create(&part_path)
        .with_context(|| format!("Falha ao criar arquivo temporário {}", part_path.display()))?;

    let mut buf = [0u8; 32 * 1024];
    let mut downloaded = 0u64;
    let mut last_reported = 0u64;
    on_progress(0, total_bytes);

    loop {
        let n = reader
            .read(&mut buf)
            .context("Erro durante o download da atualização")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .context("Erro ao gravar arquivo da atualização")?;
        downloaded += n as u64;
        if downloaded - last_reported >= 64 * 1024 {
            last_reported = downloaded;
            on_progress(downloaded, total_bytes);
        }
    }
    file.flush()?;
    drop(file);
    on_progress(downloaded, total_bytes);

    if downloaded < 100 * 1024 {
        let _ = std::fs::remove_file(&part_path);
        bail!("Arquivo baixado parece incompleto ({downloaded} bytes).");
    }

    let _ = std::fs::remove_file(&dest_path);
    std::fs::rename(&part_path, &dest_path)
        .with_context(|| format!("Falha ao preparar instalador {}", dest_path.display()))?;

    Ok(dest_path)
}

/// Launch the downloaded Inno Setup installer. When `silent` is true, Inno Setup runs
/// with a minimal progress bar, closes AntiText, updates files, and restarts AntiText.
pub fn launch_installer(installer_path: &Path, silent: bool) -> Result<()> {
    let mut cmd = Command::new(installer_path);
    if silent {
        cmd.arg("/SILENT");
    }
    cmd.args(["/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"]);
    cmd.spawn()
        .with_context(|| format!("Falha ao iniciar o instalador {}", installer_path.display()))?;
    Ok(())
}

/// Open an HTTPS URL in the user's default web browser.
pub fn open_url_in_browser(url: &str) {
    if !url.starts_with("https://") {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_comparison() {
        assert_eq!(parse_semver("1.0.1"), Some((1, 0, 1)));
        assert_eq!(parse_semver("v1.2.0"), Some((1, 2, 0)));
        assert_eq!(parse_semver("V2.10.3-beta.1"), Some((2, 10, 3)));
        assert_eq!(parse_semver("invalid"), None);

        assert!(is_newer_version("1.0.1", "1.0.2"));
        assert!(is_newer_version("1.0.1", "v1.1.0"));
        assert!(is_newer_version("1.0.1", "2.0.0"));
        assert!(!is_newer_version("1.0.1", "1.0.1"));
        assert!(!is_newer_version("1.1.0", "1.0.9"));
    }

    #[test]
    fn test_trusted_urls_and_release_parsing() {
        assert!(is_trusted_github_url(
            "https://github.com/anticristhian/AntiText/releases/download/v1.1.0/AntiText-Setup-1.1.0.exe"
        ));
        assert!(!is_trusted_github_url("https://evil.example.com/setup.exe"));
        assert!(!is_trusted_github_url("http://github.com/anticristhian/AntiText/releases"));

        let sample = r#"{
            "tag_name": "v1.1.0",
            "html_url": "https://github.com/anticristhian/AntiText/releases/tag/v1.1.0",
            "body": "Suporte ao Inglês e melhorias.",
            "draft": false,
            "prerelease": false,
            "assets": [
                {
                    "name": "AntiText-Setup-1.1.0.exe",
                    "browser_download_url": "https://github.com/anticristhian/AntiText/releases/download/v1.1.0/AntiText-Setup-1.1.0.exe",
                    "size": 52428800
                },
                {
                    "name": "AntiText-1.1.0-Windows-x64-Portable.zip",
                    "browser_download_url": "https://github.com/anticristhian/AntiText/releases/download/v1.1.0/AntiText-1.1.0-Windows-x64-Portable.zip",
                    "size": 50000000
                }
            ]
        }"#;

        let info = parse_release_json(sample).unwrap().expect("should parse");
        assert_eq!(info.version, "1.1.0");
        assert_eq!(info.installer_name.as_deref(), Some("AntiText-Setup-1.1.0.exe"));
        assert!(info.installer_url.is_some());
        assert!(info.portable_url.is_some());
        assert_eq!(info.installer_size, Some(52_428_800));
    }

    #[test]
    fn test_update_settings_roundtrip() {
        let tmp = std::env::temp_dir().join("antitext_test_update_settings.json");
        let _ = std::fs::remove_file(&tmp);

        let s = UpdateSettings {
            check_on_startup: true,
            auto_update: true,
            skipped_version: Some("1.0.2".to_string()),
        };
        s.save_to(&tmp);
        let loaded = UpdateSettings::load_from(&tmp);
        assert_eq!(loaded, s);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_http_agent_has_tls_configured() {
        let agent = build_http_agent(Duration::from_secs(2))
            .expect("native-tls agent should initialize");
        // Calling an unroutable HTTPS localhost port must fail with a transport/connection error,
        // NOT with "no TLS backend is configured".
        let err = agent
            .get("https://127.0.0.1:1/")
            .call()
            .expect_err("port 1 should not answer");
        let msg = err.to_string();
        assert!(
            !msg.contains("no TLS backend"),
            "TLS backend should be configured, got: {msg}"
        );
    }
}
