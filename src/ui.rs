use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText,
    Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use image::{DynamicImage, RgbImage, RgbaImage, imageops::FilterType};

use crate::analyzer::{ImageSpellAnalyzer, export_annotated_image, render_annotated_image};
use crate::models::{
    AnalysisResult, BBox, expand_quad, point_in_quad, quad_dist, quad_is_tilted, resolve_assets_dir,
};
use crate::preprocess::{load_image_rgb, normalize_dynamic_image};
use crate::spellcheck::SpellLanguage;
use crate::updater::{self, ReleaseInfo, UpdateSettings};

const SUPPORTED_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"];
const MAX_DISPLAY_TEXTURE_DIM: u32 = 4096;

#[derive(Clone)]
enum PendingSource {
    Path(PathBuf),
    AlreadyLoaded,
}

enum WorkerEvent {
    WarmupDone(Result<Arc<ImageSpellAnalyzer>, String>),
    Progress { job_id: u64, pct: f32, msg: String },
    AnalysisDone { job_id: u64, result: Result<AnalysisResult, String> },
    ExportDone { is_clipboard: bool, result: Result<String, String> },
    UpdateCheckDone { manual: bool, result: Result<Option<ReleaseInfo>, String> },
    UpdateDownloadProgress { downloaded: u64, total: Option<u64> },
    UpdateDownloadDone { result: Result<PathBuf, String>, silent: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Errors,
    ExtractedText,
}

pub struct AntiTextApp {
    analyzer: Option<Arc<ImageSpellAnalyzer>>,
    warmup_error: Option<String>,
    rx: Receiver<WorkerEvent>,
    tx: mpsc::Sender<WorkerEvent>,

    current_rgb: Option<RgbImage>,
    current_path: Option<PathBuf>,
    current_label: String,
    image_size: Vec2,
    texture: Option<TextureHandle>,

    image_queue: Vec<PathBuf>,
    queue_index: usize,

    result: Option<AnalysisResult>,
    analyzing: bool,
    exporting: bool,
    progress_pct: f32,
    progress_msg: String,
    status_footer: String,
    job_counter: u64,
    active_job_id: Arc<AtomicU64>,
    pending_after_warmup: Option<PendingSource>,

    // Viewer pan/zoom state
    zoom: f32,
    pan: Vec2,
    fit_requested: bool,
    selected_error: Option<usize>,
    scroll_to_error: Option<usize>,
    show_all_regions: bool,

    // Right panel & dictionary modal
    language: SpellLanguage,
    active_tab: RightTab,
    copied_chip: Option<(usize, String, Instant)>,
    copied_all_until: Option<Instant>,
    copied_report_until: Option<Instant>,
    copied_marked_until: Option<Instant>,
    dict_modal_open: bool,
    dict_input: String,
    dict_changed: bool,
    dict_words_cache: Vec<String>,

    // Auto-updater state
    update_settings: UpdateSettings,
    is_installed: bool,
    update_checking: bool,
    update_downloading: bool,
    update_download_progress: Option<(u64, Option<u64>)>,
    update_available: Option<ReleaseInfo>,
    update_banner_dismissed: bool,
    update_status_msg: Option<String>,
    update_modal_open: bool,
}

impl AntiTextApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_image: Option<PathBuf>) -> Self {
        let mut visuals = egui::Visuals::light();
        visuals.panel_fill = Color32::from_rgb(244, 246, 250);
        visuals.window_fill = Color32::WHITE;
        visuals.widgets.inactive.corner_radius = CornerRadius::same(7);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(7);
        visuals.widgets.active.corner_radius = CornerRadius::same(7);
        cc.egui_ctx.set_visuals(visuals);

        let (tx, rx) = mpsc::channel();
        let tx_warm = tx.clone();
        let ctx_warm = cc.egui_ctx.clone();
        std::thread::spawn(move || {
            let assets = resolve_assets_dir();
            let res = ImageSpellAnalyzer::load(&assets, None)
                .map(Arc::new)
                .map_err(|e| format!("{e:#}"));
            let _ = tx_warm.send(WorkerEvent::WarmupDone(res));
            ctx_warm.request_repaint();
        });

        let (image_queue, pending_after_warmup) = match initial_image {
            Some(p) => (vec![p.clone()], Some(PendingSource::Path(p))),
            None => (Vec::new(), None),
        };

        let update_settings = UpdateSettings::load();
        let is_installed = updater::is_installed_mode();
        let update_checking = update_settings.check_on_startup;
        if update_checking {
            let tx_upd = tx.clone();
            let ctx_upd = cc.egui_ctx.clone();
            std::thread::spawn(move || {
                let result = updater::check_for_update().map_err(|e| format!("{e:#}"));
                let _ = tx_upd.send(WorkerEvent::UpdateCheckDone {
                    manual: false,
                    result,
                });
                ctx_upd.request_repaint();
            });
        }

        Self {
            analyzer: None,
            warmup_error: None,
            rx,
            tx,
            current_rgb: None,
            current_path: None,
            current_label: String::new(),
            image_size: Vec2::ZERO,
            texture: None,
            image_queue,
            queue_index: 0,
            result: None,
            analyzing: false,
            exporting: false,
            progress_pct: 0.0,
            progress_msg: String::new(),
            status_footer: "Carregando motor de alta precisão e dicionários PT-BR / EN-US...".to_string(),
            job_counter: 0,
            active_job_id: Arc::new(AtomicU64::new(0)),
            pending_after_warmup,
            zoom: 1.0,
            pan: Vec2::ZERO,
            fit_requested: true,
            selected_error: None,
            scroll_to_error: None,
            show_all_regions: false,
            language: SpellLanguage::PtBr,
            active_tab: RightTab::Errors,
            copied_chip: None,
            copied_all_until: None,
            copied_report_until: None,
            copied_marked_until: None,
            dict_modal_open: false,
            dict_input: String::new(),
            dict_changed: false,
            dict_words_cache: Vec::new(),
            update_settings,
            is_installed,
            update_checking,
            update_downloading: false,
            update_download_progress: None,
            update_available: None,
            update_banner_dismissed: false,
            update_status_msg: None,
            update_modal_open: false,
        }
    }

    fn clear_expired_timers(&mut self, now: Instant) {
        if self.copied_chip.as_ref().is_some_and(|(_, _, until)| now >= *until) {
            self.copied_chip = None;
        }
        if self.copied_all_until.is_some_and(|until| now >= until) {
            self.copied_all_until = None;
        }
        if self.copied_report_until.is_some_and(|until| now >= until) {
            self.copied_report_until = None;
        }
        if self.copied_marked_until.is_some_and(|until| now >= until) {
            self.copied_marked_until = None;
        }
    }

    fn refresh_dict_cache(&mut self) {
        if let Some(analyzer) = &self.analyzer {
            self.dict_words_cache = analyzer.spellchecker.get_user_words();
        } else {
            self.dict_words_cache.clear();
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                WorkerEvent::WarmupDone(res) => match res {
                    Ok(analyzer) => {
                        analyzer.spellchecker.set_language(self.language);
                        self.analyzer = Some(analyzer);
                        self.refresh_dict_cache();
                        self.status_footer =
                            "Motor de alta precisão e dicionários PT-BR / EN-US prontos.".to_string();
                        if let Some(pending) = self.pending_after_warmup.take() {
                            match pending {
                                PendingSource::Path(p) => self.load_and_analyze_path(ctx, p),
                                PendingSource::AlreadyLoaded => self.start_analysis(ctx),
                            }
                        }
                    }
                    Err(err) => {
                        self.warmup_error = Some(err.clone());
                        self.status_footer = format!("Erro ao inicializar: {err}");
                    }
                },
                WorkerEvent::Progress { job_id, pct, msg } => {
                    if job_id == self.job_counter {
                        self.progress_pct = pct;
                        self.progress_msg = msg;
                    }
                }
                WorkerEvent::AnalysisDone { job_id, result } => {
                    if job_id == self.job_counter {
                        self.analyzing = false;
                        match result {
                            Ok(res) => {
                                self.status_footer = format!(
                                    "Concluído em {:.2}s • {} palavras verificadas",
                                    res.elapsed_seconds, res.total_words_checked
                                );
                                self.result = Some(res);
                                self.selected_error = None;
                            }
                            Err(err) => {
                                self.status_footer = format!("Erro na análise: {err}");
                            }
                        }
                    }
                }
                WorkerEvent::ExportDone {
                    is_clipboard,
                    result,
                } => {
                    self.exporting = false;
                    match result {
                        Ok(msg) => {
                            self.status_footer = msg;
                            if is_clipboard {
                                self.copied_marked_until =
                                    Some(Instant::now() + Duration::from_millis(1400));
                            }
                        }
                        Err(err) => {
                            self.status_footer = err;
                        }
                    }
                }
                WorkerEvent::UpdateCheckDone { manual, result } => {
                    self.update_checking = false;
                    match result {
                        Ok(Some(info)) => {
                            let is_skipped = !manual
                                && self.update_settings.skipped_version.as_deref()
                                    == Some(info.version.as_str());
                            let auto_install = !manual
                                && !is_skipped
                                && self.update_settings.auto_update
                                && self.is_installed
                                && info.installer_url.is_some();

                            self.update_status_msg = Some(format!(
                                "Nova versão disponível: v{} (atual: v{}).",
                                info.version,
                                updater::CURRENT_VERSION
                            ));
                            self.update_available = Some(info.clone());
                            self.update_banner_dismissed = is_skipped;

                            if auto_install {
                                self.start_update_download(ctx, info, true);
                            }
                        }
                        Ok(None) => {
                            self.update_available = None;
                            if manual {
                                self.update_status_msg = Some(format!(
                                    "Você já está na versão mais recente (v{}).",
                                    updater::CURRENT_VERSION
                                ));
                            }
                        }
                        Err(err) => {
                            if manual {
                                self.update_status_msg = Some(err);
                            }
                        }
                    }
                }
                WorkerEvent::UpdateDownloadProgress { downloaded, total } => {
                    self.update_download_progress = Some((downloaded, total));
                }
                WorkerEvent::UpdateDownloadDone { result, silent } => {
                    self.update_downloading = false;
                    self.update_download_progress = None;
                    match result {
                        Ok(installer_path) => match updater::launch_installer(&installer_path, silent)
                        {
                            Ok(()) => {
                                self.status_footer =
                                    "Iniciando instalador da atualização...".to_string();
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                            Err(e) => {
                                let msg = format!("Erro ao iniciar instalador: {e:#}");
                                self.update_status_msg = Some(msg.clone());
                                self.status_footer = msg;
                            }
                        },
                        Err(err) => {
                            self.update_status_msg = Some(err.clone());
                            self.status_footer = err;
                        }
                    }
                }
            }
        }
    }

    fn start_update_check(&mut self, ctx: &egui::Context, manual: bool) {
        if self.update_checking || self.update_downloading {
            return;
        }
        self.update_checking = true;
        if manual {
            self.update_status_msg = Some("Verificando atualizações no GitHub...".to_string());
        }
        let tx = self.tx.clone();
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let result = updater::check_for_update().map_err(|e| format!("{e:#}"));
            let _ = tx.send(WorkerEvent::UpdateCheckDone { manual, result });
            ctx_bg.request_repaint();
        });
    }

    fn start_update_download(&mut self, ctx: &egui::Context, info: ReleaseInfo, silent: bool) {
        if self.update_downloading {
            return;
        }
        self.update_downloading = true;
        self.update_banner_dismissed = false;
        self.update_download_progress = Some((0, info.installer_size));
        self.update_status_msg = Some(format!("Baixando atualização v{}...", info.version));
        self.status_footer = format!("Baixando atualização v{}...", info.version);

        let tx = self.tx.clone();
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let result = updater::download_installer(&info, |downloaded, total| {
                let _ = tx.send(WorkerEvent::UpdateDownloadProgress { downloaded, total });
                ctx_bg.request_repaint();
            })
            .map_err(|e| format!("{e:#}"));
            let _ = tx.send(WorkerEvent::UpdateDownloadDone { result, silent });
            ctx_bg.request_repaint();
        });
    }

    fn open_images(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        self.image_queue = paths;
        self.queue_index = 0;
        let first = self.image_queue[0].clone();
        self.load_and_analyze_path(ctx, first);
    }

    fn step_queue(&mut self, ctx: &egui::Context, delta: isize) {
        if self.image_queue.len() <= 1 {
            return;
        }
        let len = self.image_queue.len() as isize;
        let next = (self.queue_index as isize + delta).rem_euclid(len) as usize;
        self.queue_index = next;
        let path = self.image_queue[next].clone();
        self.load_and_analyze_path(ctx, path);
    }

    fn open_image_dialog(&mut self, ctx: &egui::Context) {
        if let Some(paths) = rfd::FileDialog::new()
            .add_filter("Imagens", SUPPORTED_EXTS)
            .pick_files()
        {
            self.open_images(ctx, paths);
        }
    }

    fn paste_from_clipboard(&mut self, ctx: &egui::Context) {
        let Ok(mut cb) = arboard::Clipboard::new() else {
            self.status_footer = "Não foi possível acessar a área de transferência.".to_string();
            return;
        };

        if let Ok(img) = cb.get_image()
            && let Some(rgba) =
                RgbaImage::from_raw(img.width as u32, img.height as u32, img.bytes.into_owned())
        {
            let rgb = normalize_dynamic_image(DynamicImage::ImageRgba8(rgba));
            self.image_queue.clear();
            self.queue_index = 0;
            self.load_and_analyze_rgb(ctx, rgb, None, "Imagem colada".to_string());
            return;
        }

        if let Ok(text) = cb.get_text() {
            let trimmed = text.trim().trim_matches('"');
            let p = PathBuf::from(trimmed);
            if p.is_file() && is_supported_image(&p) {
                self.open_images(ctx, vec![p]);
                return;
            }
        }

        self.status_footer = "Nenhuma imagem encontrada na área de transferência.".to_string();
    }

    fn load_and_analyze_path(&mut self, ctx: &egui::Context, path: PathBuf) {
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("imagem")
            .to_string();
        match load_image_rgb(&path) {
            Ok(rgb) => self.load_and_analyze_rgb(ctx, rgb, Some(path), label),
            Err(err) => {
                self.status_footer = format!("Não foi possível abrir a imagem: {err}");
            }
        }
    }

    fn load_and_analyze_rgb(
        &mut self,
        ctx: &egui::Context,
        rgb: RgbImage,
        path: Option<PathBuf>,
        label: String,
    ) {
        let (w, h) = rgb.dimensions();
        self.image_size = Vec2::new(w as f32, h as f32);

        let max_dim = w.max(h);
        let color_img = if max_dim > MAX_DISPLAY_TEXTURE_DIM {
            let scale = MAX_DISPLAY_TEXTURE_DIM as f32 / max_dim as f32;
            let dw = ((w as f32 * scale).round() as u32).max(1);
            let dh = ((h as f32 * scale).round() as u32).max(1);
            let disp = image::imageops::resize(&rgb, dw, dh, FilterType::Triangle);
            ColorImage::from_rgb([dw as usize, dh as usize], disp.as_raw())
        } else {
            ColorImage::from_rgb([w as usize, h as usize], rgb.as_raw())
        };

        self.texture = Some(ctx.load_texture("antitext_image", color_img, TextureOptions::LINEAR));
        self.current_rgb = Some(rgb);
        self.current_path = path;
        self.current_label = label;
        self.result = None;
        self.selected_error = None;
        self.fit_requested = true;

        if self.analyzer.is_none() {
            self.pending_after_warmup = Some(PendingSource::AlreadyLoaded);
            self.status_footer = "Aguardando carregamento do motor de OCR...".to_string();
            return;
        }

        self.start_analysis(ctx);
    }

    fn next_job_id(&mut self) -> u64 {
        self.job_counter += 1;
        self.active_job_id.store(self.job_counter, Ordering::Relaxed);
        self.job_counter
    }

    fn start_analysis(&mut self, ctx: &egui::Context) {
        let Some(analyzer) = self.analyzer.clone() else {
            return;
        };
        let Some(rgb) = self.current_rgb.clone() else {
            return;
        };

        let job_id = self.next_job_id();
        self.analyzing = true;
        self.progress_pct = 0.05;
        self.progress_msg = "Iniciando análise...".to_string();
        self.status_footer = format!("Analisando: {}...", self.current_label);

        let tx = self.tx.clone();
        let ctx_bg = ctx.clone();
        let active_id = self.active_job_id.clone();
        std::thread::spawn(move || {
            let res = analyzer
                .analyze_rgb_cancellable(
                    &rgb,
                    |pct, msg| {
                        let _ = tx.send(WorkerEvent::Progress {
                            job_id,
                            pct,
                            msg: msg.to_string(),
                        });
                        ctx_bg.request_repaint();
                    },
                    || active_id.load(Ordering::Relaxed) != job_id,
                )
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(WorkerEvent::AnalysisDone { job_id, result: res });
            ctx_bg.request_repaint();
        });
    }

    fn start_recheck(&mut self, ctx: &egui::Context) {
        let Some(analyzer) = self.analyzer.clone() else {
            return;
        };
        let Some(rgb) = self.current_rgb.clone() else {
            return;
        };
        let Some(prev) = &self.result else {
            self.start_analysis(ctx);
            return;
        };
        if prev.regions.is_empty() {
            return;
        }
        let regions = prev.regions.clone();
        let prev_elapsed = prev.elapsed_seconds;

        let job_id = self.next_job_id();
        self.analyzing = true;
        self.progress_pct = 0.60;
        self.progress_msg = "Reverificando ortografia com dicionário atualizado...".to_string();
        self.status_footer = "Atualizando verificação ortográfica...".to_string();

        let tx = self.tx.clone();
        let ctx_bg = ctx.clone();
        let active_id = self.active_job_id.clone();
        std::thread::spawn(move || {
            let res = analyzer
                .recheck_regions(
                    &rgb,
                    regions,
                    prev_elapsed,
                    |pct, msg| {
                        let _ = tx.send(WorkerEvent::Progress {
                            job_id,
                            pct,
                            msg: msg.to_string(),
                        });
                        ctx_bg.request_repaint();
                    },
                    || active_id.load(Ordering::Relaxed) != job_id,
                )
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(WorkerEvent::AnalysisDone { job_id, result: res });
            ctx_bg.request_repaint();
        });
    }

    fn export_marked(&mut self, ctx: &egui::Context) {
        if self.exporting {
            return;
        }
        let (Some(rgb), Some(res)) = (&self.current_rgb, &self.result) else {
            return;
        };
        let default_name = self
            .current_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map(|s| format!("{s}_revisada.png"))
            .unwrap_or_else(|| "imagem_revisada.png".to_string());

        if let Some(out) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG", &["png"])
            .add_filter("JPEG", &["jpg", "jpeg"])
            .save_file()
        {
            self.exporting = true;
            self.status_footer = "Exportando imagem marcada...".to_string();
            let rgb_clone = rgb.clone();
            let errors_clone = res.errors.clone();
            let tx = self.tx.clone();
            let ctx_bg = ctx.clone();
            std::thread::spawn(move || {
                let result = export_annotated_image(&rgb_clone, &errors_clone, &out)
                    .map(|()| format!("Imagem marcada salva em: {}", out.display()))
                    .map_err(|err| format!("Erro ao exportar imagem: {err}"));
                let _ = tx.send(WorkerEvent::ExportDone {
                    is_clipboard: false,
                    result,
                });
                ctx_bg.request_repaint();
            });
        }
    }

    fn copy_marked_to_clipboard(&mut self, ctx: &egui::Context) {
        if self.exporting {
            return;
        }
        let (Some(rgb), Some(res)) = (&self.current_rgb, &self.result) else {
            return;
        };
        self.exporting = true;
        self.status_footer = "Preparando imagem marcada para cópia...".to_string();
        let rgb_clone = rgb.clone();
        let errors_clone = res.errors.clone();
        let tx = self.tx.clone();
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let result = (|| -> Result<String, String> {
                let annotated = render_annotated_image(&rgb_clone, &errors_clone);
                let (w, h) = annotated.dimensions();
                let rgba = DynamicImage::ImageRgb8(annotated).to_rgba8();
                let mut cb = arboard::Clipboard::new()
                    .map_err(|e| format!("Não foi possível acessar a área de transferência: {e}"))?;
                cb.set_image(arboard::ImageData {
                    width: w as usize,
                    height: h as usize,
                    bytes: Cow::Owned(rgba.into_raw()),
                })
                .map_err(|e| format!("Erro ao copiar imagem marcada: {e}"))?;
                Ok("Imagem marcada copiada para a área de transferência.".to_string())
            })();
            let _ = tx.send(WorkerEvent::ExportDone {
                is_clipboard: true,
                result,
            });
            ctx_bg.request_repaint();
        });
    }

    fn apply_zoom_anchored_center(&mut self, new_zoom: f32) {
        let old_zoom = self.zoom.max(1e-4);
        let clamped = new_zoom.clamp(0.06, 12.0);
        self.pan *= clamped / old_zoom;
        self.zoom = clamped;
    }

    fn step_selected_error(&mut self, delta: isize) {
        let Some(res) = &self.result else {
            return;
        };
        let active: Vec<(usize, BBox)> = res
            .errors
            .iter()
            .filter(|e| !e.ignored)
            .map(|e| (e.index, e.bbox))
            .collect();
        if active.is_empty() {
            return;
        }
        let next_pos = match self
            .selected_error
            .and_then(|sel| active.iter().position(|(idx, _)| *idx == sel))
        {
            Some(cur) => (cur as isize + delta).rem_euclid(active.len() as isize) as usize,
            None => {
                if delta >= 0 {
                    0
                } else {
                    active.len() - 1
                }
            }
        };
        let (idx, bbox) = active[next_pos];
        self.selected_error = Some(idx);
        self.scroll_to_error = Some(idx);
        self.focus_on_bbox(&bbox);
    }

    fn handle_global_shortcuts_and_drops(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::O)) {
            self.open_image_dialog(ctx);
        }
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::V)) && !self.dict_modal_open {
            self.paste_from_clipboard(ctx);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F5)) && self.current_rgb.is_some() {
            self.start_analysis(ctx);
        }

        if !self.dict_modal_open && !ctx.egui_wants_keyboard_input() {
            if self.texture.is_some() {
                let zoom_in = ctx.input(|i| {
                    i.modifiers.ctrl
                        && (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals))
                });
                let zoom_out =
                    ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Minus));
                let zoom_fit = ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Num0));
                if zoom_in {
                    self.apply_zoom_anchored_center(self.zoom * 1.25);
                } else if zoom_out {
                    self.apply_zoom_anchored_center(self.zoom * 0.8);
                } else if zoom_fit {
                    self.fit_requested = true;
                }
            }
            if self.active_tab == RightTab::Errors && self.result.is_some() {
                if ctx.input(|i| i.key_pressed(egui::Key::ArrowDown)) {
                    self.step_selected_error(1);
                } else if ctx.input(|i| i.key_pressed(egui::Key::ArrowUp)) {
                    self.step_selected_error(-1);
                }
            }
        }

        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        let dropped_paths: Vec<PathBuf> = dropped
            .into_iter()
            .filter_map(|f| {
                let p = f.path();
                is_supported_image(p).then(|| p.to_path_buf())
            })
            .collect();
        if !dropped_paths.is_empty() {
            self.open_images(ctx, dropped_paths);
        }
    }

    fn draw_toolbar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("toolbar")
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(14, 9))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(226, 232, 240))),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    let open_btn = egui::Button::new(
                        RichText::new("Abrir Imagem").color(Color32::WHITE).strong(),
                    )
                    .fill(Color32::from_rgb(37, 99, 235))
                    .min_size(Vec2::new(112.0, 30.0));
                    if ui
                        .add(open_btn)
                        .on_hover_text("Selecionar uma ou mais imagens do computador (Ctrl+O)")
                        .clicked()
                    {
                        self.open_image_dialog(&ctx);
                    }

                    if ui
                        .add(egui::Button::new("Colar (Ctrl+V)").min_size(Vec2::new(105.0, 30.0)))
                        .on_hover_text("Colar imagem ou print da área de transferência")
                        .clicked()
                    {
                        self.paste_from_clipboard(&ctx);
                    }

                    if ui
                        .add_enabled(
                            self.current_rgb.is_some(),
                            egui::Button::new("Reanalisar").min_size(Vec2::new(90.0, 30.0)),
                        )
                        .on_hover_text("Analisar novamente (F5)")
                        .clicked()
                    {
                        self.start_analysis(&ctx);
                    }

                    let can_export =
                        self.current_rgb.is_some() && self.result.is_some() && !self.exporting;

                    if ui
                        .add_enabled(
                            can_export,
                            egui::Button::new("Salvar Marcada").min_size(Vec2::new(115.0, 30.0)),
                        )
                        .on_hover_text("Exportar imagem com os erros destacados")
                        .clicked()
                    {
                        self.export_marked(&ctx);
                    }

                    let copy_marked_label = if self.copied_marked_until.is_some() {
                        "✓ Marcada Copiada!"
                    } else {
                        "Copiar Marcada"
                    };
                    if ui
                        .add_enabled(
                            can_export,
                            egui::Button::new(copy_marked_label).min_size(Vec2::new(118.0, 30.0)),
                        )
                        .on_hover_text("Copiar imagem com marcações para a área de transferência")
                        .clicked()
                    {
                        self.copy_marked_to_clipboard(&ctx);
                    }

                    if self.image_queue.len() > 1 {
                        ui.separator();
                        if ui
                            .add(egui::Button::new("◀").min_size(Vec2::new(26.0, 30.0)))
                            .on_hover_text("Imagem anterior da fila")
                            .clicked()
                        {
                            self.step_queue(&ctx, -1);
                        }
                        ui.label(
                            RichText::new(format!(
                                "{}/{}",
                                self.queue_index + 1,
                                self.image_queue.len()
                            ))
                            .size(12.5)
                            .strong(),
                        );
                        if ui
                            .add(egui::Button::new("▶").min_size(Vec2::new(26.0, 30.0)))
                            .on_hover_text("Próxima imagem da fila")
                            .clicked()
                        {
                            self.step_queue(&ctx, 1);
                        }
                    }

                    ui.separator();
                    let prev_lang = self.language;
                    egui::ComboBox::from_id_salt("spell_language")
                        .selected_text(self.language.label())
                        .width(108.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.language,
                                SpellLanguage::PtBr,
                                SpellLanguage::PtBr.label(),
                            );
                            ui.selectable_value(
                                &mut self.language,
                                SpellLanguage::EnUs,
                                SpellLanguage::EnUs.label(),
                            );
                            ui.selectable_value(
                                &mut self.language,
                                SpellLanguage::Both,
                                SpellLanguage::Both.label(),
                            );
                        })
                        .response
                        .on_hover_text("Idioma da verificação ortográfica");

                    if self.language != prev_lang {
                        if let Some(analyzer) = &self.analyzer {
                            analyzer.spellchecker.set_language(self.language);
                        }
                        if self.result.as_ref().is_some_and(|r| !r.regions.is_empty())
                            && self.current_rgb.is_some()
                        {
                            self.start_recheck(&ctx);
                        } else if self.current_rgb.is_some() && self.analyzer.is_some() {
                            self.start_analysis(&ctx);
                        } else {
                            self.status_footer = format!(
                                "Idioma de revisão definido para {}.",
                                self.language.label()
                            );
                        }
                    }

                    ui.separator();
                    ui.checkbox(&mut self.show_all_regions, "Mostrar textos")
                        .on_hover_text("Exibir contorno azul em todos os textos identificados");

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let has_upd = self.update_available.is_some();
                        let upd_btn = if has_upd {
                            egui::Button::new(
                                RichText::new("Atualizar ●")
                                    .color(Color32::from_rgb(30, 64, 175))
                                    .strong(),
                            )
                            .fill(Color32::from_rgb(219, 234, 254))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(147, 197, 253)))
                            .min_size(Vec2::new(98.0, 30.0))
                        } else {
                            egui::Button::new("Atualizações").min_size(Vec2::new(98.0, 30.0))
                        };
                        if ui
                            .add(upd_btn)
                            .on_hover_text(format!(
                                "Verificar e configurar atualizações (v{})",
                                updater::CURRENT_VERSION
                            ))
                            .clicked()
                        {
                            self.update_modal_open = true;
                        }

                        if ui
                            .add_enabled(
                                self.analyzer.is_some(),
                                egui::Button::new("Meu Dicionário").min_size(Vec2::new(118.0, 30.0)),
                            )
                            .on_hover_text("Gerenciar palavras personalizadas aceitas sempre")
                            .clicked()
                        {
                            self.refresh_dict_cache();
                            self.dict_modal_open = true;
                        }
                    });
                });
            });
    }

    fn draw_update_banner(&mut self, ui: &mut egui::Ui) {
        if !self.update_downloading && (self.update_available.is_none() || self.update_banner_dismissed)
        {
            return;
        }
        let ctx = ui.ctx().clone();
        let info_clone = self.update_available.clone();

        egui::Panel::top("update_banner")
            .frame(
                Frame::new()
                    .fill(Color32::from_rgb(239, 246, 255))
                    .inner_margin(Margin::symmetric(14, 7))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(147, 197, 253))),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if self.update_downloading {
                        let ver = info_clone
                            .as_ref()
                            .map(|i| i.version.as_str())
                            .unwrap_or("");
                        let (pct, label) = match self.update_download_progress {
                            Some((dl, Some(tot))) if tot > 0 => (
                                (dl as f32 / tot as f32).clamp(0.0, 1.0),
                                format!(
                                    "Baixando AntiText v{ver}... {:.1} / {:.1} MB",
                                    dl as f64 / 1_048_576.0,
                                    tot as f64 / 1_048_576.0
                                ),
                            ),
                            Some((dl, None)) => (
                                0.0,
                                format!(
                                    "Baixando AntiText v{ver}... {:.1} MB",
                                    dl as f64 / 1_048_576.0
                                ),
                            ),
                            _ => (0.0, format!("Baixando AntiText v{ver}...")),
                        };
                        ui.label(
                            RichText::new(label)
                                .strong()
                                .color(Color32::from_rgb(30, 64, 175)),
                        );
                        ui.add(
                            egui::ProgressBar::new(pct)
                                .desired_width(180.0)
                                .animate(true),
                        );
                    } else if let Some(info) = info_clone {
                        ui.label(
                            RichText::new(format!(
                                "Nova versão disponível: AntiText v{} (atual: v{})",
                                info.version,
                                updater::CURRENT_VERSION
                            ))
                            .strong()
                            .color(Color32::from_rgb(30, 64, 175)),
                        );

                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button("✕")
                                .on_hover_text("Ocultar aviso nesta sessão")
                                .clicked()
                            {
                                self.update_banner_dismissed = true;
                            }

                            if ui
                                .small_button("Ignorar versão")
                                .on_hover_text("Não avisar novamente sobre esta versão")
                                .clicked()
                            {
                                self.update_settings.skipped_version = Some(info.version.clone());
                                self.update_settings.save();
                                self.update_banner_dismissed = true;
                            }

                            if ui.small_button("Detalhes").clicked() {
                                self.update_modal_open = true;
                            }

                            if info.installer_url.is_some() {
                                let btn = egui::Button::new(
                                    RichText::new("Atualizar agora")
                                        .color(Color32::WHITE)
                                        .strong(),
                                )
                                .fill(Color32::from_rgb(37, 99, 235));
                                if ui.add(btn).clicked() {
                                    self.start_update_download(&ctx, info, self.is_installed);
                                }
                            } else {
                                let url = info
                                    .portable_url
                                    .as_deref()
                                    .unwrap_or(info.html_url.as_str());
                                if ui.button("Baixar atualização").clicked() {
                                    updater::open_url_in_browser(url);
                                }
                            }
                        });
                    }
                });
            });
    }

    fn draw_right_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::right("results_panel")
            .default_size(420.0)
            .min_size(360.0)
            .max_size(560.0)
            .frame(
                Frame::new()
                    .fill(Color32::from_rgb(244, 246, 250))
                    .inner_margin(Margin::same(14))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(226, 232, 240))),
            )
            .show(ui, |ui| {
                self.draw_status_banner(ui);
                ui.add_space(12.0);

                let active_count = self
                    .result
                    .as_ref()
                    .map(|r| r.active_errors().len())
                    .unwrap_or(0);

                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            self.active_tab == RightTab::Errors,
                            RichText::new(format!("Erros ({active_count})")).strong(),
                        )
                        .clicked()
                    {
                        self.active_tab = RightTab::Errors;
                    }
                    if ui
                        .selectable_label(
                            self.active_tab == RightTab::ExtractedText,
                            RichText::new("Texto Extraído").strong(),
                        )
                        .clicked()
                    {
                        self.active_tab = RightTab::ExtractedText;
                    }
                });
                ui.separator();
                ui.add_space(6.0);

                match self.active_tab {
                    RightTab::Errors => self.draw_errors_tab(ui),
                    RightTab::ExtractedText => self.draw_extracted_text_tab(ui),
                }
            });
    }

    fn draw_status_banner(&self, ui: &mut egui::Ui) {
        let (bg, border, title_color, title, sub) = if let Some(err) = &self.warmup_error {
            (
                Color32::from_rgb(254, 242, 242),
                Color32::from_rgb(252, 165, 165),
                Color32::from_rgb(185, 28, 28),
                "Falha ao iniciar".to_string(),
                err.clone(),
            )
        } else if self.analyzing {
            (
                Color32::from_rgb(239, 246, 255),
                Color32::from_rgb(191, 219, 254),
                Color32::from_rgb(30, 64, 175),
                "Analisando imagem...".to_string(),
                self.progress_msg.clone(),
            )
        } else if let Some(res) = &self.result {
            if res.regions.is_empty() {
                (
                    Color32::from_rgb(239, 246, 255),
                    Color32::from_rgb(191, 219, 254),
                    Color32::from_rgb(30, 64, 175),
                    "Nenhum texto encontrado na imagem".to_string(),
                    "Não foi possível identificar texto legível nesta imagem.".to_string(),
                )
            } else {
                let active_n = res.active_errors().len();
                let stats = format!(
                    "{} palavra(s) verificada(s) em {} linha(s) • {:.2}s",
                    res.total_words_checked,
                    res.regions.len(),
                    res.elapsed_seconds
                );
                if active_n == 0 {
                    (
                        Color32::from_rgb(236, 253, 245),
                        Color32::from_rgb(134, 239, 172),
                        Color32::from_rgb(21, 128, 61),
                        "✓ Nenhum erro de ortografia encontrado!".to_string(),
                        stats,
                    )
                } else {
                    let plural = if active_n == 1 {
                        "erro encontrado"
                    } else {
                        "erros encontrados"
                    };
                    (
                        Color32::from_rgb(254, 242, 242),
                        Color32::from_rgb(252, 165, 165),
                        Color32::from_rgb(185, 28, 28),
                        format!("{active_n} {plural}"),
                        format!("{stats}\nClique em um erro abaixo ou no número na imagem para localizar."),
                    )
                }
            }
        } else {
            (
                Color32::WHITE,
                Color32::from_rgb(226, 232, 240),
                Color32::from_rgb(15, 23, 42),
                "Pronto para revisar".to_string(),
                format!(
                    "Abra, arraste ou cole (Ctrl+V) uma imagem para verificar a ortografia em {}.",
                    self.language.description()
                ),
            )
        };

        Frame::new()
            .fill(bg)
            .stroke(Stroke::new(1.0, border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(title).size(16.0).strong().color(title_color));
                ui.add_space(4.0);
                ui.label(
                    RichText::new(sub)
                        .size(12.5)
                        .color(Color32::from_rgb(71, 85, 105)),
                );
                if self.analyzing {
                    ui.add_space(8.0);
                    ui.add(egui::ProgressBar::new(self.progress_pct).animate(true));
                }
            });
    }

    fn draw_errors_tab(&mut self, ui: &mut egui::Ui) {
        let Some(res) = &self.result else {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("Os erros encontrados aparecerão aqui.")
                        .color(Color32::from_rgb(100, 116, 139)),
                );
            });
            return;
        };

        let mut active_count = 0usize;
        let mut ignored_count = 0usize;
        let mut word_counts: HashMap<String, usize> = HashMap::new();
        for e in &res.errors {
            if e.ignored {
                ignored_count += 1;
            } else {
                active_count += 1;
                *word_counts.entry(e.word.to_lowercase()).or_insert(0) += 1;
            }
        }

        let mut ignore_idx: Option<usize> = None;
        let mut ignore_all_word: Option<String> = None;
        let mut restore_ignored = false;
        let mut copy_report = false;
        let mut dict_word: Option<String> = None;
        let mut focus_target: Option<(usize, BBox)> = None;
        let mut copied_chip_req: Option<(usize, String)> = None;

        if active_count > 0 || ignored_count > 0 {
            ui.horizontal(|ui| {
                if active_count > 0 {
                    let report_label = if self.copied_report_until.is_some() {
                        "✓ Relatório copiado!"
                    } else {
                        "Copiar Relatório"
                    };
                    if ui
                        .small_button(report_label)
                        .on_hover_text("Copiar lista numerada de erros e sugestões")
                        .clicked()
                    {
                        copy_report = true;
                    }
                }
                if ignored_count > 0 {
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .small_button(format!("Restaurar ignorados ({ignored_count})"))
                            .on_hover_text("Reexibir avisos ocultados nesta análise")
                            .clicked()
                        {
                            restore_ignored = true;
                        }
                    });
                }
            });
            ui.add_space(6.0);
        }

        if active_count == 0 {
            let (title, desc, color) = if res.regions.is_empty() {
                (
                    "Nenhum texto detectado",
                    "Nenhuma palavra legível foi encontrada nesta imagem.".to_string(),
                    Color32::from_rgb(51, 65, 85),
                )
            } else {
                (
                    "Tudo certo com a ortografia!",
                    format!(
                        "Todas as palavras identificadas na imagem estão corretas em {}.",
                        self.language.description()
                    ),
                    Color32::from_rgb(21, 128, 61),
                )
            };
            ui.add_space(36.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new(title).size(15.5).strong().color(color));
                ui.add_space(6.0);
                ui.label(
                    RichText::new(desc)
                        .size(13.0)
                        .color(Color32::from_rgb(100, 116, 139)),
                );
            });
        } else {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 10.0;
                    for err in res.errors.iter().filter(|e| !e.ignored) {
                        let is_selected = self.selected_error == Some(err.index);
                        let border = if is_selected {
                            Stroke::new(2.0, Color32::from_rgb(220, 38, 38))
                        } else {
                            Stroke::new(1.0, Color32::from_rgb(226, 232, 240))
                        };
                        let fill = if is_selected {
                            Color32::from_rgb(255, 250, 250)
                        } else {
                            Color32::WHITE
                        };
                        let repeats = word_counts
                            .get(&err.word.to_lowercase())
                            .copied()
                            .unwrap_or(0)
                            > 1;

                        let card_resp = ui
                            .scope_builder(
                                egui::UiBuilder::new()
                                    .id_salt(("error_card", err.index))
                                    .sense(Sense::click()),
                                |ui| {
                                    Frame::new()
                                        .fill(fill)
                                        .stroke(border)
                                        .corner_radius(CornerRadius::same(10))
                                        .inner_margin(Margin::same(12))
                                        .show(ui, |ui| {
                                            ui.style_mut().interaction.selectable_labels = false;
                                            ui.set_width(ui.available_width());

                                            ui.horizontal(|ui| {
                                                // Number badge
                                                let (badge_rect, _) = ui.allocate_exact_size(
                                                    Vec2::splat(24.0),
                                                    Sense::hover(),
                                                );
                                                ui.painter().circle_filled(
                                                    badge_rect.center(),
                                                    12.0,
                                                    Color32::from_rgb(220, 38, 38),
                                                );
                                                ui.painter().text(
                                                    badge_rect.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    err.index.to_string(),
                                                    FontId::proportional(12.5),
                                                    Color32::WHITE,
                                                );

                                                ui.label(
                                                    RichText::new(&err.word)
                                                        .size(15.5)
                                                        .strong()
                                                        .color(Color32::from_rgb(185, 28, 28)),
                                                );

                                                ui.with_layout(
                                                    egui::Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new("+ Dicionário")
                                                                        .size(11.5),
                                                                )
                                                                .fill(Color32::from_rgb(
                                                                    248, 250, 252,
                                                                )),
                                                            )
                                                            .on_hover_text(format!(
                                                                "Adicionar '{}' ao Meu Dicionário permanentemente",
                                                                err.word
                                                            ))
                                                            .clicked()
                                                        {
                                                            dict_word = Some(err.word.clone());
                                                        }

                                                        if repeats
                                                            && ui
                                                                .add(
                                                                    egui::Button::new(
                                                                        RichText::new("Ignorar todas")
                                                                            .size(11.5),
                                                                    )
                                                                    .fill(Color32::from_rgb(
                                                                        248, 250, 252,
                                                                    )),
                                                                )
                                                                .on_hover_text(format!(
                                                                    "Ignorar todas as ocorrências de '{}' nesta análise",
                                                                    err.word
                                                                ))
                                                                .clicked()
                                                        {
                                                            ignore_all_word =
                                                                Some(err.word.clone());
                                                        }

                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new("Ignorar")
                                                                        .size(11.5),
                                                                )
                                                                .fill(Color32::from_rgb(
                                                                    248, 250, 252,
                                                                )),
                                                            )
                                                            .on_hover_text(
                                                                "Ocultar este aviso nesta análise",
                                                            )
                                                            .clicked()
                                                        {
                                                            ignore_idx = Some(err.index);
                                                        }
                                                    },
                                                );
                                            });

                                            ui.add_space(4.0);
                                            let line_preview = if err.line_text.chars().count() > 90
                                            {
                                                let truncated: String =
                                                    err.line_text.chars().take(87).collect();
                                                format!("“{truncated}...”")
                                            } else {
                                                format!("“{}”", err.line_text.trim())
                                            };
                                            ui.label(
                                                RichText::new(line_preview)
                                                    .size(12.0)
                                                    .color(Color32::from_rgb(100, 116, 139)),
                                            );

                                            ui.add_space(6.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if err.suggestions.is_empty() {
                                                    ui.label(
                                                        RichText::new("Sem sugestão automática.")
                                                            .size(12.0)
                                                            .italics()
                                                            .color(Color32::from_rgb(
                                                                148, 163, 184,
                                                            )),
                                                    );
                                                } else {
                                                    ui.label(
                                                        RichText::new("Sugestões:")
                                                            .size(12.0)
                                                            .strong()
                                                            .color(Color32::from_rgb(71, 85, 105)),
                                                    );
                                                    for sug in err.suggestions.iter().take(4) {
                                                        let is_copied = self
                                                            .copied_chip
                                                            .as_ref()
                                                            .is_some_and(|(idx, w, _)| {
                                                                *idx == err.index && w == sug
                                                            });
                                                        let label = if is_copied {
                                                            format!("✓ {sug}")
                                                        } else {
                                                            sug.clone()
                                                        };
                                                        let chip = egui::Button::new(
                                                            RichText::new(label)
                                                                .size(12.0)
                                                                .strong()
                                                                .color(Color32::from_rgb(
                                                                    22, 101, 52,
                                                                )),
                                                        )
                                                        .fill(Color32::from_rgb(236, 253, 245))
                                                        .stroke(Stroke::new(
                                                            1.0,
                                                            Color32::from_rgb(134, 239, 172),
                                                        ))
                                                        .corner_radius(CornerRadius::same(12));
                                                        if ui
                                                            .add(chip)
                                                            .on_hover_text(format!(
                                                                "Clique para copiar '{sug}'"
                                                            ))
                                                            .clicked()
                                                        {
                                                            copied_chip_req =
                                                                Some((err.index, sug.clone()));
                                                        }
                                                    }
                                                }
                                            });
                                        });
                                },
                            )
                            .response;

                        if self.scroll_to_error == Some(err.index) {
                            card_resp.scroll_to_me(Some(Align::Center));
                            self.scroll_to_error = None;
                        }

                        if card_resp.clicked()
                            && ignore_idx.is_none()
                            && ignore_all_word.is_none()
                            && dict_word.is_none()
                            && copied_chip_req.is_none()
                        {
                            focus_target = Some((err.index, err.bbox));
                        }
                    }
                });
        }

        if let Some((idx, sug)) = copied_chip_req {
            if let Ok(mut cb) = arboard::Clipboard::new() {
                let _ = cb.set_text(sug.clone());
            }
            self.copied_chip = Some((idx, sug, Instant::now() + Duration::from_millis(1200)));
        }

        if copy_report && let Some(res) = &self.result {
            let mut lines = vec![format!(
                "AntiText — Relatório de Revisão ({})",
                if self.current_label.is_empty() {
                    "imagem"
                } else {
                    self.current_label.as_str()
                }
            )];
            for e in res.active_errors() {
                let sug_str = if e.suggestions.is_empty() {
                    "sem sugestão automática".to_string()
                } else {
                    e.suggestions.join(", ")
                };
                lines.push(format!(
                    "#{} \"{}\" -> Sugestões: {} | Trecho: \"{}\"",
                    e.index,
                    e.word,
                    sug_str,
                    e.line_text.trim()
                ));
            }
            if let Ok(mut cb) = arboard::Clipboard::new() {
                let _ = cb.set_text(lines.join("\n"));
            }
            self.copied_report_until = Some(Instant::now() + Duration::from_millis(1400));
            self.status_footer = "Relatório de revisão copiado para a área de transferência.".to_string();
        }

        if restore_ignored && let Some(res) = &mut self.result {
            let mut restored = 0usize;
            for e in &mut res.errors {
                if e.ignored {
                    e.ignored = false;
                    restored += 1;
                }
            }
            self.status_footer = format!("{restored} aviso(s) restaurado(s).");
        }

        if let Some(idx) = ignore_idx
            && let Some(res) = &mut self.result
        {
            let mut ignored_word = None;
            for e in &mut res.errors {
                if e.index == idx {
                    e.ignored = true;
                    ignored_word = Some(e.word.clone());
                }
            }
            if self.selected_error == Some(idx) {
                self.selected_error = None;
            }
            if let Some(word) = ignored_word {
                self.status_footer = format!("Aviso '{word}' ignorado nesta análise.");
            }
        }

        if let Some(word) = ignore_all_word
            && let Some(res) = &mut self.result
        {
            let target = word.to_lowercase();
            let mut count = 0usize;
            for e in &mut res.errors {
                if !e.ignored && e.word.to_lowercase() == target {
                    e.ignored = true;
                    count += 1;
                    if self.selected_error == Some(e.index) {
                        self.selected_error = None;
                    }
                }
            }
            self.status_footer = format!("{count} ocorrência(s) de '{word}' ignorada(s) nesta análise.");
        }

        if let Some(word) = dict_word {
            if let Some(analyzer) = &self.analyzer {
                analyzer.spellchecker.add_user_word(&word);
                self.refresh_dict_cache();
            }
            if let Some(res) = &mut self.result {
                let target = word.to_lowercase();
                res.errors.retain(|e| {
                    let matches = e.word.to_lowercase() == target;
                    if matches && self.selected_error == Some(e.index) {
                        self.selected_error = None;
                    }
                    !matches
                });
            }
            self.status_footer = format!("'{word}' adicionado ao Meu Dicionário.");
        }

        if let Some((idx, bbox)) = focus_target {
            self.selected_error = Some(idx);
            self.focus_on_bbox(&bbox);
        }
    }

    fn draw_extracted_text_tab(&mut self, ui: &mut egui::Ui) {
        let mut text_ref: &str = self
            .result
            .as_ref()
            .map(|r| r.extracted_text.as_str())
            .unwrap_or("");

        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                let is_copied = self.copied_all_until.is_some();
                let label = if is_copied {
                    "✓ Texto copiado!"
                } else {
                    "Copiar todo o texto"
                };
                if ui
                    .add_enabled(!text_ref.trim().is_empty(), egui::Button::new(label))
                    .clicked()
                    && let Ok(mut cb) = arboard::Clipboard::new()
                {
                    let _ = cb.set_text(text_ref.to_string());
                    self.copied_all_until = Some(Instant::now() + Duration::from_millis(1400));
                }
            });
        });
        ui.add_space(6.0);

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_sized(
                    ui.available_size(),
                    egui::TextEdit::multiline(&mut text_ref)
                        .desired_width(f32::INFINITY)
                        .interactive(true),
                );
            });
    }

    fn focus_on_bbox(&mut self, bbox: &BBox) {
        if self.texture.is_none() || self.image_size == Vec2::ZERO {
            return;
        }
        let img_size = self.image_size;
        if self.zoom < 0.7 {
            self.zoom = 0.9;
        }
        let (cx, cy) = bbox.center();
        self.pan = Vec2::new(
            (img_size.x * 0.5 - cx) * self.zoom,
            (img_size.y * 0.5 - cy) * self.zoom,
        );
    }

    fn draw_viewer(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::CentralPanel::default()
            .frame(Frame::new().fill(Color32::from_rgb(226, 232, 240)))
            .show(ui, |ui| {
                let avail = ui.available_rect_before_wrap();
                let dragging_files = ctx.input(|i| !i.raw.hovered_files.is_empty());

                let Some(tex) = self.texture.clone() else {
                    // Empty drop-zone placeholder
                    let card_w = avail.width().clamp(280.0, 440.0);
                    let card_h = avail.height().clamp(190.0, 250.0);
                    let card_rect = Rect::from_center_size(avail.center(), Vec2::new(card_w, card_h));

                    let resp = ui.allocate_rect(card_rect, Sense::click());
                    let hovered = resp.hovered() || dragging_files;
                    let stroke_col = if hovered {
                        Color32::from_rgb(37, 99, 235)
                    } else {
                        Color32::from_rgb(148, 163, 184)
                    };
                    let fill_col = if hovered {
                        Color32::from_rgb(239, 246, 255)
                    } else {
                        Color32::WHITE
                    };
                    ui.painter().rect(
                        card_rect,
                        CornerRadius::same(16),
                        fill_col,
                        Stroke::new(2.0, stroke_col),
                        StrokeKind::Inside,
                    );

                    ui.painter().text(
                        card_rect.center() - Vec2::new(0.0, 20.0),
                        egui::Align2::CENTER_CENTER,
                        if dragging_files {
                            "Solte a imagem para revisar"
                        } else {
                            "Arraste uma imagem aqui"
                        },
                        FontId::proportional(19.0),
                        Color32::from_rgb(15, 23, 42),
                    );
                    ui.painter().text(
                        card_rect.center() + Vec2::new(0.0, 16.0),
                        egui::Align2::CENTER_CENTER,
                        "ou clique para escolher um arquivo\nVocê também pode colar um print com Ctrl+V",
                        FontId::proportional(13.0),
                        Color32::from_rgb(100, 116, 139),
                    );

                    if resp.clicked() {
                        self.open_image_dialog(&ctx);
                    }
                    return;
                };

                let img_size = if self.image_size != Vec2::ZERO {
                    self.image_size
                } else {
                    tex.size_vec2()
                };
                if self.fit_requested {
                    let sx = (avail.width() - 28.0).max(40.0) / img_size.x.max(1.0);
                    let sy = (avail.height() - 28.0).max(40.0) / img_size.y.max(1.0);
                    self.zoom = sx.min(sy).clamp(0.05, 8.0);
                    self.pan = Vec2::ZERO;
                    self.fit_requested = false;
                }

                let canvas_resp = ui.allocate_rect(avail, Sense::click_and_drag());
                let painter = ui.painter_at(avail);

                // Wheel zoom anchored under cursor
                if canvas_resp.hovered() {
                    let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.1 {
                        let factor = if scroll_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
                        let old_zoom = self.zoom;
                        let new_zoom = (old_zoom * factor).clamp(0.06, 12.0);
                        if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                            let center = avail.center() + self.pan;
                            let rel = pointer - center;
                            self.pan -= rel * (new_zoom / old_zoom - 1.0);
                        }
                        self.zoom = new_zoom;
                    }
                }

                if canvas_resp.dragged() {
                    self.pan += canvas_resp.drag_delta();
                }

                let disp_size = img_size * self.zoom;
                let img_rect = Rect::from_center_size(avail.center() + self.pan, disp_size);

                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                // Optional blue outlines for all OCR-detected text lines
                if self.show_all_regions
                    && let Some(res) = &self.result
                {
                    let reg_fill = Color32::from_rgba_unmultiplied(37, 99, 235, 20);
                    let reg_stroke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(37, 99, 235, 190));
                    for reg in &res.regions {
                        if quad_is_tilted(&reg.quad) {
                            let pts: Vec<Pos2> = reg
                                .quad
                                .iter()
                                .map(|&(x, y)| {
                                    Pos2::new(
                                        img_rect.left() + x * self.zoom,
                                        img_rect.top() + y * self.zoom,
                                    )
                                })
                                .collect();
                            painter.add(egui::Shape::convex_polygon(pts, reg_fill, reg_stroke));
                        } else {
                            let r = Rect::from_min_max(
                                Pos2::new(
                                    img_rect.left() + reg.bbox.x1 * self.zoom,
                                    img_rect.top() + reg.bbox.y1 * self.zoom,
                                ),
                                Pos2::new(
                                    img_rect.left() + reg.bbox.x2 * self.zoom,
                                    img_rect.top() + reg.bbox.y2 * self.zoom,
                                ),
                            );
                            painter.rect(
                                r,
                                CornerRadius::same(2),
                                reg_fill,
                                reg_stroke,
                                StrokeKind::Outside,
                            );
                        }
                    }
                }

                // Active red error boxes + numbered circular badges
                let mut clicked_error: Option<usize> = None;
                let mut hovered_error: Option<(usize, String, Vec<String>)> = None;
                let pointer_click_pos = if canvas_resp.clicked() {
                    ctx.input(|i| i.pointer.interact_pos())
                } else {
                    None
                };
                let pointer_hover_pos = if canvas_resp.hovered() {
                    ctx.input(|i| i.pointer.hover_pos())
                } else {
                    None
                };

                if let Some(res) = &self.result {
                    for err in res.active_errors() {
                        let qw = quad_dist(err.quad[0], err.quad[1]);
                        let qh = quad_dist(err.quad[0], err.quad[3]);
                        let pad = (qw.min(qh) * 0.14).clamp(3.0, 8.0);

                        let is_sel = self.selected_error == Some(err.index);
                        let (fill_a, stroke_w, stroke_c) = if is_sel {
                            (70u8, 3.5, Color32::from_rgb(185, 28, 28))
                        } else {
                            (38u8, 2.2, Color32::from_rgb(220, 38, 38))
                        };
                        let fill_c = Color32::from_rgba_unmultiplied(239, 68, 68, fill_a);
                        let stroke = Stroke::new(stroke_w, stroke_c);
                        let badge_r = 11.0f32;

                        let (badge_center, box_hit_for_pos) = if quad_is_tilted(&err.quad) {
                            let padded = expand_quad(err.quad, pad, pad);
                            let screen_quad = [
                                (
                                    img_rect.left() + padded[0].0.clamp(0.0, img_size.x) * self.zoom,
                                    img_rect.top() + padded[0].1.clamp(0.0, img_size.y) * self.zoom,
                                ),
                                (
                                    img_rect.left() + padded[1].0.clamp(0.0, img_size.x) * self.zoom,
                                    img_rect.top() + padded[1].1.clamp(0.0, img_size.y) * self.zoom,
                                ),
                                (
                                    img_rect.left() + padded[2].0.clamp(0.0, img_size.x) * self.zoom,
                                    img_rect.top() + padded[2].1.clamp(0.0, img_size.y) * self.zoom,
                                ),
                                (
                                    img_rect.left() + padded[3].0.clamp(0.0, img_size.x) * self.zoom,
                                    img_rect.top() + padded[3].1.clamp(0.0, img_size.y) * self.zoom,
                                ),
                            ];
                            let pts: Vec<Pos2> = screen_quad
                                .iter()
                                .map(|&(sx, sy)| Pos2::new(sx, sy))
                                .collect();
                            painter.add(egui::Shape::convex_polygon(pts, fill_c, stroke));

                            let top_pt = screen_quad
                                .iter()
                                .copied()
                                .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)))
                                .unwrap_or(screen_quad[0]);
                            let bc = Pos2::new(
                                (top_pt.0 - badge_r * 0.35).clamp(
                                    img_rect.left() + badge_r,
                                    (img_rect.right() - badge_r).max(img_rect.left() + badge_r),
                                ),
                                (top_pt.1 - badge_r * 0.55).clamp(
                                    img_rect.top() + badge_r,
                                    (img_rect.bottom() - badge_r).max(img_rect.top() + badge_r),
                                ),
                            );
                            let hit_quad = expand_quad(screen_quad, 4.0, 4.0);
                            let hit_test = |pos: Pos2| point_in_quad((pos.x, pos.y), &hit_quad);
                            (bc, hit_test(pointer_click_pos.or(pointer_hover_pos).unwrap_or(Pos2::new(-1e6, -1e6))))
                        } else {
                            let x1 = (err.bbox.x1 - pad).max(0.0);
                            let y1 = (err.bbox.y1 - pad).max(0.0);
                            let x2 = (err.bbox.x2 + pad).min(img_size.x);
                            let y2 = (err.bbox.y2 + pad).min(img_size.y);

                            let screen_rect = Rect::from_min_max(
                                Pos2::new(
                                    img_rect.left() + x1 * self.zoom,
                                    img_rect.top() + y1 * self.zoom,
                                ),
                                Pos2::new(
                                    img_rect.left() + x2 * self.zoom,
                                    img_rect.top() + y2 * self.zoom,
                                ),
                            );

                            painter.rect(
                                screen_rect,
                                CornerRadius::same(3),
                                fill_c,
                                stroke,
                                StrokeKind::Outside,
                            );

                            let bc = Pos2::new(
                                (screen_rect.left() - badge_r * 0.35).clamp(
                                    img_rect.left() + badge_r,
                                    (img_rect.right() - badge_r).max(img_rect.left() + badge_r),
                                ),
                                (screen_rect.top() - badge_r * 0.55).clamp(
                                    img_rect.top() + badge_r,
                                    (img_rect.bottom() - badge_r).max(img_rect.top() + badge_r),
                                ),
                            );
                            let check_pos = pointer_click_pos
                                .or(pointer_hover_pos)
                                .unwrap_or(Pos2::new(-1e6, -1e6));
                            (bc, screen_rect.expand(4.0).contains(check_pos))
                        };

                        painter.circle_filled(badge_center, badge_r + 1.5, Color32::WHITE);
                        painter.circle_filled(
                            badge_center,
                            badge_r,
                            Color32::from_rgb(220, 38, 38),
                        );
                        painter.text(
                            badge_center,
                            egui::Align2::CENTER_CENTER,
                            err.index.to_string(),
                            FontId::proportional(11.5),
                            Color32::WHITE,
                        );

                        if let Some(pos) = pointer_click_pos {
                            let badge_hit = pos.distance(badge_center) <= badge_r + 4.0;
                            if box_hit_for_pos || badge_hit {
                                clicked_error = Some(err.index);
                            }
                        } else if let Some(pos) = pointer_hover_pos {
                            let badge_hit = pos.distance(badge_center) <= badge_r + 4.0;
                            if box_hit_for_pos || badge_hit {
                                hovered_error = Some((
                                    err.index,
                                    err.word.clone(),
                                    err.suggestions.iter().take(3).cloned().collect(),
                                ));
                            }
                        }
                    }
                }

                if let Some((idx, word, sugs)) = hovered_error {
                    ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                    canvas_resp.on_hover_ui_at_pointer(|ui| {
                        ui.label(
                            RichText::new(format!("#{idx} · {word}"))
                                .strong()
                                .color(Color32::from_rgb(185, 28, 28)),
                        );
                        if !sugs.is_empty() {
                            ui.label(
                                RichText::new(format!("Sugestões: {}", sugs.join(", ")))
                                    .size(12.0)
                                    .color(Color32::from_rgb(22, 101, 52)),
                            );
                        }
                    });
                }

                if let Some(idx) = clicked_error {
                    self.selected_error = Some(idx);
                    self.scroll_to_error = Some(idx);
                    self.active_tab = RightTab::Errors;
                }

                if dragging_files {
                    painter.rect(
                        avail.shrink(8.0),
                        CornerRadius::same(14),
                        Color32::from_rgba_unmultiplied(239, 246, 255, 210),
                        Stroke::new(2.5, Color32::from_rgb(37, 99, 235)),
                        StrokeKind::Inside,
                    );
                    painter.text(
                        avail.center(),
                        egui::Align2::CENTER_CENTER,
                        "Solte a imagem para revisar",
                        FontId::proportional(22.0),
                        Color32::from_rgb(30, 64, 175),
                    );
                }

                // Floating zoom controls anchored to bottom-right of canvas
                egui::Area::new(ui.make_persistent_id("zoom_controls"))
                    .pivot(egui::Align2::RIGHT_BOTTOM)
                    .fixed_pos(Pos2::new(avail.right() - 12.0, avail.bottom() - 12.0))
                    .show(&ctx, |ui| {
                        Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 238))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(203, 213, 225)))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(6, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    if ui.button(" − ").clicked() {
                                        self.apply_zoom_anchored_center(self.zoom * 0.8);
                                    }
                                    let zoom_label = format!("{}%", (self.zoom * 100.0).round() as i32);
                                    if ui
                                        .button(zoom_label)
                                        .on_hover_text("Redefinir zoom para 100%")
                                        .clicked()
                                    {
                                        self.zoom = 1.0;
                                        self.pan = Vec2::ZERO;
                                    }
                                    if ui.button("Ajustar").clicked() {
                                        self.fit_requested = true;
                                    }
                                    if ui.button(" + ").clicked() {
                                        self.apply_zoom_anchored_center(self.zoom * 1.25);
                                    }
                                });
                            });
                    });
            });
    }

    fn draw_dictionary_modal(&mut self, ctx: &egui::Context) {
        if !self.dict_modal_open {
            return;
        }
        let Some(analyzer) = self.analyzer.clone() else {
            self.dict_modal_open = false;
            return;
        };

        let mut open = self.dict_modal_open;
        let mut close_now = false;
        let mut add_word: Option<String> = None;
        let mut remove_word: Option<String> = None;

        egui::Window::new("Meu Dicionário — AntiText")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([400.0, 440.0])
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(
                        "Adicione nomes de marcas, clientes ou termos específicos que o programa deve aceitar sempre sem marcar como erro.",
                    )
                    .size(12.5)
                    .color(Color32::from_rgb(71, 85, 105)),
                );
                ui.add_space(8.0);

                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.dict_input)
                            .hint_text("Digite uma palavra (ex.: AntiText)...")
                            .desired_width(250.0),
                    );
                    let enter =
                        resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if (ui.button("Adicionar").clicked() || enter)
                        && !self.dict_input.trim().is_empty()
                    {
                        add_word = Some(self.dict_input.clone());
                    }
                });

                ui.add_space(8.0);
                ui.separator();

                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        if self.dict_words_cache.is_empty() {
                            ui.label(
                                RichText::new("Nenhuma palavra personalizada cadastrada ainda.")
                                    .italics()
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        } else {
                            for w in &self.dict_words_cache {
                                ui.horizontal(|ui| {
                                    ui.label(w);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if ui.small_button("Remover").clicked() {
                                                remove_word = Some(w.clone());
                                            }
                                        },
                                    );
                                });
                            }
                        }
                    });

                ui.add_space(8.0);
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Fechar").clicked() {
                        close_now = true;
                    }
                });
            });

        if let Some(w) = add_word {
            analyzer.spellchecker.add_user_word(&w);
            self.dict_input.clear();
            self.dict_changed = true;
            self.refresh_dict_cache();
        }
        if let Some(w) = remove_word {
            analyzer.spellchecker.remove_user_word(&w);
            self.dict_changed = true;
            self.refresh_dict_cache();
        }

        self.dict_modal_open = open && !close_now;
        if !self.dict_modal_open && self.dict_changed {
            self.dict_changed = false;
            if self.result.as_ref().is_some_and(|r| !r.regions.is_empty())
                && self.current_rgb.is_some()
            {
                self.start_recheck(ctx);
            } else if self.current_rgb.is_some() {
                self.start_analysis(ctx);
            }
        }
    }

    fn draw_update_modal(&mut self, ctx: &egui::Context) {
        if !self.update_modal_open {
            return;
        }
        let mut open = self.update_modal_open;
        let mut close_now = false;
        let mut trigger_check = false;
        let mut trigger_download: Option<(ReleaseInfo, bool)> = None;
        let mut settings_changed = false;

        egui::Window::new("Atualizações — AntiText")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([440.0, 360.0])
            .show(ctx, |ui| {
                let mode_label = if self.is_installed {
                    "Instalado (Windows)"
                } else {
                    "Portátil / Desenvolvimento"
                };
                ui.label(
                    RichText::new(format!(
                        "Versão atual: v{}  •  Modo: {mode_label}",
                        updater::CURRENT_VERSION
                    ))
                    .strong(),
                );
                ui.add_space(8.0);

                if ui
                    .checkbox(
                        &mut self.update_settings.check_on_startup,
                        "Verificar atualizações automaticamente ao abrir o AntiText",
                    )
                    .changed()
                {
                    settings_changed = true;
                }

                if ui
                    .checkbox(
                        &mut self.update_settings.auto_update,
                        "Atualização automática (baixar e instalar automaticamente quando houver nova versão)",
                    )
                    .on_hover_text(
                        "Aplica-se à versão instalada no Windows. Na versão portátil, exibe aviso com link de download.",
                    )
                    .changed()
                {
                    settings_changed = true;
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                if let Some(msg) = &self.update_status_msg {
                    ui.label(RichText::new(msg).color(Color32::from_rgb(30, 64, 175)));
                    ui.add_space(4.0);
                }

                if self.update_downloading {
                    let pct = match self.update_download_progress {
                        Some((dl, Some(tot))) if tot > 0 => (dl as f32 / tot as f32).clamp(0.0, 1.0),
                        _ => 0.0,
                    };
                    ui.add(egui::ProgressBar::new(pct).animate(true));
                    ui.add_space(6.0);
                } else if let Some(info) = &self.update_available {
                    if !info.notes.is_empty() {
                        ui.label(RichText::new("Novidades desta versão:").strong());
                        egui::ScrollArea::vertical()
                            .max_height(130.0)
                            .show(ui, |ui| {
                                ui.label(&info.notes);
                            });
                        ui.add_space(6.0);
                    }
                    ui.horizontal(|ui| {
                        if info.installer_url.is_some() {
                            let btn = egui::Button::new(
                                RichText::new(format!("Baixar e instalar v{}", info.version))
                                    .color(Color32::WHITE)
                                    .strong(),
                            )
                            .fill(Color32::from_rgb(37, 99, 235));
                            if ui.add(btn).clicked() {
                                trigger_download = Some((info.clone(), self.is_installed));
                            }
                        }
                        if !self.is_installed
                            && let Some(port_url) = &info.portable_url
                            && ui.button("Baixar ZIP portátil").clicked()
                        {
                            updater::open_url_in_browser(port_url);
                        }
                        if ui.button("Abrir no GitHub").clicked() {
                            updater::open_url_in_browser(&info.html_url);
                        }
                    });
                }

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !self.update_checking && !self.update_downloading,
                            egui::Button::new(if self.update_checking {
                                "Verificando..."
                            } else {
                                "Verificar agora"
                            }),
                        )
                        .clicked()
                    {
                        trigger_check = true;
                    }

                    if ui.button("Página de Releases").clicked() {
                        updater::open_url_in_browser(updater::RELEASES_PAGE_URL);
                    }

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Fechar").clicked() {
                            close_now = true;
                        }
                    });
                });
            });

        if settings_changed {
            self.update_settings.save();
        }
        if trigger_check {
            self.start_update_check(ctx, true);
        }
        if let Some((info, silent)) = trigger_download {
            self.start_update_download(ctx, info, silent);
        }
        self.update_modal_open = open && !close_now;
    }
}

impl eframe::App for AntiTextApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.clear_expired_timers(Instant::now());
        self.poll_worker(&ctx);
        self.handle_global_shortcuts_and_drops(&ctx);

        self.draw_toolbar(ui);
        self.draw_update_banner(ui);

        egui::Panel::bottom("status_bar")
            .frame(
                Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(12, 5))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(226, 232, 240))),
            )
            .show(ui, |ui| {
                ui.label(
                    RichText::new(&self.status_footer)
                        .size(12.0)
                        .color(Color32::from_rgb(71, 85, 105)),
                );
            });

        self.draw_right_panel(ui);
        self.draw_viewer(ui);
        self.draw_dictionary_modal(&ctx);
        self.draw_update_modal(&ctx);

        if self.analyzing
            || self.exporting
            || self.update_checking
            || self.update_downloading
            || self.copied_chip.is_some()
            || self.copied_all_until.is_some()
            || self.copied_report_until.is_some()
            || self.copied_marked_until.is_some()
        {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }
}

fn is_supported_image(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| SUPPORTED_EXTS.contains(&ext.to_lowercase().as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::SpellingError;

    fn find_text_center_in_shape(shape: &egui::Shape, needle: &str) -> Option<Pos2> {
        match shape {
            egui::Shape::Text(t) => {
                if t.galley.text().contains(needle) {
                    Some(t.pos + t.galley.rect.center().to_vec2())
                } else {
                    None
                }
            }
            egui::Shape::Vec(vec) => vec
                .iter()
                .find_map(|s| find_text_center_in_shape(s, needle)),
            _ => None,
        }
    }

    fn find_first_text_center(output: &egui::FullOutput, needle: &str) -> Option<Pos2> {
        output
            .shapes
            .iter()
            .find_map(|cs| find_text_center_in_shape(&cs.shape, needle))
    }

    fn run_frame(
        ctx: &egui::Context,
        app: &mut AntiTextApp,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(420.0, 600.0))),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| app.draw_errors_tab(ui));
        });
        out.textures_delta.clear();
        out
    }

    fn new_test_app(errors: Vec<SpellingError>) -> AntiTextApp {
        let (tx, rx) = mpsc::channel();
        AntiTextApp {
            analyzer: None,
            warmup_error: None,
            rx,
            tx,
            current_rgb: None,
            current_path: None,
            current_label: String::new(),
            image_size: Vec2::ZERO,
            texture: None,
            image_queue: Vec::new(),
            queue_index: 0,
            result: Some(AnalysisResult {
                image_width: 800,
                image_height: 600,
                regions: Vec::new(),
                errors,
                total_words_checked: 8,
                elapsed_seconds: 0.5,
                extracted_text: String::new(),
            }),
            analyzing: false,
            exporting: false,
            progress_pct: 1.0,
            progress_msg: String::new(),
            status_footer: String::new(),
            job_counter: 0,
            active_job_id: Arc::new(AtomicU64::new(0)),
            pending_after_warmup: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            fit_requested: false,
            selected_error: None,
            scroll_to_error: None,
            show_all_regions: false,
            language: SpellLanguage::PtBr,
            active_tab: RightTab::Errors,
            copied_chip: None,
            copied_all_until: None,
            copied_report_until: None,
            copied_marked_until: None,
            dict_modal_open: false,
            dict_input: String::new(),
            dict_changed: false,
            dict_words_cache: Vec::new(),
            update_settings: UpdateSettings::default(),
            is_installed: false,
            update_checking: false,
            update_downloading: false,
            update_download_progress: None,
            update_available: None,
            update_banner_dismissed: false,
            update_status_msg: None,
            update_modal_open: false,
        }
    }

    fn click_at(ctx: &egui::Context, app: &mut AntiTextApp, pos: Pos2) {
        let _ = run_frame(
            ctx,
            app,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let _ = run_frame(
            ctx,
            app,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
    }

    #[test]
    fn test_ignore_button_and_card_selection() {
        let mut app = new_test_app(vec![
            SpellingError {
                index: 1,
                word: "Dra".to_string(),
                bbox: BBox::new(100.0, 50.0, 180.0, 90.0),
                quad: [(100.0, 50.0), (180.0, 50.0), (180.0, 90.0), (100.0, 90.0)],
                line_text: "Dr Roberto & Dra Juliana".to_string(),
                suggestions: vec!["Dara".to_string()],
                confidence: 0.99,
                verified_zoom: true,
                ignored: false,
            },
            SpellingError {
                index: 2,
                word: "Promocao".to_string(),
                bbox: BBox::new(200.0, 200.0, 320.0, 240.0),
                quad: [
                    (200.0, 200.0),
                    (320.0, 200.0),
                    (320.0, 240.0),
                    (200.0, 240.0),
                ],
                line_text: "Promocao especial linha dois".to_string(),
                suggestions: vec!["Promoção".to_string()],
                confidence: 0.98,
                verified_zoom: true,
                ignored: false,
            },
        ]);

        let ctx = egui::Context::default();
        let out = run_frame(&ctx, &mut app, Vec::new());

        let ignore_pos =
            find_first_text_center(&out, "Ignorar").expect("Ignorar button should be rendered");
        click_at(&ctx, &mut app, ignore_pos);

        let res = app.result.as_ref().unwrap();
        assert!(res.errors[0].ignored, "First error should be ignored after clicking Ignorar");
        assert!(!res.errors[1].ignored, "Second error should remain active");
        assert_eq!(res.active_errors().len(), 1);
        assert_eq!(app.selected_error, None);

        // Render once more to locate the remaining card body, then click it to select Error #2.
        let out2 = run_frame(&ctx, &mut app, Vec::new());
        let card2_pos = find_first_text_center(&out2, "linha dois")
            .expect("Second error line preview should be rendered");
        click_at(&ctx, &mut app, card2_pos);

        assert_eq!(app.selected_error, Some(2));
    }

    #[test]
    fn test_ignore_all_and_restore_ignored() {
        let mut app = new_test_app(vec![
            SpellingError {
                index: 1,
                word: "SUPERGRAF".to_string(),
                bbox: BBox::new(10.0, 10.0, 90.0, 30.0),
                quad: [(10.0, 10.0), (90.0, 10.0), (90.0, 30.0), (10.0, 30.0)],
                line_text: "SUPERGRAF".to_string(),
                suggestions: Vec::new(),
                confidence: 0.99,
                verified_zoom: true,
                ignored: false,
            },
            SpellingError {
                index: 2,
                word: "SUPERGRAF".to_string(),
                bbox: BBox::new(10.0, 60.0, 90.0, 80.0),
                quad: [(10.0, 60.0), (90.0, 60.0), (90.0, 80.0), (10.0, 80.0)],
                line_text: "SUPERGRAF".to_string(),
                suggestions: Vec::new(),
                confidence: 0.99,
                verified_zoom: true,
                ignored: false,
            },
        ]);

        let ctx = egui::Context::default();
        let out = run_frame(&ctx, &mut app, Vec::new());
        let ignore_all_pos = find_first_text_center(&out, "Ignorar todas")
            .expect("Ignorar todas button should appear for repeated words");
        click_at(&ctx, &mut app, ignore_all_pos);

        assert_eq!(app.result.as_ref().unwrap().active_errors().len(), 0);

        let out2 = run_frame(&ctx, &mut app, Vec::new());
        let restore_pos = find_first_text_center(&out2, "Restaurar ignorados (2)")
            .expect("Restaurar ignorados button should appear");
        click_at(&ctx, &mut app, restore_pos);

        assert_eq!(app.result.as_ref().unwrap().active_errors().len(), 2);
    }

    #[test]
    fn test_add_to_dictionary_removes_errors_without_ignored_restore() {
        let mut app = new_test_app(vec![
            SpellingError {
                index: 1,
                word: "SUPERGRAF".to_string(),
                bbox: BBox::new(10.0, 10.0, 90.0, 30.0),
                quad: [(10.0, 10.0), (90.0, 10.0), (90.0, 30.0), (10.0, 30.0)],
                line_text: "SUPERGRAF".to_string(),
                suggestions: Vec::new(),
                confidence: 0.99,
                verified_zoom: true,
                ignored: false,
            },
            SpellingError {
                index: 2,
                word: "supergraf".to_string(),
                bbox: BBox::new(10.0, 60.0, 90.0, 80.0),
                quad: [(10.0, 60.0), (90.0, 60.0), (90.0, 80.0), (10.0, 80.0)],
                line_text: "supergraf".to_string(),
                suggestions: Vec::new(),
                confidence: 0.99,
                verified_zoom: true,
                ignored: false,
            },
        ]);

        let ctx = egui::Context::default();
        let out = run_frame(&ctx, &mut app, Vec::new());
        let dict_pos = find_first_text_center(&out, "+ Dicionário")
            .expect("+ Dicionário button should be rendered");
        click_at(&ctx, &mut app, dict_pos);

        let res = app.result.as_ref().unwrap();
        assert!(res.errors.is_empty(), "Added dictionary word should be removed from errors");

        let out2 = run_frame(&ctx, &mut app, Vec::new());
        assert!(
            find_first_text_center(&out2, "Restaurar ignorados").is_none(),
            "Restaurar ignorados should not appear for words added to dictionary"
        );
    }

    #[test]
    fn test_expired_copied_timers_cleared() {
        let mut app = new_test_app(Vec::new());
        let past = Instant::now() - Duration::from_secs(1);
        app.copied_chip = Some((1, "Promoção".to_string(), past));
        app.copied_all_until = Some(past);
        app.copied_report_until = Some(past);
        app.copied_marked_until = Some(past);

        app.clear_expired_timers(Instant::now());

        assert!(app.copied_chip.is_none());
        assert!(app.copied_all_until.is_none());
        assert!(app.copied_report_until.is_none());
        assert!(app.copied_marked_until.is_none());
    }
}
