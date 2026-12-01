use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText,
    Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use image::{DynamicImage, RgbImage, RgbaImage};

use crate::analyzer::{ImageSpellAnalyzer, export_annotated_image};
use crate::models::{
    AnalysisResult, BBox, expand_quad, point_in_quad, quad_dist, quad_is_tilted, resolve_assets_dir,
};
use crate::preprocess::{load_image_rgb, normalize_dynamic_image};

const SUPPORTED_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"];

#[derive(Clone)]
enum PendingSource {
    Path(PathBuf),
    Image { rgb: RgbImage, label: String },
}

enum WorkerEvent {
    WarmupDone(Result<Arc<ImageSpellAnalyzer>, String>),
    Progress { job_id: u64, pct: f32, msg: String },
    AnalysisDone { job_id: u64, result: Result<AnalysisResult, String> },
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
    texture: Option<TextureHandle>,

    result: Option<AnalysisResult>,
    analyzing: bool,
    progress_pct: f32,
    progress_msg: String,
    status_footer: String,
    job_counter: u64,
    pending_after_warmup: Option<PendingSource>,

    // Viewer pan/zoom state
    zoom: f32,
    pan: Vec2,
    fit_requested: bool,
    selected_error: Option<usize>,
    scroll_to_error: Option<usize>,
    show_all_regions: bool,

    // Right panel & dictionary modal
    active_tab: RightTab,
    copied_chip: Option<(usize, String, Instant)>,
    copied_all_until: Option<Instant>,
    dict_modal_open: bool,
    dict_input: String,
    dict_changed: bool,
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

        let pending_after_warmup = initial_image.map(PendingSource::Path);

        Self {
            analyzer: None,
            warmup_error: None,
            rx,
            tx,
            current_rgb: None,
            current_path: None,
            current_label: String::new(),
            texture: None,
            result: None,
            analyzing: false,
            progress_pct: 0.0,
            progress_msg: String::new(),
            status_footer: "Carregando motor de alta precisão e dicionário PT-BR...".to_string(),
            job_counter: 0,
            pending_after_warmup,
            zoom: 1.0,
            pan: Vec2::ZERO,
            fit_requested: true,
            selected_error: None,
            scroll_to_error: None,
            show_all_regions: false,
            active_tab: RightTab::Errors,
            copied_chip: None,
            copied_all_until: None,
            dict_modal_open: false,
            dict_input: String::new(),
            dict_changed: false,
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                WorkerEvent::WarmupDone(res) => match res {
                    Ok(analyzer) => {
                        self.analyzer = Some(analyzer);
                        self.status_footer =
                            "Motor de alta precisão e dicionário PT-BR prontos.".to_string();
                        if let Some(pending) = self.pending_after_warmup.take() {
                            match pending {
                                PendingSource::Path(p) => self.load_and_analyze_path(ctx, p),
                                PendingSource::Image { rgb, label } => {
                                    self.load_and_analyze_rgb(ctx, rgb, None, label)
                                }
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
            }
        }
    }

    fn open_image_dialog(&mut self, ctx: &egui::Context) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Imagens", SUPPORTED_EXTS)
            .pick_file()
        {
            self.load_and_analyze_path(ctx, path);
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
            self.load_and_analyze_rgb(ctx, rgb, None, "Imagem colada".to_string());
            return;
        }

        if let Ok(text) = cb.get_text() {
            let trimmed = text.trim().trim_matches('"');
            let p = PathBuf::from(trimmed);
            if p.is_file() && is_supported_image(&p) {
                self.load_and_analyze_path(ctx, p);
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
        let color_img = ColorImage::from_rgb([w as usize, h as usize], rgb.as_raw());
        self.texture = Some(ctx.load_texture("antitext_image", color_img, TextureOptions::LINEAR));
        self.current_rgb = Some(rgb.clone());
        self.current_path = path.clone();
        self.current_label = label.clone();
        self.result = None;
        self.selected_error = None;
        self.fit_requested = true;

        if self.analyzer.is_none() {
            self.pending_after_warmup = Some(match path {
                Some(p) => PendingSource::Path(p),
                None => PendingSource::Image { rgb, label },
            });
            self.status_footer = "Aguardando carregamento do motor de OCR...".to_string();
            return;
        }

        self.start_analysis(ctx);
    }

    fn start_analysis(&mut self, ctx: &egui::Context) {
        let Some(analyzer) = self.analyzer.clone() else {
            return;
        };
        let Some(rgb) = self.current_rgb.clone() else {
            return;
        };

        self.job_counter += 1;
        let job_id = self.job_counter;
        self.analyzing = true;
        self.progress_pct = 0.05;
        self.progress_msg = "Iniciando análise...".to_string();
        self.status_footer = format!("Analisando: {}...", self.current_label);

        let tx = self.tx.clone();
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let res = analyzer
                .analyze_rgb(&rgb, |pct, msg| {
                    let _ = tx.send(WorkerEvent::Progress {
                        job_id,
                        pct,
                        msg: msg.to_string(),
                    });
                    ctx_bg.request_repaint();
                })
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(WorkerEvent::AnalysisDone { job_id, result: res });
            ctx_bg.request_repaint();
        });
    }

    fn export_marked(&mut self) {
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
            match export_annotated_image(rgb, &res.errors, &out) {
                Ok(()) => {
                    self.status_footer = format!("Imagem marcada salva em: {}", out.display());
                }
                Err(err) => {
                    self.status_footer = format!("Erro ao exportar imagem: {err}");
                }
            }
        }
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

        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            let path = f.path();
            if is_supported_image(path) {
                self.load_and_analyze_path(ctx, path.to_path_buf());
                break;
            }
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
                        .on_hover_text("Selecionar imagem do computador (Ctrl+O)")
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
                            self.current_rgb.is_some() && !self.analyzing,
                            egui::Button::new("Reanalisar").min_size(Vec2::new(90.0, 30.0)),
                        )
                        .on_hover_text("Analisar novamente (F5)")
                        .clicked()
                    {
                        self.start_analysis(&ctx);
                    }

                    if ui
                        .add_enabled(
                            self.current_rgb.is_some() && self.result.is_some(),
                            egui::Button::new("Salvar Marcada").min_size(Vec2::new(115.0, 30.0)),
                        )
                        .on_hover_text("Exportar imagem com os erros destacados")
                        .clicked()
                    {
                        self.export_marked();
                    }

                    ui.separator();
                    ui.checkbox(&mut self.show_all_regions, "Mostrar textos")
                        .on_hover_text("Exibir contorno azul em todos os textos identificados");

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                self.analyzer.is_some(),
                                egui::Button::new("Meu Dicionário").min_size(Vec2::new(118.0, 30.0)),
                            )
                            .on_hover_text("Gerenciar palavras personalizadas aceitas sempre")
                            .clicked()
                        {
                            self.dict_modal_open = true;
                        }
                    });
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
                "Abra, arraste ou cole (Ctrl+V) uma imagem para verificar a ortografia em português."
                    .to_string(),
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

        let active: Vec<_> = res
            .errors
            .iter()
            .filter(|e| !e.ignored)
            .cloned()
            .collect();

        if active.is_empty() {
            let (title, desc, color) = if res.regions.is_empty() {
                (
                    "Nenhum texto detectado",
                    "Nenhuma palavra legível foi encontrada nesta imagem.",
                    Color32::from_rgb(51, 65, 85),
                )
            } else {
                (
                    "Tudo certo com a ortografia!",
                    "Todas as palavras identificadas na imagem estão corretas em português.",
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
            return;
        }

        let mut ignore_idx: Option<usize> = None;
        let mut dict_word: Option<String> = None;
        let mut focus_target: Option<(usize, BBox)> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 10.0;
                for err in &active {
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
                                                            .fill(Color32::from_rgb(248, 250, 252)),
                                                        )
                                                        .on_hover_text(format!(
                                                            "Adicionar '{}' ao Meu Dicionário permanentemente",
                                                            err.word
                                                        ))
                                                        .clicked()
                                                    {
                                                        dict_word = Some(err.word.clone());
                                                    }

                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("Ignorar").size(11.5),
                                                            )
                                                            .fill(Color32::from_rgb(248, 250, 252)),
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
                                        let line_preview = if err.line_text.chars().count() > 90 {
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
                                                        .color(Color32::from_rgb(148, 163, 184)),
                                                );
                                            } else {
                                                ui.label(
                                                    RichText::new("Sugestões:")
                                                        .size(12.0)
                                                        .strong()
                                                        .color(Color32::from_rgb(71, 85, 105)),
                                                );
                                                for sug in err.suggestions.iter().take(4) {
                                                    let is_copied =
                                                        self.copied_chip.as_ref().is_some_and(
                                                            |(idx, w, until)| {
                                                                *idx == err.index
                                                                    && w == sug
                                                                    && Instant::now() < *until
                                                            },
                                                        );
                                                    let label = if is_copied {
                                                        format!("✓ {sug}")
                                                    } else {
                                                        sug.clone()
                                                    };
                                                    let chip = egui::Button::new(
                                                        RichText::new(label)
                                                            .size(12.0)
                                                            .strong()
                                                            .color(Color32::from_rgb(22, 101, 52)),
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
                                                        if let Ok(mut cb) =
                                                            arboard::Clipboard::new()
                                                        {
                                                            let _ = cb.set_text(sug.clone());
                                                        }
                                                        self.copied_chip = Some((
                                                            err.index,
                                                            sug.clone(),
                                                            Instant::now()
                                                                + std::time::Duration::from_millis(
                                                                    1200,
                                                                ),
                                                        ));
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

                    if card_resp.clicked() && ignore_idx.is_none() && dict_word.is_none() {
                        focus_target = Some((err.index, err.bbox));
                    }
                }
            });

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

        if let Some(word) = dict_word {
            if let Some(analyzer) = &self.analyzer {
                analyzer.spellchecker.add_user_word(&word);
            }
            if let Some(res) = &mut self.result {
                let target = word.to_lowercase();
                for e in &mut res.errors {
                    if e.word.to_lowercase() == target {
                        e.ignored = true;
                        if self.selected_error == Some(e.index) {
                            self.selected_error = None;
                        }
                    }
                }
            }
            self.status_footer = format!("'{word}' adicionado ao Meu Dicionário.");
        }

        if let Some((idx, bbox)) = focus_target {
            self.selected_error = Some(idx);
            self.focus_on_bbox(&bbox);
        }
    }

    fn draw_extracted_text_tab(&mut self, ui: &mut egui::Ui) {
        let mut text = self
            .result
            .as_ref()
            .map(|r| r.extracted_text.clone())
            .unwrap_or_default();

        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                let is_copied = self
                    .copied_all_until
                    .is_some_and(|until| Instant::now() < until);
                let label = if is_copied {
                    "✓ Texto copiado!"
                } else {
                    "Copiar todo o texto"
                };
                if ui
                    .add_enabled(!text.trim().is_empty(), egui::Button::new(label))
                    .clicked()
                    && let Ok(mut cb) = arboard::Clipboard::new()
                {
                    let _ = cb.set_text(text.clone());
                    self.copied_all_until =
                        Some(Instant::now() + std::time::Duration::from_millis(1400));
                }
            });
        });
        ui.add_space(6.0);

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_sized(
                    ui.available_size(),
                    egui::TextEdit::multiline(&mut text)
                        .desired_width(f32::INFINITY)
                        .interactive(true),
                );
            });
    }

    fn focus_on_bbox(&mut self, bbox: &BBox) {
        let Some(tex) = &self.texture else {
            return;
        };
        let img_size = tex.size_vec2();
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

                let Some(tex) = self.texture.clone() else {
                    // Empty drop-zone placeholder
                    let card_w = avail.width().min(440.0).max(280.0);
                    let card_h = avail.height().min(250.0).max(190.0);
                    let card_rect = Rect::from_center_size(avail.center(), Vec2::new(card_w, card_h));

                    let resp = ui.allocate_rect(card_rect, Sense::click());
                    let hovered = resp.hovered();
                    let stroke_col = if hovered {
                        Color32::from_rgb(37, 99, 235)
                    } else {
                        Color32::from_rgb(148, 163, 184)
                    };
                    let fill_col = if hovered {
                        Color32::from_rgb(248, 250, 252)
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
                        "Arraste uma imagem aqui",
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

                let img_size = tex.size_vec2();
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
                let pointer_click_pos = if canvas_resp.clicked() {
                    ctx.input(|i| i.pointer.interact_pos())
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

                        let (badge_center, box_hit) = if quad_is_tilted(&err.quad) {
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
                                (top_pt.0 - badge_r * 0.35).max(avail.left() + badge_r),
                                (top_pt.1 - badge_r * 0.55).max(avail.top() + badge_r),
                            );
                            let hit = pointer_click_pos.is_some_and(|pos| {
                                let hit_quad = expand_quad(screen_quad, 4.0, 4.0);
                                point_in_quad((pos.x, pos.y), &hit_quad)
                            });
                            (bc, hit)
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
                                (screen_rect.left() - badge_r * 0.35).max(avail.left() + badge_r),
                                (screen_rect.top() - badge_r * 0.55).max(avail.top() + badge_r),
                            );
                            let hit = pointer_click_pos
                                .is_some_and(|pos| screen_rect.expand(4.0).contains(pos));
                            (bc, hit)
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
                            if box_hit || badge_hit {
                                clicked_error = Some(err.index);
                            }
                        }
                    }
                }

                if let Some(idx) = clicked_error {
                    self.selected_error = Some(idx);
                    self.scroll_to_error = Some(idx);
                    self.active_tab = RightTab::Errors;
                }

                // Floating zoom controls at bottom-right of canvas
                let zoom_bar_pos = Pos2::new(avail.right() - 185.0, avail.bottom() - 48.0);
                egui::Area::new(ui.make_persistent_id("zoom_controls"))
                    .fixed_pos(zoom_bar_pos)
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
                                        self.zoom = (self.zoom * 0.8).clamp(0.06, 12.0);
                                    }
                                    if ui.button("100%").clicked() {
                                        self.zoom = 1.0;
                                        self.pan = Vec2::ZERO;
                                    }
                                    if ui.button("Ajustar").clicked() {
                                        self.fit_requested = true;
                                    }
                                    if ui.button(" + ").clicked() {
                                        self.zoom = (self.zoom * 1.25).clamp(0.06, 12.0);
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
                        analyzer.spellchecker.add_user_word(&self.dict_input);
                        self.dict_input.clear();
                        self.dict_changed = true;
                    }
                });

                ui.add_space(8.0);
                ui.separator();

                let words = analyzer.spellchecker.get_user_words();
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        if words.is_empty() {
                            ui.label(
                                RichText::new("Nenhuma palavra personalizada cadastrada ainda.")
                                    .italics()
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        } else {
                            for w in words {
                                ui.horizontal(|ui| {
                                    ui.label(&w);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if ui.small_button("Remover").clicked() {
                                                analyzer.spellchecker.remove_user_word(&w);
                                                self.dict_changed = true;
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

        self.dict_modal_open = open && !close_now;
        if !self.dict_modal_open && self.dict_changed {
            self.dict_changed = false;
            if self.current_rgb.is_some() {
                self.start_analysis(ctx);
            }
        }
    }
}

impl eframe::App for AntiTextApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker(&ctx);
        self.handle_global_shortcuts_and_drops(&ctx);

        self.draw_toolbar(ui);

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

        if self.analyzing || self.copied_chip.is_some() || self.copied_all_until.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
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
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(420.0, 600.0)));
        input.events = events;
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| app.draw_errors_tab(ui));
        });
        out.textures_delta.clear();
        out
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
        let (tx, rx) = mpsc::channel();
        let mut app = AntiTextApp {
            analyzer: None,
            warmup_error: None,
            rx,
            tx,
            current_rgb: None,
            current_path: None,
            current_label: String::new(),
            texture: None,
            result: Some(AnalysisResult {
                image_width: 800,
                image_height: 600,
                regions: Vec::new(),
                errors: vec![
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
                ],
                total_words_checked: 8,
                elapsed_seconds: 0.5,
                extracted_text: String::new(),
            }),
            analyzing: false,
            progress_pct: 1.0,
            progress_msg: String::new(),
            status_footer: String::new(),
            job_counter: 0,
            pending_after_warmup: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            fit_requested: false,
            selected_error: None,
            scroll_to_error: None,
            show_all_regions: false,
            active_tab: RightTab::Errors,
            copied_chip: None,
            copied_all_until: None,
            dict_modal_open: false,
            dict_input: String::new(),
            dict_changed: false,
        };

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
}
