#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::Arc;

use antitext::ui::AntiTextApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    let initial_image = std::env::args_os().nth(1).map(PathBuf::from);

    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1240.0, 800.0])
        .with_min_inner_size([920.0, 620.0]);

    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")) {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "AntiText — Revisor Ortográfico de Imagens",
        options,
        Box::new(|cc| Ok(Box::new(AntiTextApp::new(cc, initial_image)))),
    )
}
