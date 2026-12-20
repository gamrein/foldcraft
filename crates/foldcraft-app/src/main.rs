#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]
#![allow(clippy::too_many_lines)]

//! Native cross-platform desktop entry point for FoldCraft (Windows, macOS, Linux).
//!
//! Uses `eframe` 0.37 with its default `wgpu` GPU backend (DirectX 12 on Windows,
//! Metal on macOS, Vulkan on Linux).

mod app;
mod icons;
mod painter;

use std::path::PathBuf;

use eframe::egui;

use crate::app::FoldCraftApp;

fn main() -> eframe::Result {
    let initial_file = std::env::args().nth(1).map(PathBuf::from);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("FoldCraft — 3D→2D Papercraft")
            .with_inner_size(egui::vec2(1400.0, 860.0))
            .with_min_inner_size(egui::vec2(840.0, 520.0)),
        ..Default::default()
    };

    eframe::run_native(
        "FoldCraft",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            Ok(Box::new(FoldCraftApp::new(initial_file.as_deref())))
        }),
    )
}
