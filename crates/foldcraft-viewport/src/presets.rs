//! Built-in and user-defined unfolding presets (saved alongside FoldCraft's config files).

use std::fs;
use std::path::Path;

use foldcraft_core::{FlapSideRule, UnfoldConfig, UnfoldStrategy};

/// Named bundle of unfolding parameters matching the *Streifen & Abwicklung* sidebar panel.
#[derive(Debug, Clone, PartialEq)]
pub struct UnfoldPreset {
    pub name: String,
    pub builtin: bool,
    pub strategy: UnfoldStrategy,
    pub side_rule: FlapSideRule,
    pub max_bend_deg: f64,
    pub min_strip_width_mm: f64,
    pub small_island_max_mm: f64,
    pub small_island_max_cells: usize,
    pub flat_angle_threshold_deg: f64,
    pub auto_align_islands: bool,
}

impl UnfoldPreset {
    /// Captures the relevant unfolding fields from an active `UnfoldConfig`.
    pub fn from_config(name: impl Into<String>, config: &UnfoldConfig) -> Self {
        Self {
            name: sanitize_preset_name(&name.into()),
            builtin: false,
            strategy: config.strategy,
            side_rule: config.flaps.side_rule,
            max_bend_deg: config.strip_max_bend_deg,
            min_strip_width_mm: config.min_strip_width_mm,
            small_island_max_mm: config.small_island_max_mm,
            small_island_max_cells: config.small_island_max_cells,
            flat_angle_threshold_deg: config.flat_angle_threshold_deg,
            auto_align_islands: config.auto_align_islands,
        }
    }

    /// Writes this preset's parameters into `config` (keeping scale, page size, margins, and flap shape intact).
    pub fn apply_to(&self, config: &mut UnfoldConfig) {
        config.strategy = self.strategy;
        config.flaps.side_rule = self.side_rule;
        config.strip_max_bend_deg = self.max_bend_deg.clamp(0.0, 180.0);
        config.min_strip_width_mm = self.min_strip_width_mm.clamp(0.0, 100.0);
        config.small_island_max_mm = self.small_island_max_mm.clamp(0.0, 200.0);
        config.small_island_max_cells = self.small_island_max_cells.min(128);
        config.flat_angle_threshold_deg = self.flat_angle_threshold_deg.clamp(0.1, 45.0);
        config.auto_align_islands = self.auto_align_islands;
    }

    /// Returns `true` when all parameters match `config` (within small floating-point tolerance).
    pub fn matches_config(&self, config: &UnfoldConfig) -> bool {
        self.strategy == config.strategy
            && self.side_rule == config.flaps.side_rule
            && (self.max_bend_deg - config.strip_max_bend_deg).abs() < 1e-2
            && (self.min_strip_width_mm - config.min_strip_width_mm).abs() < 1e-2
            && (self.small_island_max_mm - config.small_island_max_mm).abs() < 1e-2
            && self.small_island_max_cells == config.small_island_max_cells
            && (self.flat_angle_threshold_deg - config.flat_angle_threshold_deg).abs() < 1e-2
            && self.auto_align_islands == config.auto_align_islands
    }
}

/// Cleans user input into a safe single-line preset name (strips tabs/newlines and trims whitespace).
pub fn sanitize_preset_name(raw: &str) -> String {
    raw.replace(['\t', '\r', '\n'], " ").trim().to_string()
}

/// Curated built-in presets modeled after CraftPrep's domain categories.
#[must_use]
pub fn builtin_unfold_presets() -> Vec<UnfoldPreset> {
    vec![
        UnfoldPreset {
            name: "Architektur (Kompakt)".to_string(),
            builtin: true,
            strategy: UnfoldStrategy::Compact,
            side_rule: FlapSideRule::Auto,
            max_bend_deg: 25.0,
            min_strip_width_mm: 8.0,
            small_island_max_mm: 25.0,
            small_island_max_cells: 12,
            flat_angle_threshold_deg: 1.5,
            auto_align_islands: true,
        },
        UnfoldPreset {
            name: "Organisch / Low-Poly".to_string(),
            builtin: true,
            strategy: UnfoldStrategy::Strips,
            side_rule: FlapSideRule::OneSideTop,
            max_bend_deg: 40.0,
            min_strip_width_mm: 12.0,
            small_island_max_mm: 30.0,
            small_island_max_cells: 16,
            flat_angle_threshold_deg: 2.0,
            auto_align_islands: true,
        },
        UnfoldPreset {
            name: "Schiff / Fahrzeug (Ringe X)".to_string(),
            builtin: true,
            strategy: UnfoldStrategy::RingsX,
            side_rule: FlapSideRule::OneSideTop,
            max_bend_deg: 35.0,
            min_strip_width_mm: 18.0,
            small_island_max_mm: 40.0,
            small_island_max_cells: 20,
            flat_angle_threshold_deg: 1.5,
            auto_align_islands: true,
        },
        UnfoldPreset {
            name: "Turm / Figur (Ringe Z)".to_string(),
            builtin: true,
            strategy: UnfoldStrategy::RingsZ,
            side_rule: FlapSideRule::OneSideTop,
            max_bend_deg: 35.0,
            min_strip_width_mm: 14.0,
            small_island_max_mm: 30.0,
            small_island_max_cells: 16,
            flat_angle_threshold_deg: 1.5,
            auto_align_islands: true,
        },
        UnfoldPreset {
            name: "Gerade Streifen (Exakt)".to_string(),
            builtin: true,
            strategy: UnfoldStrategy::Strips,
            side_rule: FlapSideRule::OneSideTop,
            max_bend_deg: 15.0,
            min_strip_width_mm: 8.0,
            small_island_max_mm: 0.0,
            small_island_max_cells: 0,
            flat_angle_threshold_deg: 1.0,
            auto_align_islands: true,
        },
    ]
}

/// Loads user-saved presets from a simple tab-separated file (silently ignores malformed lines).
pub fn load_custom_presets_from_path(path: &Path) -> Vec<UnfoldPreset> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 9 {
            continue;
        }
        let name = sanitize_preset_name(cols[0]);
        if name.is_empty() {
            continue;
        }
        let Some(strategy) = UnfoldStrategy::from_str_opt(cols[1]) else {
            continue;
        };
        let Some(side_rule) = FlapSideRule::from_str_opt(cols[2]) else {
            continue;
        };
        let Ok(max_bend_deg) = cols[3].parse::<f64>() else {
            continue;
        };
        let Ok(min_strip_width_mm) = cols[4].parse::<f64>() else {
            continue;
        };
        let Ok(small_island_max_mm) = cols[5].parse::<f64>() else {
            continue;
        };
        let Ok(small_island_max_cells) = cols[6].parse::<usize>() else {
            continue;
        };
        let Ok(flat_angle_threshold_deg) = cols[7].parse::<f64>() else {
            continue;
        };
        let auto_align_islands = cols[8] != "0";

        out.push(UnfoldPreset {
            name,
            builtin: false,
            strategy,
            side_rule,
            max_bend_deg: max_bend_deg.clamp(0.0, 180.0),
            min_strip_width_mm: min_strip_width_mm.clamp(0.0, 100.0),
            small_island_max_mm: small_island_max_mm.clamp(0.0, 200.0),
            small_island_max_cells: small_island_max_cells.min(128),
            flat_angle_threshold_deg: flat_angle_threshold_deg.clamp(0.1, 45.0),
            auto_align_islands,
        });
    }
    out
}

/// Saves user-defined presets to disk as a UTF-8 tab-separated file.
pub fn save_custom_presets_to_path(path: &Path, presets: &[UnfoldPreset]) -> std::io::Result<()> {
    use std::fmt::Write as _;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut out = String::from(
        "# CraftPrep/FoldCraft custom unfold presets (name, strategy, side, bend, min_w, small_mm, small_cells, flat_deg, auto_align)\n",
    );
    for p in presets {
        if p.builtin {
            continue;
        }
        let name = sanitize_preset_name(&p.name);
        if name.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}\t{}",
            name,
            p.strategy.as_str(),
            p.side_rule.as_str(),
            p.max_bend_deg.clamp(0.0, 180.0),
            p.min_strip_width_mm.clamp(0.0, 100.0),
            p.small_island_max_mm.clamp(0.0, 200.0),
            p.small_island_max_cells.min(128),
            p.flat_angle_threshold_deg.clamp(0.1, 45.0),
            u8::from(p.auto_align_islands),
        );
    }
    fs::write(path, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_presets_roundtrip_and_apply_to_config() {
        let dir = std::env::temp_dir().join(format!("foldcraft_presets_test_{}", std::process::id()));
        let path = dir.join("unfold_presets.txt");
        let preset = UnfoldPreset {
            name: "Meine Titanic".to_string(),
            builtin: false,
            strategy: UnfoldStrategy::RingsX,
            side_rule: FlapSideRule::OneSideTop,
            max_bend_deg: 42.5,
            min_strip_width_mm: 16.0,
            small_island_max_mm: 38.0,
            small_island_max_cells: 18,
            flat_angle_threshold_deg: 2.5,
            auto_align_islands: false,
        };
        save_custom_presets_to_path(&path, std::slice::from_ref(&preset)).expect("save");
        let loaded = load_custom_presets_from_path(&path);
        assert_eq!(loaded, vec![preset.clone()]);

        let mut cfg = UnfoldConfig::default();
        preset.apply_to(&mut cfg);
        assert!(preset.matches_config(&cfg));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn builtins_have_unique_names_and_valid_ranges() {
        let builtins = builtin_unfold_presets();
        assert!(builtins.len() >= 4);
        let mut names = std::collections::BTreeSet::new();
        for p in &builtins {
            assert!(p.builtin);
            assert!(names.insert(p.name.as_str()));
            assert!((0.0..=180.0).contains(&p.max_bend_deg));
            assert!((0.0..=100.0).contains(&p.min_strip_width_mm));
            assert!((0.0..=200.0).contains(&p.small_island_max_mm));
            assert!((0.1..=45.0).contains(&p.flat_angle_threshold_deg));
        }
    }
}
