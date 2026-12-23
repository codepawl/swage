//! Monochrome Telemetry terminal UI built on `indicatif`, semantic ANSI tones,
//! and native `OSC 9;4` taskbar/tab progress reporting.
//!
//! All live progress renders strictly on `stderr` and stays completely disabled when
//! `stderr` is not a TTY, `SWAGE_NO_UI=1`, or `TERM=dumb`. Machine-readable JSON on
//! `stdout` stays untouched whenever `--json` is passed or `stdout` is piped.

use std::fs::{self, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use console::{style, Style};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use serde_json::Value;

use crate::memory_plan::{FitReport, PlanReport};

const BAR_CHARS_HAIRLINE: &str = "━╸━";
const BAR_CHARS_ASCII: &str = "=> ";
const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusTone {
    Active,
    Improved,
    Warning,
    Error,
}

impl StatusTone {
    fn bar_color(self) -> &'static str {
        match self {
            Self::Active => "cyan",
            Self::Improved => "green",
            Self::Warning => "yellow",
            Self::Error => "red",
        }
    }

    fn osc_state(self) -> u8 {
        match self {
            Self::Active | Self::Improved => 1,
            Self::Warning => 4,
            Self::Error => 2,
        }
    }

    fn label_style(self) -> Style {
        if !color_enabled() {
            return Style::new();
        }
        match self {
            Self::Active => Style::new().cyan().bold(),
            Self::Improved => Style::new().green().bold(),
            Self::Warning => Style::new().yellow().bold(),
            Self::Error => Style::new().red().bold(),
        }
    }
}

fn env_is_one(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

pub fn force_ui() -> bool {
    env_is_one("SWAGE_FORCE_UI")
}

pub fn ui_enabled() -> bool {
    if env_is_one("SWAGE_NO_UI") {
        return false;
    }
    if std::env::var("TERM").as_deref() == Ok("dumb") {
        return false;
    }
    force_ui() || io::stderr().is_terminal()
}

pub fn color_enabled() -> bool {
    if !ui_enabled() {
        return false;
    }
    match std::env::var_os("NO_COLOR") {
        Some(value) => value.is_empty(),
        None => true,
    }
}

pub fn pretty_stdout_enabled(json_flag: bool) -> bool {
    if json_flag || !ui_enabled() {
        return false;
    }
    force_ui() || io::stdout().is_terminal()
}

pub fn apply_force_colors_if_requested() {
    if force_ui() && color_enabled() {
        console::set_colors_enabled(true);
        console::set_colors_enabled_stderr(true);
    }
}

pub fn format_osc_progress(state: u8, percent: u8) -> String {
    let clamped = percent.min(100);
    format!("\x1b]9;4;{state};{clamped}\x1b\\")
}

pub struct OscProgress {
    enabled: bool,
    last_sent: Option<(u8, u8)>,
}

impl OscProgress {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            last_sent: None,
        }
    }

    pub fn set(&mut self, state: u8, percent: u8) {
        if !self.enabled {
            return;
        }
        let clamped = percent.min(100);
        if self.last_sent == Some((state, clamped)) {
            return;
        }
        self.last_sent = Some((state, clamped));
        let sequence = format_osc_progress(state, clamped);
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(sequence.as_bytes());
        let _ = stderr.flush();
    }

    pub fn clear(&mut self) {
        if !self.enabled || self.last_sent.is_none() || self.last_sent == Some((0, 0)) {
            return;
        }
        self.last_sent = Some((0, 0));
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(format_osc_progress(0, 0).as_bytes());
        let _ = stderr.flush();
    }
}

impl Drop for OscProgress {
    fn drop(&mut self) {
        self.clear();
    }
}

fn bar_chars() -> &'static str {
    if color_enabled() {
        BAR_CHARS_HAIRLINE
    } else {
        BAR_CHARS_ASCII
    }
}

fn download_style(tone: StatusTone) -> ProgressStyle {
    let color = tone.bar_color();
    let template = if color_enabled() {
        format!(
            "{{prefix:.{color}.bold}} {{msg}}  {{bar:26.{color}/white.dim}} {{percent:>3}}%  {{bytes}}/{{total_bytes}}  {{bytes_per_sec}}  {{eta_label}}"
        )
    } else {
        "{prefix} {msg}  {bar:26} {percent:>3}%  {bytes}/{total_bytes}  {bytes_per_sec}  {eta_label}"
            .to_string()
    };
    let template = template.replace("{eta_label}", "ETA {eta}");
    ProgressStyle::with_template(&template)
        .expect("valid download progress template")
        .progress_chars(bar_chars())
}

fn step_style(tone: StatusTone) -> ProgressStyle {
    let color = tone.bar_color();
    let template = if color_enabled() {
        format!(
            "{{prefix:.{color}.bold}} {{pos}}/{{len}}  {{bar:24.{color}/white.dim}} {{percent:>3}}%  {{msg}}  ETA {{eta}}"
        )
    } else {
        "{prefix} {pos}/{len}  {bar:24} {percent:>3}%  {msg}  ETA {eta}".to_string()
    };
    ProgressStyle::with_template(&template)
        .expect("valid step progress template")
        .progress_chars(bar_chars())
}

fn spinner_style() -> ProgressStyle {
    let template = if color_enabled() {
        "{spinner:.cyan.bold} {msg}"
    } else {
        "{spinner} {msg}"
    };
    ProgressStyle::with_template(template)
        .expect("valid spinner template")
        .tick_strings(SPINNER_FRAMES)
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GiB", value / GIB)
    } else if value >= MIB {
        format!("{:.1} MiB", value / MIB)
    } else if value >= KIB {
        format!("{:.1} KiB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_bytes_decimal(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1e9 {
        format!("{:.2} GB", value / 1e9)
    } else if value >= 1e6 {
        format!("{:.1} MB", value / 1e6)
    } else if value >= 1e3 {
        format!("{:.1} KB", value / 1e3)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_duration_short(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--".to_string();
    }
    let total = seconds.round() as u64;
    if total >= 3600 {
        format!("{}h{:02}m", total / 3600, (total % 3600) / 60)
    } else if total >= 60 {
        format!("{}m{:02}s", total / 60, total % 60)
    } else if seconds >= 10.0 {
        format!("{:.0}s", seconds)
    } else {
        format!("{:.1}s", seconds)
    }
}

fn render_static_bar(fraction: f64, width: usize, tone: StatusTone) -> String {
    let clamped = fraction.clamp(0.0, 1.0);
    let filled = (clamped * width as f64).round() as usize;
    let remaining = width.saturating_sub(filled);
    if color_enabled() {
        let filled_part = if filled > 1 {
            format!("{}╸", "━".repeat(filled - 1))
        } else if filled == 1 {
            "━".to_string()
        } else {
            String::new()
        };
        let empty_part = "━".repeat(remaining);
        let colored_fill = match tone {
            StatusTone::Active => style(filled_part).cyan().to_string(),
            StatusTone::Improved => style(filled_part).green().to_string(),
            StatusTone::Warning => style(filled_part).yellow().to_string(),
            StatusTone::Error => style(filled_part).red().to_string(),
        };
        format!("{colored_fill}{}", style(empty_part).white().dim())
    } else {
        let filled_part = "=".repeat(filled);
        let empty_part = " ".repeat(remaining);
        format!("[{filled_part}{empty_part}]")
    }
}

fn percent_from_counts(current: u64, total: u64) -> u8 {
    if total == 0 {
        return 0;
    }
    ((current.saturating_mul(100)) / total).min(100) as u8
}

fn styled_prefix(text: &str, tone: StatusTone) -> String {
    tone.label_style().apply_to(text).to_string()
}

fn styled_dim(text: &str) -> String {
    if color_enabled() {
        style(text).dim().to_string()
    } else {
        text.to_string()
    }
}

fn styled_bold(text: &str) -> String {
    if color_enabled() {
        style(text).bold().to_string()
    } else {
        text.to_string()
    }
}

pub struct DownloadProgress {
    bar: ProgressBar,
    osc: OscProgress,
    label: String,
    total_bytes: u64,
    interactive: bool,
    last_plain_report: u64,
    plain_step_bytes: u64,
    started: Instant,
}

impl DownloadProgress {
    pub fn new(label: &str, total_bytes: Option<u64>, plain_step_bytes: u64) -> Self {
        apply_force_colors_if_requested();
        let interactive = ui_enabled();
        let total = total_bytes.unwrap_or(0);
        let mut osc = OscProgress::new(interactive);
        let bar = if interactive {
            let progress = ProgressBar::with_draw_target(
                if total > 0 { Some(total) } else { None },
                ProgressDrawTarget::stderr_with_hz(8),
            );
            progress.set_style(if total > 0 {
                download_style(StatusTone::Active)
            } else {
                spinner_style()
            });
            progress.set_prefix("Downloading");
            progress.set_message(label.to_string());
            osc.set(if total > 0 { 1 } else { 3 }, 0);
            progress
        } else {
            ProgressBar::hidden()
        };
        Self {
            bar,
            osc,
            label: label.to_string(),
            total_bytes: total,
            interactive,
            last_plain_report: 0,
            plain_step_bytes: plain_step_bytes.max(1),
            started: Instant::now(),
        }
    }

    pub fn set_total(&mut self, total_bytes: u64) {
        self.total_bytes = total_bytes;
        if self.interactive && total_bytes > 0 {
            self.bar.set_length(total_bytes);
            self.bar.set_style(download_style(StatusTone::Active));
        }
    }

    pub fn set_position(&mut self, current: u64) {
        if self.interactive {
            self.bar.set_position(current);
            if self.total_bytes > 0 {
                self.osc.set(1, percent_from_counts(current, self.total_bytes));
            } else {
                self.osc.set(3, 0);
            }
            return;
        }
        if current >= self.last_plain_report.saturating_add(self.plain_step_bytes) {
            if self.total_bytes > 0 {
                let percent = (current as f64 * 100.0) / (self.total_bytes as f64);
                eprintln!(
                    "[download] {}: {percent:5.1}% ({} / {})",
                    self.label,
                    format_bytes_decimal(current),
                    format_bytes_decimal(self.total_bytes),
                );
            } else {
                eprintln!(
                    "[download] {}: {}",
                    self.label,
                    format_bytes_decimal(current),
                );
            }
            self.last_plain_report = current;
        }
    }

    pub fn set_warning(&mut self, message: &str) {
        if self.interactive {
            if self.total_bytes > 0 {
                self.bar.set_style(download_style(StatusTone::Warning));
            }
            self.bar.set_message(message.to_string());
            self.osc.set(4, percent_from_counts(self.bar.position(), self.total_bytes));
        } else {
            eprintln!("[download] {message}");
        }
    }

    pub fn set_active(&mut self) {
        if self.interactive && self.total_bytes > 0 {
            self.bar.set_style(download_style(StatusTone::Active));
            self.bar.set_message(self.label.clone());
            self.osc.set(1, percent_from_counts(self.bar.position(), self.total_bytes));
        }
    }

    pub fn finish_ok(&mut self, summary: &str) {
        let elapsed = format_duration_short(self.started.elapsed().as_secs_f64());
        if self.interactive {
            self.bar.finish_and_clear();
            let mark = if color_enabled() {
                style("✓").green().bold().to_string()
            } else {
                "ok".to_string()
            };
            eprintln!("{mark} {}  {}", styled_bold(&self.label), styled_dim(&format!("{summary}  {elapsed}")));
        } else {
            eprintln!("[download] {}: {summary} ({elapsed})", self.label);
        }
        self.osc.clear();
    }

    pub fn finish_err(&mut self, message: &str) {
        if self.interactive {
            self.bar.finish_and_clear();
            let mark = if color_enabled() {
                style("✗").red().bold().to_string()
            } else {
                "error".to_string()
            };
            eprintln!("{mark} {}  {message}", styled_prefix(&self.label, StatusTone::Error));
            self.osc.set(2, 100);
        } else {
            eprintln!("[download] {}: {message}", self.label);
        }
        self.osc.clear();
    }
}

pub struct StepProgress {
    bar: ProgressBar,
    osc: OscProgress,
    prefix: String,
    total_steps: u64,
    interactive: bool,
    current_tone: StatusTone,
}

impl StepProgress {
    pub fn new(prefix: &str, total_steps: usize) -> Self {
        apply_force_colors_if_requested();
        let interactive = ui_enabled();
        let total = total_steps.max(1) as u64;
        let mut osc = OscProgress::new(interactive);
        let bar = if interactive {
            let progress =
                ProgressBar::with_draw_target(Some(total), ProgressDrawTarget::stderr_with_hz(8));
            progress.set_style(step_style(StatusTone::Active));
            progress.set_prefix(prefix.to_string());
            osc.set(1, 0);
            progress
        } else {
            ProgressBar::hidden()
        };
        Self {
            bar,
            osc,
            prefix: prefix.to_string(),
            total_steps: total,
            interactive,
            current_tone: StatusTone::Active,
        }
    }

    pub fn is_interactive(&self) -> bool {
        self.interactive
    }

    pub fn set_status(&mut self, tone: StatusTone) {
        if !self.interactive {
            return;
        }
        if self.current_tone != tone {
            self.current_tone = tone;
            self.bar.set_style(step_style(tone));
        }
        let percent = percent_from_counts(self.bar.position(), self.total_steps);
        self.osc.set(tone.osc_state(), percent);
    }

    pub fn update(&mut self, step: usize, message: &str, tone: StatusTone) {
        if !self.interactive {
            return;
        }
        self.bar.set_position((step as u64).min(self.total_steps));
        self.bar.set_message(message.to_string());
        self.set_status(tone);
    }

    pub fn log_line(&self, line: &str) {
        if self.interactive {
            self.bar.println(line);
        } else {
            eprintln!("{line}");
        }
    }

    pub fn finish_summary(&mut self, summary: &str, tone: StatusTone) {
        if self.interactive {
            self.bar.finish_and_clear();
            let mark = match tone {
                StatusTone::Improved | StatusTone::Active => {
                    if color_enabled() {
                        style("✓").green().bold().to_string()
                    } else {
                        "ok".to_string()
                    }
                }
                StatusTone::Warning => {
                    if color_enabled() {
                        style("!").yellow().bold().to_string()
                    } else {
                        "warn".to_string()
                    }
                }
                StatusTone::Error => {
                    if color_enabled() {
                        style("✗").red().bold().to_string()
                    } else {
                        "error".to_string()
                    }
                }
            };
            eprintln!("{mark} {}  {summary}", styled_bold(&self.prefix));
        } else {
            eprintln!("[{}] {summary}", self.prefix.to_ascii_lowercase());
        }
        self.osc.clear();
    }

    #[cfg(test)]
    pub fn snapshot_line(&self, step: usize, message: &str, tone: StatusTone) -> String {
        let fraction = (step as f64) / (self.total_steps.max(1) as f64);
        let percent = percent_from_counts(step as u64, self.total_steps);
        format!(
            "{} {}/{}  {} {:>3}%  {}",
            styled_prefix(&self.prefix, tone),
            step,
            self.total_steps,
            render_static_bar(fraction, 24, tone),
            percent,
            message,
        )
    }
}

pub struct StageSpinner {
    bar: ProgressBar,
    osc: OscProgress,
    interactive: bool,
    started: Instant,
}

impl StageSpinner {
    pub fn new(message: &str) -> Self {
        apply_force_colors_if_requested();
        let interactive = ui_enabled();
        let mut osc = OscProgress::new(interactive);
        let bar = if interactive {
            let spinner =
                ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr_with_hz(8));
            spinner.set_style(spinner_style());
            spinner.set_message(message.to_string());
            spinner.enable_steady_tick(Duration::from_millis(100));
            osc.set(3, 0);
            spinner
        } else {
            ProgressBar::hidden()
        };
        Self {
            bar,
            osc,
            interactive,
            started: Instant::now(),
        }
    }

    pub fn finish_ok(&mut self, summary: &str) {
        let elapsed = format_duration_short(self.started.elapsed().as_secs_f64());
        if self.interactive {
            self.bar.finish_and_clear();
            let mark = if color_enabled() {
                style("✓").green().bold().to_string()
            } else {
                "ok".to_string()
            };
            eprintln!("{mark} {summary}  {}", styled_dim(&elapsed));
        }
        self.osc.clear();
    }

    pub fn finish_err(&mut self, message: &str) {
        if self.interactive {
            self.bar.finish_and_clear();
            let mark = if color_enabled() {
                style("✗").red().bold().to_string()
            } else {
                "error".to_string()
            };
            eprintln!("{mark} {}", styled_prefix(message, StatusTone::Error));
            self.osc.set(2, 100);
        }
        self.osc.clear();
    }
}

fn padded_dim(text: &str, width: usize) -> String {
    styled_dim(&format!("{text:<width$}"))
}

pub fn print_doctor_pretty(report: &Value) {
    apply_force_colors_if_requested();
    let ok = report["ok"].as_bool().unwrap_or(false);
    let badge = if ok {
        styled_prefix("OK", StatusTone::Improved)
    } else {
        styled_prefix("FAIL", StatusTone::Error)
    };
    let arch = report["architecture"].as_str().unwrap_or("unknown");
    let runtime = report["runtime"].as_i64().unwrap_or(0);
    let driver = report["driver"].as_i64().unwrap_or(0);
    let vendor = report["vendor_build"].as_bool().unwrap_or(false);
    let loss = report["loss"].as_f64().unwrap_or(0.0);
    let nf4_count = report["nf4_projections"].as_u64().unwrap_or(0);
    let divider = styled_dim("──────────────────────────────────────────────");
    println!("{}  {}", styled_bold("swage doctor"), badge);
    println!("{divider}");
    println!("  {} {}", padded_dim("GPU arch", 18), styled_bold(arch));
    println!("  {} CUDA {runtime}  {}", padded_dim("Runtime", 18), styled_dim(&format!("driver {driver}")));
    println!(
        "  {} {}",
        padded_dim("Attention build", 18),
        if vendor { "vendor (cuDNN/CUTLASS)" } else { "native FlashAttention" }
    );
    println!("  {} loss {loss:.4}  ({nf4_count} NF4 projections)", padded_dim("Smoke NF4 step", 18));
    println!("  {} python=false  torch=false", padded_dim("Zero-Python", 18));
}

fn print_plan_components(report: &PlanReport) {
    for (name, bytes) in &report.components_bytes {
        if *bytes == 0 {
            continue;
        }
        println!("  {} {:>10}", padded_dim(name, 24), format_bytes(*bytes));
    }
}

pub fn print_plan_pretty(base: &str, report: &PlanReport) {
    apply_force_colors_if_requested();
    let divider = styled_dim("──────────────────────────────────────────────────────");
    let fraction = if report.budget_bytes > 0 {
        report.estimated_bytes as f64 / report.budget_bytes as f64
    } else {
        0.0
    };
    let tone = if report.estimated_bytes <= report.budget_bytes {
        StatusTone::Improved
    } else {
        StatusTone::Error
    };
    println!("{}  {}", styled_bold("swage plan"), styled_dim(base));
    println!("{divider}");
    println!(
        "  {} {}  {} / {}",
        padded_dim("Estimated VRAM", 24),
        render_static_bar(fraction, 22, tone),
        styled_bold(&format_bytes(report.estimated_bytes)),
        styled_dim(&format_bytes(report.budget_bytes)),
    );
    if report.total_host_bytes > 0 {
        println!(
            "  {} {}",
            padded_dim("Host RAM", 24),
            styled_prefix(&format_bytes(report.total_host_bytes), StatusTone::Warning),
        );
    }
    println!(
        "  {} {}  {}",
        padded_dim("Trainable LoRA", 24),
        report.trainable,
        styled_dim(&format!("({})", report.targets.join(", "))),
    );
    println!("{divider}");
    print_plan_components(report);
}

pub fn print_autofit_pretty(base: &str, report: &FitReport) {
    apply_force_colors_if_requested();
    let divider = styled_dim("──────────────────────────────────────────────────────");
    let status = if report.fits {
        styled_prefix("FITS", StatusTone::Improved)
    } else {
        styled_prefix("UNFIT", StatusTone::Error)
    };
    let fraction = if report.vram_budget_bytes > 0 {
        report.plan.estimated_bytes as f64 / report.vram_budget_bytes as f64
    } else {
        0.0
    };
    let tone = if !report.fits {
        StatusTone::Error
    } else if fraction >= 0.88 {
        StatusTone::Warning
    } else {
        StatusTone::Improved
    };
    println!("{}  {}  {}", styled_bold("swage plan --fit"), status, styled_dim(base));
    println!("{divider}");
    println!(
        "  {} {}  {} / {}",
        padded_dim("VRAM budget", 24),
        render_static_bar(fraction, 22, tone),
        styled_bold(&format_bytes(report.plan.estimated_bytes)),
        styled_dim(&format_bytes(report.vram_budget_bytes)),
    );
    if let Some(ram_budget) = report.ram_budget_bytes {
        let ram_tone = if report.plan.total_host_bytes > 0 {
            StatusTone::Warning
        } else {
            StatusTone::Improved
        };
        println!(
            "  {} {}  {}",
            padded_dim("Host RAM", 24),
            styled_prefix(&format_bytes(report.plan.total_host_bytes), ram_tone),
            styled_dim(&format!("/ {}", format_bytes(ram_budget))),
        );
    }
    let rec = &report.recommended;
    println!(
        "  {} ckpt {}/{}  storage={}  host_emb={}  host_layers={}",
        padded_dim("Recommended", 24),
        rec.checkpoint_layers,
        rec.checkpoint_layers + rec.kept_layers,
        rec.activation_storage,
        rec.host_embeddings,
        rec.host_layers,
    );
    println!(
        "  {} {}  {}",
        padded_dim("Trainable LoRA", 24),
        report.plan.trainable,
        styled_dim(&format!("({})", rec.targets.join(", "))),
    );
    if let Some(ref advice) = report.advice {
        println!(
            "  {} {}",
            styled_prefix(&format!("{:<24}", "Advice"), StatusTone::Warning),
            advice
        );
    }
    println!("{divider}");
    print_plan_components(&report.plan);
}

pub fn print_chat_header(base: &str, model_kind: &str, template: &str, spec: &str, context: usize) {
    apply_force_colors_if_requested();
    let divider = styled_dim("──────────────────────────────────────────────");
    eprintln!("{}  {}", styled_bold("swage chat"), styled_prefix(base, StatusTone::Active));
    eprintln!(
        "  {}  {}  {}  {}",
        styled_dim(&format!("model={model_kind}")),
        styled_dim(&format!("template={template}")),
        styled_dim(&format!("spec={spec}")),
        styled_dim(&format!("ctx={context}")),
    );
    eprintln!("  {}", styled_dim("Commands: /reset, /stats, /quit"));
    eprintln!("{divider}");
}

pub fn print_chat_turn_footer(
    tokens: usize,
    tok_per_sec: f64,
    kv_len: usize,
    context: usize,
    spec_text: Option<&str>,
) {
    let mut parts = vec![
        format!("{tokens} tok"),
        format!("{tok_per_sec:.1} tok/s"),
    ];
    if let Some(spec) = spec_text {
        parts.push(spec.to_string());
    }
    parts.push(format!("kv {kv_len}/{context}"));
    eprintln!("{}", styled_dim(&format!("  {}", parts.join("   "))));
}

pub fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Append a single JSON telemetry line to `<output_dir>/metrics.jsonl`.
/// Failures are ignored intentionally so disk hiccups never abort a training run.
pub fn append_metric_jsonl(output_dir: &Path, row: &Value) {
    let Ok(line) = serde_json::to_string(row) else {
        return;
    };
    if let Err(_) = fs::create_dir_all(output_dir) {
        return;
    }
    let path = output_dir.join("metrics.jsonl");
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{line}");
    }
}

pub fn print_serve_header(
    bind_address: &str,
    model_id: &str,
    template: &str,
    tool_format: &str,
    speculative: &str,
    context_length: usize,
    max_queue: usize,
    auth: &str,
    ui_enabled: bool,
) {
    apply_force_colors_if_requested();
    let divider = styled_dim("──────────────────────────────────────────────");
    eprintln!(
        "{}  {}  {}",
        styled_bold("swage serve"),
        styled_prefix("READY", StatusTone::Improved),
        styled_bold(&format!("http://{bind_address}/v1")),
    );
    if ui_enabled {
        eprintln!(
            "  {}",
            styled_dim(&format!("web=http://{bind_address}/")),
        );
    }
    eprintln!(
        "  {}  {}  {}",
        styled_dim(&format!("model={model_id}")),
        styled_dim(&format!("template={template}")),
        styled_dim(&format!("tools={tool_format}")),
    );
    eprintln!(
        "  {}  {}  {}  {}",
        styled_dim(&format!("spec={speculative}")),
        styled_dim(&format!("ctx={context_length}")),
        styled_dim(&format!("queue={max_queue}")),
        styled_dim(&format!("auth={auth}")),
    );
    eprintln!("{divider}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc_progress_formats_and_clamps_states() {
        assert_eq!(format_osc_progress(0, 0), "\x1b]9;4;0;0\x1b\\");
        assert_eq!(format_osc_progress(1, 50), "\x1b]9;4;1;50\x1b\\");
        assert_eq!(format_osc_progress(1, 140), "\x1b]9;4;1;100\x1b\\");
        assert_eq!(format_osc_progress(2, 100), "\x1b]9;4;2;100\x1b\\");
        assert_eq!(format_osc_progress(3, 0), "\x1b]9;4;3;0\x1b\\");
        assert_eq!(format_osc_progress(4, 25), "\x1b]9;4;4;25\x1b\\");
    }

    #[test]
    fn format_bytes_and_duration_helpers() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.00 GiB");
        assert_eq!(format_bytes_decimal(1_500_000_000), "1.50 GB");
        assert_eq!(format_bytes_decimal(42_500_000), "42.5 MB");
        assert_eq!(format_duration_short(3.4), "3.4s");
        assert_eq!(format_duration_short(45.2), "45s");
        assert_eq!(format_duration_short(125.0), "2m05s");
        assert_eq!(format_duration_short(3720.0), "1h02m");
    }

    #[test]
    fn progress_templates_and_tones_render_without_panic() {
        let _ = download_style(StatusTone::Active);
        let _ = download_style(StatusTone::Improved);
        let _ = download_style(StatusTone::Warning);
        let _ = download_style(StatusTone::Error);
        let _ = step_style(StatusTone::Active);
        let _ = step_style(StatusTone::Improved);
        let _ = step_style(StatusTone::Warning);
        let _ = step_style(StatusTone::Error);
        let _ = spinner_style();

        let mut download = DownloadProgress::new("model.safetensors", None, 1024);
        download.set_position(0);
        download.set_warning("retrying");
        download.set_active();
        download.finish_ok("done");

        let mut steps = StepProgress::new("Training", 4);
        steps.update(1, "loss=1.2", StatusTone::Active);
        steps.update(2, "loss=0.9", StatusTone::Improved);
        steps.update(3, "skipped", StatusTone::Warning);
        steps.update(4, "err", StatusTone::Error);
        let snapshot = steps.snapshot_line(2, "loss=0.9", StatusTone::Improved);
        assert!(snapshot.contains("Training"));
        assert!(snapshot.contains("50%"));
        steps.finish_summary("complete", StatusTone::Improved);
    }
}
