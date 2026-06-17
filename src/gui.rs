use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use eframe::egui;
use egui_plot::{Legend, Plot, PlotPoints, Points};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;

use crate::config::{ScanMode, ScannerConfig, AppMessage};
use crate::dsp;
use crate::sdr::run_sdr_thread;

#[derive(PartialEq)]
pub enum UiTab {
    Scanner,
    CellAnalyzer,
}

#[derive(PartialEq)]
pub enum UiSweepMode {
    Earfcn,
    Continuous,
}

pub struct ScannerApp {
    active_tab: UiTab,
    sweep_mode: UiSweepMode,
    earfcn_input: String,
    cont_start: String,
    cont_end: String,
    cont_step: String,
    squelch_input: String,
    time_cfar_input: String,
    freq_cfar_input: String,
    target_input: String,
    use_file: bool,
    file_input: String,
    mib_stats: Option<(f64, u16, String, u32, u8, String)>,
    is_scanning: bool,
    logs: Vec<String>,
    plot_noise: Vec<[f64; 2]>,
    plot_cells: Vec<[f64; 2]>,
    plot_constellation: Vec<[f64; 2]>,
    stop_signal: Arc<AtomicBool>,
    rx: Receiver<AppMessage>,
    tx: Sender<AppMessage>,
}

impl ScannerApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = crossbeam_channel::unbounded();
        Self {
            active_tab: UiTab::Scanner,
            sweep_mode: UiSweepMode::Continuous,
            earfcn_input: "1329, 1500, 2850, 3102".to_string(),
            cont_start: "1800.0".to_string(),
            cont_end: "1880.0".to_string(),
            cont_step: "0.5".to_string(),
            squelch_input: "15000.0".to_string(),
            time_cfar_input: "100".to_string(),
            freq_cfar_input: "2.0".to_string(),
            target_input: "1815.0".to_string(),
            use_file: false,
            file_input: "matlab_lte.bin".to_string(),
            mib_stats: None,
            is_scanning: false,
            logs: Vec::new(),
            plot_noise: Vec::new(),
            plot_cells: Vec::new(),
            plot_constellation: Vec::new(),
            stop_signal: Arc::new(AtomicBool::new(false)),
            rx,
            tx,
        }
    }
}

impl eframe::App for ScannerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                AppMessage::Log(t) => self.logs.push(t),
                AppMessage::SweepComplete => self.is_scanning = false,
                AppMessage::PlotPoint {
                    freq_mhz,
                    magnitude,
                    is_cell,
                } => {
                    let point = [freq_mhz, magnitude as f64];
                    if is_cell {
                        self.plot_cells.push(point);
                    } else {
                        self.plot_noise.push(point);
                    }
                }
                AppMessage::PbchConstellation(pts) => {
                    self.plot_constellation = pts;
                    self.logs
                        .push("[+] Extracted Raw PBCH I/Q Symbols".to_string());
                }
                AppMessage::MibDecoded {
                    freq_mhz,
                    pci,
                    bandwidth,
                    sfn,
                    antennas,
                    phich,
                } => {
                    self.mib_stats = Some((freq_mhz, pci, bandwidth, sfn, antennas, phich));
                    self.logs.push(format!("[+] Decoded MIB for PCI {}", pci));
                }
            }
        }

        if self.is_scanning {
            ctx.request_repaint();
        }

        egui::TopBottomPanel::top("tabs").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.active_tab, UiTab::Scanner, "📡 Spectrum Scanner");
                ui.selectable_value(
                    &mut self.active_tab,
                    UiTab::CellAnalyzer,
                    "🔍 Targeted Cell Analyzer",
                );
            });
        });

        egui::SidePanel::left("controls")
            .min_width(260.0)
            .show(ctx, |ui| {
                ui.add_space(10.0);

                ui.add_enabled_ui(!self.is_scanning, |ui| {
                    if self.active_tab == UiTab::Scanner {
                        ui.heading("Sweep Controls");
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.sweep_mode,
                                UiSweepMode::Earfcn,
                                "EARFCN List",
                            );
                            ui.selectable_value(
                                &mut self.sweep_mode,
                                UiSweepMode::Continuous,
                                "Continuous",
                            );
                        });
                        ui.add_space(10.0);

                        if self.sweep_mode == UiSweepMode::Earfcn {
                            ui.label("EARFCNs (comma separated):");
                            ui.text_edit_multiline(&mut self.earfcn_input);
                        } else {
                            ui.horizontal(|ui| {
                                ui.label("Start (MHz):");
                                ui.text_edit_singleline(&mut self.cont_start);
                            });
                            ui.horizontal(|ui| {
                                ui.label("End (MHz):  ");
                                ui.text_edit_singleline(&mut self.cont_end);
                            });
                            ui.horizontal(|ui| {
                                ui.label("Step (MHz): ");
                                ui.text_edit_singleline(&mut self.cont_step);
                            });
                        }

                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            ui.label("Min Mag (Squelch):");
                            ui.text_edit_singleline(&mut self.squelch_input);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Time CFAR (Samples):");
                            ui.text_edit_singleline(&mut self.time_cfar_input);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Freq CFAR (MHz):");
                            ui.text_edit_singleline(&mut self.freq_cfar_input);
                        });
                    } else {
                        ui.heading("Deep Cell Analyzer");
                        ui.checkbox(&mut self.use_file, "📂 Use Offline Binary File");
                        ui.add_space(5.0);
                        if self.use_file {
                            ui.label("Binary File Path:");
                            ui.text_edit_singleline(&mut self.file_input);
                        } else {
                            ui.label("Enter Target Frequency (MHz) or EARFCN:");
                            ui.text_edit_singleline(&mut self.target_input);
                        }
                    }
                });

                ui.add_space(15.0);
                if !self.is_scanning {
                    let btn_text = if self.active_tab == UiTab::Scanner {
                        "▶ Start Sweep"
                    } else {
                        "▶ Decode MIB"
                    };

                    if ui.button(btn_text).clicked() {
                        self.is_scanning = true;
                        self.stop_signal.store(false, Ordering::Relaxed);
                        self.logs.clear();
                        self.plot_cells.clear();
                        self.plot_noise.clear();
                        self.plot_constellation.clear();
                        self.mib_stats = None;

                        let cfg = ScannerConfig {
                            squelch: self.squelch_input.parse().unwrap_or(15000.0),
                            time_cfar: self.time_cfar_input.parse().unwrap_or(100),
                            freq_cfar: self.freq_cfar_input.parse().unwrap_or(2.0),
                        };

                        let mode = if self.active_tab == UiTab::Scanner {
                            if self.sweep_mode == UiSweepMode::Earfcn {
                                ScanMode::EarfcnList(
                                    self.earfcn_input
                                        .split(',')
                                        .filter_map(|s| s.trim().parse().ok())
                                        .collect(),
                                )
                            } else {
                                ScanMode::Continuous {
                                    start_mhz: self.cont_start.parse().unwrap_or(1800.0),
                                    end_mhz: self.cont_end.parse().unwrap_or(1880.0),
                                    step_mhz: self.cont_step.parse().unwrap_or(1.0),
                                }
                            }
                        } else {
                            if self.use_file {
                                ScanMode::OfflineFile(self.file_input.clone())
                            } else {
                                let input: f64 = self.target_input.parse().unwrap_or(1800.0);
                                let target_hz = if input < 10000.0 {
                                    dsp::earfcn_to_freq(input as u32).unwrap()
                                } else {
                                    input * 1e6
                                };
                                ScanMode::TargetCell(target_hz)
                            }
                        };

                        let stop_clone = Arc::clone(&self.stop_signal);
                        let tx_clone = self.tx.clone();
                        thread::spawn(move || run_sdr_thread(mode, cfg, tx_clone, stop_clone));
                    }
                } else {
                    if ui.button("⏹ Stop").clicked() {
                        self.stop_signal.store(true, Ordering::Relaxed);
                        self.logs.push("Stopping task...".to_string());
                    }
                }

                ui.separator();
                ui.heading("Log Output");
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for log in &self.logs {
                            if log.contains("[+]") {
                                ui.colored_label(egui::Color32::LIGHT_GREEN, log);
                            } else {
                                ui.label(log);
                            }
                        }
                    });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            if self.active_tab == UiTab::CellAnalyzer {
                ui.heading("Master Information Block (MIB) Data");
                ui.separator();

                if let Some((freq, pci, bw, sfn, ant, phich)) = &self.mib_stats {
                    ui.label(format!("Frequency: {:.2} MHz", freq));
                    ui.label(format!("Physical Cell ID: {}", pci));
                    ui.add_space(10.0);

                    egui::Grid::new("mib_grid")
                        .striped(true)
                        .spacing([40.0, 8.0])
                        .show(ui, |ui| {
                            ui.label("System Bandwidth:");
                            ui.strong(bw);
                            ui.end_row();
                            ui.label("System Frame Number (SFN):");
                            ui.strong(sfn.to_string());
                            ui.end_row();
                            ui.label("Antenna Ports:");
                            ui.strong(ant.to_string());
                            ui.end_row();
                            ui.label("PHICH Config:");
                            ui.strong(phich);
                            ui.end_row();
                        });

                    ui.add_space(20.0);
                    ui.separator();
                } else if !self.plot_constellation.is_empty() {
                    ui.colored_label(egui::Color32::LIGHT_RED, "⚠ MIB Decoding failed (CRC mismatch). Check signal quality/SNR.");
                    ui.add_space(20.0);
                    ui.separator();
                }

                if !self.plot_constellation.is_empty() {
                    ui.heading("PBCH Constellation (Raw Subcarriers)");

                    Plot::new("constellation_plot")
                        .data_aspect(1.0)
                        .x_axis_label("In-Phase (I)")
                        .y_axis_label("Quadrature (Q)")
                        .show(ui, |plot_ui| {
                            let pts = PlotPoints::new(self.plot_constellation.clone());
                            plot_ui.points(
                                Points::new("PBCH Symbols", pts)
                                    .color(egui::Color32::from_rgb(0, 200, 255))
                                    .radius(3.0),
                            );
                        });
                } else if self.is_scanning {
                    ui.label("Synchronizing and Decoding PBCH... Please wait.");
                } else {
                    ui.label("Enter a frequency/EARFCN and click Decode.");
                }
            } else {
                let noise_pts = PlotPoints::new(self.plot_noise.clone());
                let cell_pts = PlotPoints::new(self.plot_cells.clone());

                Plot::new("correlation_plot")
                    .legend(Legend::default())
                    .x_axis_label("Frequency (MHz)")
                    .y_axis_label("Correlation Magnitude")
                    .show(ui, |plot_ui| {
                        plot_ui.points(
                            Points::new("Noise / Background", noise_pts)
                                .color(egui::Color32::DARK_GRAY)
                                .radius(2.0),
                        );
                        plot_ui.points(
                            Points::new("Valid LTE Cell (PCI)", cell_pts)
                                .color(egui::Color32::GREEN)
                                .radius(5.0),
                        );
                    });
            }
        });
    }
}

pub fn run_gui() -> eframe::Result<()> {
    eframe::run_native(
        "LTE Analyzer",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default().with_inner_size([1050.0, 650.0]),
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(ScannerApp::new(cc)))),
    )
}
