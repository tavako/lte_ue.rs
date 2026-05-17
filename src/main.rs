use eframe::egui;
use egui_plot::{Legend, Plot, PlotPoints, Points};
use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f32::consts::PI;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use std::thread;
use std::time::Duration;
use crossbeam_channel::{unbounded, Receiver, Sender};
use uhd::{StreamArgs, StreamCommand, StreamCommandType, StreamTime, TuneRequest, Usrp};

const PSS_ROOTS: [usize; 3] = [25, 29, 34];
const FFT_SIZE: usize = 128;
const SSS_GROUPS: usize = 168; 

// ==============================================================================
// MESSAGING & CONFIG STRUCTURES
// ==============================================================================

enum AppMessage {
    Log(String),
    PlotPoint { freq_mhz: f64, magnitude: f32, is_cell: bool }, // pci removed to fix warning
    SweepComplete,
}

#[derive(Clone)]
enum ScanMode {
    EarfcnList(Vec<u32>),
    Continuous { start_mhz: f64, end_mhz: f64, step_mhz: f64 },
}

// ==============================================================================
// MATH & DSP FUNCTIONS
// ==============================================================================

fn earfcn_to_freq(earfcn: u32) -> Option<f64> {
    let freq_mhz = match earfcn {
        0..=599       => Some(2110.0 + 0.1 * (earfcn - 0) as f64),      
        600..=1199    => Some(1930.0 + 0.1 * (earfcn - 600) as f64),    
        1200..=1949   => Some(1805.0 + 0.1 * (earfcn - 1200) as f64),   
        1950..=2399   => Some(2110.0 + 0.1 * (earfcn - 1950) as f64),   
        2400..=2649   => Some(869.0  + 0.1 * (earfcn - 2400) as f64),   
        2750..=3449   => Some(2620.0 + 0.1 * (earfcn - 2750) as f64),   
        3450..=3799   => Some(925.0  + 0.1 * (earfcn - 3450) as f64),   
        6150..=6449   => Some(791.0  + 0.1 * (earfcn - 6150) as f64),   
        9210..=9659   => Some(758.0  + 0.1 * (earfcn - 9210) as f64),   
        _ => None,
    };
    freq_mhz.map(|f| f * 1e6) 
}

fn precompute_all_sss() -> Vec<(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)> {
    let mut x = vec![0; 31]; x[4] = 1;
    for i in 0..26 { x[i + 5] = (x[i + 2] + x[i]) % 2; }

    let mut c = vec![0; 31]; c[4] = 1;
    for i in 0..26 { c[i + 5] = (c[i + 3] + c[i]) % 2; }

    let mut z = vec![0; 31]; z[4] = 1;
    for i in 0..26 { z[i + 5] = (z[i + 4] + z[i + 2] + z[i + 1] + z[i]) % 2; }

    let s_bpsk: Vec<f32> = x.iter().map(|&v| if v == 0 { 1.0 } else { -1.0 }).collect();
    let c_bpsk: Vec<f32> = c.iter().map(|&v| if v == 0 { 1.0 } else { -1.0 }).collect();
    let z_bpsk: Vec<f32> = z.iter().map(|&v| if v == 0 { 1.0 } else { -1.0 }).collect();

    let mut all_sss_refs = Vec::with_capacity(3);

    for n_id_2 in 0..3 {
        let mut sf0_seqs = Vec::with_capacity(SSS_GROUPS);
        let mut sf5_seqs = Vec::with_capacity(SSS_GROUPS);

        for n_id_1 in 0..SSS_GROUPS {
            let q_prime = n_id_1 / 30;
            let q = (n_id_1 + (q_prime * (q_prime + 1)) / 2) / 30;
            let m_prime = n_id_1 + (q * (q + 1)) / 2;
            let m0 = m_prime % 31;
            let m1 = (m0 + m_prime / 31 + 1) % 31;

            let mut d_sf0 = vec![Complex32::new(0.0, 0.0); 62];
            let mut d_sf5 = vec![Complex32::new(0.0, 0.0); 62];

            for n in 0..31 {
                let s0 = s_bpsk[(n + m0) % 31];
                let s1 = s_bpsk[(n + m1) % 31];
                let c0 = c_bpsk[(n + n_id_2) % 31];
                let c1 = c_bpsk[(n + n_id_2 + 3) % 31];
                let z0 = z_bpsk[(n + (m0 % 8)) % 31];
                let z1 = z_bpsk[(n + (m1 % 8)) % 31];

                d_sf0[2 * n]     = Complex32::new(s0 * c0, 0.0);
                d_sf0[2 * n + 1] = Complex32::new(s1 * c1 * z0, 0.0);

                d_sf5[2 * n]     = Complex32::new(s1 * c0, 0.0);
                d_sf5[2 * n + 1] = Complex32::new(s0 * c1 * z1, 0.0);
            }
            sf0_seqs.push(d_sf0);
            sf5_seqs.push(d_sf5);
        }
        all_sss_refs.push((sf0_seqs, sf5_seqs));
    }
    all_sss_refs
}

fn generate_time_domain_pss(u: usize, fft_size: usize) -> Vec<Complex32> {
    let mut freq_domain = vec![Complex32::new(0.0, 0.0); fft_size];
    
    // FIX: 3GPP mapping - n=0..30 maps to NEGATIVE subcarriers
    for n in 0..=30 {
        let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
        freq_domain[fft_size - 31 + n] = Complex32::new(phase.cos(), phase.sin());
    }
    // FIX: 3GPP mapping - n=31..61 maps to POSITIVE subcarriers
    for n in 31..=61 {
        let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
        freq_domain[n - 30] = Complex32::new(phase.cos(), phase.sin()); 
    }
    
    let mut planner = FftPlanner::new();
    planner.plan_fft_inverse(fft_size).process(&mut freq_domain);
    freq_domain.iter_mut().for_each(|c| *c = *c / (fft_size as f32).sqrt());
    freq_domain
}

fn find_pss_peak_relative(
    rx_samples: &[Complex32], 
    ref_signal: &[Complex32], 
    threshold_ratio: f32,
    window_size: usize
) -> Option<(usize, f32)> {
    let mut correlations = Vec::with_capacity(rx_samples.len() - ref_signal.len());
    let mut max_corr = 0.0;
    let mut best_index = 0;

    for i in 0..(rx_samples.len() - ref_signal.len()) {
        let mut corr = Complex32::new(0.0, 0.0);
        for j in 0..ref_signal.len() {
            corr += rx_samples[i + j] * ref_signal[j].conj(); 
        }
        let magnitude = corr.norm();
        correlations.push(magnitude);
        if magnitude > max_corr {
            max_corr = magnitude;
            best_index = i;
        }
    }

    let start_idx = best_index.saturating_sub(window_size);
    let end_idx = std::cmp::min(correlations.len(), best_index + window_size + 1);
    let mut noise_sum = 0.0;
    let mut noise_count = 0;

    for i in start_idx..end_idx {
        if i < best_index.saturating_sub(3) || i > best_index + 3 {
            noise_sum += correlations[i];
            noise_count += 1;
        }
    }

    let local_average = noise_sum / (noise_count as f32).max(1.0);
    if max_corr > (local_average * threshold_ratio) {
        Some((best_index, max_corr))
    } else {
        None
    }
}

/// Upgraded to Coherent Detection: Uses the PSS to estimate the radio channel
/// and reverses the phase distortion before correlating the SSS.
fn find_sss_coherent(
    rx_buffer: &[Complex32], 
    pss_peak_index: usize,
    n_id_2: usize, 
    sss_refs: &[(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)]
) -> (u16, f32) {
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    // 1. Extract and FFT the PSS Symbol for Channel Estimation
    let mut pss_buffer = vec![Complex32::new(0.0, 0.0); FFT_SIZE];
    if pss_peak_index + FFT_SIZE <= rx_buffer.len() {
        pss_buffer.copy_from_slice(&rx_buffer[pss_peak_index..pss_peak_index + FFT_SIZE]);
    }
    fft.process(&mut pss_buffer);

    let mut pss_rx = Vec::with_capacity(62);
    for i in (FFT_SIZE - 31)..FFT_SIZE { pss_rx.push(pss_buffer[i]); }
    for i in 1..=31 { pss_rx.push(pss_buffer[i]); }

    // Generate ideal PSS to find the channel error
    let mut pss_ideal = Vec::with_capacity(62);
    let u = match n_id_2 { 0 => 25, 1 => 29, 2 => 34, _ => 25 };
    for n in 0..=30 {
        let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
        pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
    }
    for n in 31..=61 {
        let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
        pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
    }

    // Channel Estimate H = PSS_rx * conj(PSS_ideal)
    let mut h_est = Vec::with_capacity(62);
    for n in 0..62 {
        h_est.push(pss_rx[n] * pss_ideal[n].conj());
    }

    // 2. Extract and FFT the SSS Symbol with a Timing Search Window (-2 to +2)
    let cp_len = 9;
    let base_sss_start = pss_peak_index.saturating_sub(FFT_SIZE + cp_len);
    let mut best_n_id_1 = 0;
    let mut max_corr = 0.0;
    let (sf0_seqs, sf5_seqs) = &sss_refs[n_id_2];

    for offset in -2_isize..=2_isize {
        // FIX: Safely check for negative indices before casting to usize
        let sss_start_isize = base_sss_start as isize + offset;
        if sss_start_isize < 0 { continue; } 
        
        let sss_start = sss_start_isize as usize;
        if sss_start + FFT_SIZE > rx_buffer.len() { continue; }

        let mut sss_buffer = rx_buffer[sss_start..sss_start + FFT_SIZE].to_vec();
        fft.process(&mut sss_buffer);

        let mut sss_rx = Vec::with_capacity(62);
        for i in (FFT_SIZE - 31)..FFT_SIZE { sss_rx.push(sss_buffer[i]); }
        for i in 1..=31 { sss_rx.push(sss_buffer[i]); }

        // Equalize SSS: SSS_eq = SSS_rx * conj(H)
        let mut sss_eq = Vec::with_capacity(62);
        for n in 0..62 {
            sss_eq.push(sss_rx[n] * h_est[n].conj());
        }

        // 3. Correlate against the 168 sequences
        for n_id_1 in 0..SSS_GROUPS {
            let mut corr_sf0 = Complex32::new(0.0, 0.0);
            for n in 0..62 { corr_sf0 += sss_eq[n] * sf0_seqs[n_id_1][n]; }
            if corr_sf0.re > max_corr { 
                max_corr = corr_sf0.re;
                best_n_id_1 = n_id_1;
            }

            let mut corr_sf5 = Complex32::new(0.0, 0.0);
            for n in 0..62 { corr_sf5 += sss_eq[n] * sf5_seqs[n_id_1][n]; }
            if corr_sf5.re > max_corr {
                max_corr = corr_sf5.re;
                best_n_id_1 = n_id_1;
            }
        }
    }

    (best_n_id_1 as u16, max_corr)
}

// ==============================================================================
// BACKGROUND SDR THREAD
// ==============================================================================

fn run_sdr_sweep(
    mode: ScanMode, 
    squelch: f32, 
    time_cfar: usize, 
    freq_cfar: f64, 
    stop_signal: Arc<AtomicBool>, 
    tx: Sender<AppMessage>
) {
    let sample_rate = 1.92e6;
    let gain = 40.0;
    let threshold_ratio = 6.0;
    
    let _ = tx.send(AppMessage::Log("Initializing USRP B200/B210...".to_string()));
    
    let mut usrp = match Usrp::open("type=b200") {
        Ok(u) => u,
        Err(_) => {
            let _ = tx.send(AppMessage::Log("ERROR: Failed to open USRP. Is it plugged in?".to_string()));
            let _ = tx.send(AppMessage::SweepComplete);
            return;
        }
    };

    usrp.set_rx_sample_rate(sample_rate, 0).unwrap();
    usrp.set_rx_gain(gain, 0, "").unwrap(); 
    usrp.set_rx_antenna("RX2", 0).unwrap();

    let _ = tx.send(AppMessage::Log("Pre-computing PSS reference waveforms...".to_string()));
    let pss_refs: Vec<Vec<Complex32>> = PSS_ROOTS.iter().map(|&u| generate_time_domain_pss(u, FFT_SIZE)).collect();

    let _ = tx.send(AppMessage::Log("Pre-computing LFSR SSS reference waveforms...".to_string()));
    let sss_refs = precompute_all_sss(); 

    let num_samples = (sample_rate * 0.010) as usize;
    let mut rx_buffer = vec![Complex32::new(0.0, 0.0); num_samples];

    let freqs_to_test: Vec<(f64, String)> = match mode {
        ScanMode::EarfcnList(earfcns) => {
            earfcns.into_iter().filter_map(|e| {
                earfcn_to_freq(e).map(|hz| (hz, format!("EARFCN {}", e)))
            }).collect()
        },
        ScanMode::Continuous { start_mhz, end_mhz, step_mhz } => {
            let mut freqs = Vec::new();
            let mut current = start_mhz;
            while current <= end_mhz {
                freqs.push((current * 1e6, format!("{:.2} MHz", current)));
                current += step_mhz;
            }
            freqs
        }
    };

    let _ = tx.send(AppMessage::Log(format!("Starting scan across {} frequencies...", freqs_to_test.len())));

    // State trackers for Frequency-Domain CFAR (Window of 3)
    let mut prev_sweep: Option<(f64, String, u16, u16, usize, f32, bool)> = None;
    let mut curr_sweep: Option<(f64, String, u16, u16, usize, f32, bool)> = None;

    for (center_freq, label) in freqs_to_test {
        if stop_signal.load(Ordering::Relaxed) { break; }

        let tune_req = TuneRequest::with_frequency(center_freq);
        usrp.set_rx_frequency(&tune_req, 0).unwrap();
        thread::sleep(Duration::from_millis(50)); 

        let mut rx_stream = usrp.get_rx_stream(&StreamArgs::new("fc32")).unwrap();
        let stream_cmd = StreamCommand {
            command_type: StreamCommandType::CountAndDone(num_samples as u64),
            time: StreamTime::Now,
        };
        rx_stream.send_command(&stream_cmd).unwrap();

        let mut received = 0;
        let chunk_size = 2000; 
        while received < num_samples {
            let current_chunk = std::cmp::min(chunk_size, num_samples - received);
            let mut slice = &mut rx_buffer[received..received + current_chunk];
            if let Err(_) = rx_stream.receive_simple(&mut slice) { break; }
            received += current_chunk;
        }

        let mut cell_found = false;
        let mut highest_magnitude = 0.0;
        let mut best_root_idx = 0;
        let mut pss_peak_index = 0;
        let mut final_n_id_1 = 0;
        let mut pci = 0;

        for (i, pss_ref) in pss_refs.iter().enumerate() {
            let mut raw_max = 0.0;
            for j in 0..(rx_buffer.len() - pss_ref.len()) {
                let mut corr = Complex32::new(0.0, 0.0);
                for k in 0..pss_ref.len() {
                    corr += rx_buffer[j + k] * pss_ref[k].conj(); 
                }
                if corr.norm() > raw_max { raw_max = corr.norm(); }
            }
            if raw_max > highest_magnitude { highest_magnitude = raw_max; }

            if let Some((peak_idx, magnitude)) = find_pss_peak_relative(&rx_buffer, pss_ref, threshold_ratio, time_cfar) {
                if magnitude >= highest_magnitude && magnitude > squelch {
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        // --- Extract SSS coherently and Calculate PCI ---
        if cell_found {
            let (n_id_1, _) = find_sss_coherent(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);
            final_n_id_1 = n_id_1;
            pci = 3 * n_id_1 + (best_root_idx as u16);
        }

        let next_sweep = (center_freq / 1e6, label.clone(), pci, final_n_id_1, best_root_idx, highest_magnitude, cell_found);

        if let Some(curr) = &curr_sweep {
            let mut is_local_max = true;
            
            if let Some(prev) = &prev_sweep {
                if (curr.0 - prev.0).abs() <= freq_cfar && curr.5 < prev.5 {
                    is_local_max = false;
                }
            }
            
            if (next_sweep.0 - curr.0).abs() <= freq_cfar && curr.5 <= next_sweep.5 {
                is_local_max = false;
            }

            let is_valid_cell = curr.6 && is_local_max;

            let _ = tx.send(AppMessage::PlotPoint { 
                freq_mhz: curr.0, 
                magnitude: curr.5, 
                is_cell: is_valid_cell
            });
            
            if is_valid_cell {
                let _ = tx.send(AppMessage::Log(format!(
                    "[+] CELL FOUND | {} | PCI: {} (N_ID_1: {}, N_ID_2: {}) | Mag: {:.2}",
                    curr.1, curr.2, curr.3, curr.4, curr.5
                )));
            }
        }

        prev_sweep = curr_sweep;
        curr_sweep = Some(next_sweep);
    }

    if let Some(curr) = curr_sweep {
        let mut is_local_max = true;
        if let Some(prev) = &prev_sweep {
            if (curr.0 - prev.0).abs() <= freq_cfar && curr.5 < prev.5 {
                is_local_max = false;
            }
        }
        let is_valid_cell = curr.6 && is_local_max;
        
        let _ = tx.send(AppMessage::PlotPoint { freq_mhz: curr.0, magnitude: curr.5, is_cell: is_valid_cell });
        
        if is_valid_cell {
            let _ = tx.send(AppMessage::Log(format!(
                "[+] CELL FOUND | {} | PCI: {} (N_ID_1: {}, N_ID_2: {}) | Mag: {:.2}",
                curr.1, curr.2, curr.3, curr.4, curr.5
            )));
        }
    }

    let _ = tx.send(AppMessage::Log("Sweep fully complete.".to_string()));
    let _ = tx.send(AppMessage::SweepComplete);
}

// ==============================================================================
// THE GUI APPLICATION
// ==============================================================================

#[derive(PartialEq)]
enum UiMode {
    Earfcn,
    Continuous,
}

struct ScannerApp {
    ui_mode: UiMode,
    earfcn_input: String,
    cont_start: String,
    cont_end: String,
    cont_step: String,
    
    squelch_input: String,
    time_cfar_input: String,
    freq_cfar_input: String,
    
    is_scanning: bool,
    logs: Vec<String>,
    
    plot_noise: Vec<[f64; 2]>,
    plot_cells: Vec<[f64; 2]>,
    
    stop_signal: Arc<AtomicBool>,
    rx: Receiver<AppMessage>,
    tx: Sender<AppMessage>,
}

impl ScannerApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = unbounded();
        Self {
            ui_mode: UiMode::Earfcn,
            earfcn_input: "1329, 1500, 2850, 3102".to_string(),
            cont_start: "1800.0".to_string(),
            cont_end: "1880.0".to_string(),
            cont_step: "0.5".to_string(),
            
            squelch_input: "15000.0".to_string(),
            time_cfar_input: "100".to_string(),
            freq_cfar_input: "2.0".to_string(),
            
            is_scanning: false,
            logs: Vec::new(),
            plot_noise: Vec::new(),
            plot_cells: Vec::new(),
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
                AppMessage::Log(text) => self.logs.push(text),
                AppMessage::SweepComplete => self.is_scanning = false,
                AppMessage::PlotPoint { freq_mhz, magnitude, is_cell } => {
                    let point = [freq_mhz, magnitude as f64];
                    if is_cell {
                        self.plot_cells.push(point);
                    } else {
                        self.plot_noise.push(point);
                    }
                }
            }
        }

        if self.is_scanning { ctx.request_repaint(); }

        egui::SidePanel::left("control_panel")
            .resizable(false)
            .min_width(260.0)
            .show(ctx, |ui| {
                ui.heading("LTE Scanner");
                ui.separator();

                ui.add_enabled_ui(!self.is_scanning, |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.ui_mode, UiMode::Earfcn, "EARFCN List");
                        ui.selectable_value(&mut self.ui_mode, UiMode::Continuous, "Continuous");
                    });
                    ui.add_space(10.0);

                    if self.ui_mode == UiMode::Earfcn {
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
                });

                ui.add_space(15.0);

                if !self.is_scanning {
                    if ui.button("▶ Start Sweep").clicked() {
                        self.is_scanning = true;
                        self.stop_signal.store(false, Ordering::Relaxed);
                        self.logs.clear();
                        self.plot_cells.clear();
                        self.plot_noise.clear();

                        let mode = if self.ui_mode == UiMode::Earfcn {
                            let earfcns: Vec<u32> = self.earfcn_input
                                .split(',')
                                .filter_map(|s| s.trim().parse().ok())
                                .collect();
                            ScanMode::EarfcnList(earfcns)
                        } else {
                            ScanMode::Continuous {
                                start_mhz: self.cont_start.parse().unwrap_or(1800.0),
                                end_mhz: self.cont_end.parse().unwrap_or(1880.0),
                                step_mhz: self.cont_step.parse().unwrap_or(1.0),
                            }
                        };

                        let squelch_val = self.squelch_input.parse().unwrap_or(15000.0);
                        let time_cfar_val = self.time_cfar_input.parse().unwrap_or(100);
                        let freq_cfar_val = self.freq_cfar_input.parse().unwrap_or(2.0);

                        let stop_clone = Arc::clone(&self.stop_signal);
                        let tx_clone = self.tx.clone();
                        
                        thread::spawn(move || {
                            run_sdr_sweep(mode, squelch_val, time_cfar_val, freq_cfar_val, stop_clone, tx_clone);
                        });
                    }
                } else {
                    if ui.button("⏹ Stop Sweep").clicked() {
                        self.stop_signal.store(true, Ordering::Relaxed);
                        self.logs.push("Stopping... waiting for hardware.".to_string());
                    }
                }

                ui.separator();
                ui.heading("Log Output");
                egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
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
            let noise_points = PlotPoints::new(self.plot_noise.clone());
            let cell_points = PlotPoints::new(self.plot_cells.clone());

            Plot::new("correlation_plot")
                .legend(Legend::default())
                .x_axis_label("Frequency (MHz)")
                .y_axis_label("Correlation Magnitude")
                .show(ui, |plot_ui| {
                    plot_ui.points(
                        Points::new("Noise / Background", noise_points)
                            .color(egui::Color32::DARK_GRAY)
                            .radius(2.0)
                    );
                    plot_ui.points(
                        Points::new("Valid LTE Cell (PCI)", cell_points)
                            .color(egui::Color32::GREEN)
                            .radius(5.0)
                    );
                });
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1000.0, 600.0])
            .with_title("LTE Spectrum Analyzer"),
        ..Default::default()
    };
    eframe::run_native("LTE Analyzer", options, Box::new(|cc| Ok(Box::new(ScannerApp::new(cc)))))
}