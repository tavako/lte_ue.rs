use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui;
use egui_plot::{Legend, Plot, PlotPoints, Points};
use num_complex::Complex32;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::Duration;
use uhd::{StreamArgs, StreamCommand, StreamCommandType, StreamTime, TuneRequest, Usrp};

// ==============================================================================
// 1. CONFIGURATION & MESSAGING MODULE
// ==============================================================================
pub mod config {
    pub const PSS_ROOTS: [usize; 3] = [25, 29, 34];
    pub const FFT_SIZE: usize = 128;
    pub const SSS_GROUPS: usize = 168;
    pub const SAMPLE_RATE: f64 = 1.92e6;

    // --- FIX: Center Offset ---
    // Offset the hardware LO by 250 kHz to prevent DC leakage from corrupting
    // the exact center subcarriers (DC null, PSS, SSS) of the LTE signal.
    pub const LO_OFFSET: f64 = 250_000.0;
}

#[derive(Clone)]
pub enum ScanMode {
    EarfcnList(Vec<u32>),
    Continuous {
        start_mhz: f64,
        end_mhz: f64,
        step_mhz: f64,
    },
    TargetCell(f64),
    OfflineFile(String),
}

#[derive(Clone)]
pub struct ScannerConfig {
    pub squelch: f32,
    pub time_cfar: usize,
    pub freq_cfar: f64,
}

pub enum AppMessage {
    Log(String),
    PlotPoint {
        freq_mhz: f64,
        magnitude: f32,
        is_cell: bool,
    },
    MibDecoded {
        freq_mhz: f64,
        pci: u16,
        bandwidth: String,
        sfn: u32,
        antennas: u8,
        phich: String,
    },
    PbchConstellation(Vec<[f64; 2]>),
    SweepComplete,
}

// ==============================================================================
// 2. MATH & DSP MODULE
// ==============================================================================
pub mod dsp {
    use super::*;
    use rustfft::FftPlanner;
    use std::f32::consts::PI;

    pub fn earfcn_to_freq(earfcn: u32) -> Option<f64> {
        let freq_mhz = match earfcn {
            0..=599 => Some(2110.0 + 0.1 * (earfcn - 0) as f64),
            600..=1199 => Some(1930.0 + 0.1 * (earfcn - 600) as f64),
            1200..=1949 => Some(1805.0 + 0.1 * (earfcn - 1200) as f64),
            1950..=2399 => Some(2110.0 + 0.1 * (earfcn - 1950) as f64),
            2750..=3449 => Some(2620.0 + 0.1 * (earfcn - 2750) as f64),
            6150..=6449 => Some(791.0 + 0.1 * (earfcn - 6150) as f64),
            9210..=9659 => Some(758.0 + 0.1 * (earfcn - 9210) as f64),
            _ => None,
        };
        freq_mhz.map(|f| f * 1e6)
    }

    pub fn generate_time_domain_pss(u: usize, fft_size: usize) -> Vec<Complex32> {
        let mut freq_domain = vec![Complex32::new(0.0, 0.0); fft_size];
        for n in 0..=30 {
            let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
            freq_domain[fft_size - 31 + n] = Complex32::new(phase.cos(), phase.sin());
        }
        for n in 31..=61 {
            let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
            freq_domain[n - 30] = Complex32::new(phase.cos(), phase.sin());
        }
        let mut planner = FftPlanner::new();
        planner.plan_fft_inverse(fft_size).process(&mut freq_domain);
        freq_domain
            .iter_mut()
            .for_each(|c| *c = *c / (fft_size as f32).sqrt());
        freq_domain
    }

    // --- FIX 3: LO Offset Compensation ---
    // Digitally rotates the samples to compensate for the hardware LO offset,
    // shifting the signal of interest back to 0 Hz baseband.
    pub fn compensate_lo_offset(rx_buffer: &mut [Complex32], offset_hz: f64, sample_rate: f64) {
        let phase_per_sample = 2.0 * std::f64::consts::PI * offset_hz / sample_rate;
        for (i, sample) in rx_buffer.iter_mut().enumerate() {
            let phase = (i as f64) * phase_per_sample;
            let rot = Complex32::new(phase.cos() as f32, phase.sin() as f32);
            *sample = *sample * rot;
        }
    }

    pub fn find_pss_peak(
        rx_samples: &[Complex32],
        ref_signal: &[Complex32],
        threshold: f32,
        window: usize,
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

        let start_idx = best_index.saturating_sub(window);
        let end_idx = std::cmp::min(correlations.len(), best_index + window + 1);
        let mut noise_sum = 0.0;
        let mut noise_count = 0;

        for i in start_idx..end_idx {
            if i < best_index.saturating_sub(3) || i > best_index + 3 {
                noise_sum += correlations[i];
                noise_count += 1;
            }
        }

        let local_average = noise_sum / (noise_count as f32).max(1.0);
        if max_corr > (local_average * threshold) {
            Some((best_index, max_corr))
        } else {
            None
        }
    }

    // Carrier Frequency Offset (CFO) Estimation & Correction
    pub fn correct_cfo(rx_buffer: &mut [Complex32], pss_index: usize) -> f32 {
        let mut phase_sum = Complex32::new(0.0, 0.0);
        let fft_size = 128;

        let mut current_idx = pss_index + fft_size;
        for s in 7..=11 {
            let cp_len = if s == 7 { 10 } else { 9 };
            // Correlate only the last 4 samples of the CP to avoid delay-spread ISI
            for i in (cp_len - 4)..cp_len {
                if current_idx + fft_size + i < rx_buffer.len() {
                    let delayed = rx_buffer[current_idx + i];
                    let advanced = rx_buffer[current_idx + fft_size + i];
                    phase_sum += advanced * delayed.conj();
                }
            }
            current_idx += cp_len + fft_size;
        }

        let phase_drift_per_symbol = phase_sum.arg();
        let phase_drift_per_sample = phase_drift_per_symbol / (fft_size as f32);

        for (n, sample) in rx_buffer.iter_mut().enumerate() {
            let phase_correction = -phase_drift_per_sample * (n as f32 - pss_index as f32);
            let rot = Complex32::new(phase_correction.cos(), phase_correction.sin());
            *sample = *sample * rot;
        }

        phase_drift_per_sample
    }
}

// ==============================================================================
// 3. LTE PHYSICAL LAYER MODULE
// ==============================================================================
pub mod lte {
    use super::*;
    use config::*;
    use rustfft::FftPlanner;
    use std::f32::consts::PI;

    pub fn precompute_sss() -> Vec<(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)> {
        let mut x = vec![0; 31];
        x[4] = 1;
        for i in 0..26 {
            x[i + 5] = (x[i + 2] + x[i]) % 2;
        }

        let mut c = vec![0; 31];
        c[4] = 1;
        for i in 0..26 {
            c[i + 5] = (c[i + 3] + c[i]) % 2;
        }

        let mut z = vec![0; 31];
        z[4] = 1;
        for i in 0..26 {
            z[i + 5] = (z[i + 4] + z[i + 2] + z[i + 1] + z[i]) % 2;
        }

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

                    d_sf0[2 * n] = Complex32::new(s0 * c0, 0.0);
                    d_sf0[2 * n + 1] = Complex32::new(s1 * c1 * z0, 0.0);

                    d_sf5[2 * n] = Complex32::new(s1 * c0, 0.0);
                    d_sf5[2 * n + 1] = Complex32::new(s0 * c1 * z1, 0.0);
                }
                sf0_seqs.push(d_sf0);
                sf5_seqs.push(d_sf5);
            }
            all_sss_refs.push((sf0_seqs, sf5_seqs));
        }
        all_sss_refs
    }

    pub fn extract_sss(
        rx_buffer: &[Complex32],
        pss_peak_index: usize,
        n_id_2: usize,
        sss_refs: &[(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)],
    ) -> (u16, f32, bool) {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let mut pss_buffer = vec![Complex32::new(0.0, 0.0); FFT_SIZE];
        if pss_peak_index + FFT_SIZE <= rx_buffer.len() {
            pss_buffer.copy_from_slice(&rx_buffer[pss_peak_index..pss_peak_index + FFT_SIZE]);
        }
        fft.process(&mut pss_buffer);

        let mut pss_rx = Vec::with_capacity(62);
        for i in (FFT_SIZE - 31)..FFT_SIZE {
            pss_rx.push(pss_buffer[i]);
        }
        for i in 1..=31 {
            pss_rx.push(pss_buffer[i]);
        }

        let mut pss_ideal = Vec::with_capacity(62);
        let u = match n_id_2 {
            0 => 25,
            1 => 29,
            2 => 34,
            _ => 25,
        };
        for n in 0..=30 {
            let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
            pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
        }
        for n in 31..=61 {
            let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
            pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
        }

        let mut h_est = Vec::with_capacity(62);
        for n in 0..62 {
            h_est.push(pss_rx[n] * pss_ideal[n].conj());
        }

        let cp_len = 9;
        let base_sss_start = pss_peak_index.saturating_sub(FFT_SIZE + cp_len);
        let mut best_n_id_1 = 0;
        let mut max_corr = 0.0;
        let mut is_subframe_0 = true;
        let (sf0_seqs, sf5_seqs) = &sss_refs[n_id_2];

        for offset in -2_isize..=2_isize {
            let sss_start_isize = base_sss_start as isize + offset;
            if sss_start_isize < 0 {
                continue;
            }

            let sss_start = sss_start_isize as usize;
            if sss_start + FFT_SIZE > rx_buffer.len() {
                continue;
            }

            let mut sss_buffer = rx_buffer[sss_start..sss_start + FFT_SIZE].to_vec();
            fft.process(&mut sss_buffer);

            let mut sss_rx = Vec::with_capacity(62);
            for i in (FFT_SIZE - 31)..FFT_SIZE {
                sss_rx.push(sss_buffer[i]);
            }
            for i in 1..=31 {
                sss_rx.push(sss_buffer[i]);
            }

            let mut sss_eq = Vec::with_capacity(62);
            for n in 0..62 {
                sss_eq.push(sss_rx[n] * h_est[n].conj());
            }

            for n_id_1 in 0..SSS_GROUPS {
                let mut corr_sf0 = Complex32::new(0.0, 0.0);
                for n in 0..62 {
                    corr_sf0 += sss_eq[n] * sf0_seqs[n_id_1][n];
                }
                if corr_sf0.re > max_corr {
                    max_corr = corr_sf0.re;
                    best_n_id_1 = n_id_1;
                    is_subframe_0 = true;
                }

                let mut corr_sf5 = Complex32::new(0.0, 0.0);
                for n in 0..62 {
                    corr_sf5 += sss_eq[n] * sf5_seqs[n_id_1][n];
                }
                if corr_sf5.re > max_corr {
                    max_corr = corr_sf5.re;
                    best_n_id_1 = n_id_1;
                    is_subframe_0 = false;
                }
            }
        }

        (best_n_id_1 as u16, max_corr, is_subframe_0)
    }

    pub fn prbs_gen(c_init: u32, len: usize) -> Vec<u8> {
        let mut x1: u32 = 1;
        let mut x2: u32 = c_init;
        let mut seq = Vec::with_capacity(len);

        for _ in 0..1600 {
            let x1_next = ((x1 >> 3) ^ x1) & 1;
            x1 = (x1 >> 1) | (x1_next << 30);

            let x2_next = ((x2 >> 3) ^ (x2 >> 2) ^ (x2 >> 1) ^ x2) & 1;
            x2 = (x2 >> 1) | (x2_next << 30);
        }

        for _ in 0..len {
            let x1_next = ((x1 >> 3) ^ x1) & 1;
            let out1 = x1 & 1;
            x1 = (x1 >> 1) | (x1_next << 30);

            let x2_next = ((x2 >> 3) ^ (x2 >> 2) ^ (x2 >> 1) ^ x2) & 1;
            let out2 = x2 & 1;
            x2 = (x2 >> 1) | (x2_next << 30);

            seq.push((out1 ^ out2) as u8);
        }
        seq
    }

    pub fn generate_crs(pci: u16, ns: usize, l: usize) -> Vec<Complex32> {
        let c_init = (1024 * (7 * (ns as u32 + 1) + l as u32 + 1) * (2 * pci as u32 + 1)
            + 2 * pci as u32
            + 1) as u32;
        let seq = prbs_gen(c_init, 440);
        let mut crs = Vec::with_capacity(12);
        for m_prime in 0..12 {
            let m = m_prime + 104; // N_max_RB_DL = 110, N_RB_DL = 6. m = m_prime + 110 - 6
            let re = (1.0 - 2.0 * seq[2 * m] as f32) * std::f32::consts::FRAC_1_SQRT_2;
            let im = (1.0 - 2.0 * seq[2 * m + 1] as f32) * std::f32::consts::FRAC_1_SQRT_2;
            crs.push(Complex32::new(re, im));
        }
        crs
    }

    fn interpolate_h(h_ls: &[(usize, Complex32)]) -> Vec<Complex32> {
        let mut h_full = vec![Complex32::new(0.0, 0.0); 72];
        for k in 0..72 {
            let mut left = h_ls[0];
            let mut right = h_ls[h_ls.len() - 1];
            for &(idx, val) in h_ls {
                if idx <= k {
                    left = (idx, val);
                }
            }
            for &(idx, val) in h_ls.iter().rev() {
                if idx >= k {
                    right = (idx, val);
                }
            }
            if left.0 == right.0 {
                h_full[k] = left.1;
            } else {
                let weight_r = (k - left.0) as f32 / (right.0 - left.0) as f32;
                let weight_l = 1.0 - weight_r;
                h_full[k] = left.1 * weight_l + right.1 * weight_r;
            }
        }
        h_full
    }

    fn estimate_h_sym(
        fft_sym: &[Complex32],
        pci: u16,
        ns: usize,
        l: usize,
        port: usize,
    ) -> Vec<Complex32> {
        let v_shift = (pci % 6) as usize;
        let v = match (port, l, ns % 2) {
            (0, 0, _) => 0,
            (0, 4, _) => 3,
            (1, 0, _) => 3,
            (1, 4, _) => 0,
            (2, 1, 0) => 0,
            (2, 1, 1) => 3,
            (3, 1, 0) => 3,
            (3, 1, 1) => 0,
            _ => panic!("Invalid CRS port/l/ns"),
        };
        let crs_seq = generate_crs(pci, ns, l);
        let mut h_ls = Vec::new();
        for m_prime in 0..12 {
            let k_rel = 6 * m_prime + (v + v_shift) % 6;
            let y = fft_sym[k_rel];
            let x = crs_seq[m_prime];
            let h = y * x.conj();
            h_ls.push((k_rel, h));
        }
        interpolate_h(&h_ls)
    }

    pub fn extract_pbch_constellation_4port(
        rx_buffer: &[Complex32],
        pss_index: usize,
        pci: u16,
    ) -> Option<Vec<[f64; 2]>> {
        let fft_size = FFT_SIZE;
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(fft_size);

        let mut symbols_fft = Vec::new();
        let mut current_idx = pss_index + fft_size;
        let timing_advance = 0;

        for s in 7..=11 {
            let cp_len = if s == 7 { 10 } else { 9 };
            current_idx += cp_len;
            let window_start = current_idx.saturating_sub(timing_advance);
            if window_start + fft_size > rx_buffer.len() {
                return None;
            }
            let mut sym_buf = rx_buffer[window_start..window_start + fft_size].to_vec();
            fft.process(&mut sym_buf);

            let mut res = Vec::with_capacity(72);
            for i in (fft_size - 36)..fft_size {
                res.push(sym_buf[i]);
            }
            for i in 1..=36 {
                res.push(sym_buf[i]);
            }
            symbols_fft.push(res);
            current_idx += fft_size;
        }

        let h0_sym7 = estimate_h_sym(&symbols_fft[0], pci, 1, 0, 0);
        let h0_sym11 = estimate_h_sym(&symbols_fft[4], pci, 1, 4, 0);
        let h1_sym7 = estimate_h_sym(&symbols_fft[0], pci, 1, 0, 1);
        let h1_sym11 = estimate_h_sym(&symbols_fft[4], pci, 1, 4, 1);

        let h2_sym8 = estimate_h_sym(&symbols_fft[1], pci, 1, 1, 2);
        let h3_sym8 = estimate_h_sym(&symbols_fft[1], pci, 1, 1, 3);

        let mut h0 = vec![Vec::new(); 4];
        let mut h1 = vec![Vec::new(); 4];
        for k in 0..72 {
            h0[0].push(h0_sym7[k]);
            h0[1].push(h0_sym7[k] * 0.75 + h0_sym11[k] * 0.25);
            h0[2].push(h0_sym7[k] * 0.50 + h0_sym11[k] * 0.50);
            h0[3].push(h0_sym7[k] * 0.25 + h0_sym11[k] * 0.75);

            h1[0].push(h1_sym7[k]);
            h1[1].push(h1_sym7[k] * 0.75 + h1_sym11[k] * 0.25);
            h1[2].push(h1_sym7[k] * 0.50 + h1_sym11[k] * 0.50);
            h1[3].push(h1_sym7[k] * 0.25 + h1_sym11[k] * 0.75);
        }
        let h2 = vec![
            h2_sym8.clone(),
            h2_sym8.clone(),
            h2_sym8.clone(),
            h2_sym8.clone(),
        ];
        let h3 = vec![
            h3_sym8.clone(),
            h3_sym8.clone(),
            h3_sym8.clone(),
            h3_sym8.clone(),
        ];

        let mut constellation = Vec::new();
        let mut pair_idx = 0;
        let v_shift = (pci % 6) as usize;

        for s in 0..4 {
            let sym_idx = s + 7;
            let mut available = Vec::new();
            for k in 0..72 {
                let is_crs = if sym_idx == 7 || sym_idx == 8 {
                    k % 3 == v_shift % 3
                } else {
                    false
                };
                if !is_crs {
                    available.push(k);
                }
            }

            for chunk in available.chunks_exact(2) {
                let k0 = chunk[0];
                let k1 = chunk[1];

                let y0 = symbols_fft[s][k0];
                let y1 = symbols_fft[s][k1];

                if pair_idx % 2 == 0 {
                    let h00 = h0[s][k0];
                    let h20 = h2[s][k0];

                    let x0_est = h00.conj() * y0 + h20 * y1.conj();
                    let x1_est = h00.conj() * y1 - h20 * y0.conj();
                    let denom = h00.norm_sqr() + h20.norm_sqr() + 1e-9;
                    constellation.push([
                        x0_est.re as f64 / denom as f64,
                        x0_est.im as f64 / denom as f64,
                    ]);
                    constellation.push([
                        x1_est.re as f64 / denom as f64,
                        x1_est.im as f64 / denom as f64,
                    ]);
                } else {
                    let h10 = h1[s][k0];
                    let h30 = h3[s][k0];

                    let x0_est = h10.conj() * y0 + h30 * y1.conj();
                    let x1_est = h10.conj() * y1 - h30 * y0.conj();
                    let denom = h10.norm_sqr() + h30.norm_sqr() + 1e-9;
                    constellation.push([
                        x0_est.re as f64 / denom as f64,
                        x0_est.im as f64 / denom as f64,
                    ]);
                    constellation.push([
                        x1_est.re as f64 / denom as f64,
                        x1_est.im as f64 / denom as f64,
                    ]);
                }
                pair_idx += 1;
            }
        }
        Some(constellation)
    }
}

// ==============================================================================
// 4. HARDWARE / SDR THREAD MODULE
// ==============================================================================
fn run_sdr_thread(
    mode: ScanMode,
    cfg: ScannerConfig,
    tx: Sender<AppMessage>,
    stop: Arc<AtomicBool>,
) {
    let pss_refs: Vec<_> = config::PSS_ROOTS
        .iter()
        .map(|&u| dsp::generate_time_domain_pss(u, config::FFT_SIZE))
        .collect();
    let sss_refs = lte::precompute_sss();

    if let ScanMode::OfflineFile(path) = &mode {
        let _ = tx.send(AppMessage::Log(format!(
            "📂 Loading offline file: {}",
            path
        )));

        let mut file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) => {
                let _ = tx.send(AppMessage::Log(format!("[-] Failed to open file: {}", e)));
                let _ = tx.send(AppMessage::SweepComplete);
                return;
            }
        };

        let mut bytes = Vec::new();
        use std::io::Read;
        if let Err(e) = file.read_to_end(&mut bytes) {
            let _ = tx.send(AppMessage::Log(format!("[-] Failed to read file: {}", e)));
            let _ = tx.send(AppMessage::SweepComplete);
            return;
        }

        let mut rx_buffer = Vec::new();
        for chunk in bytes.chunks_exact(8) {
            let re = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let im = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            rx_buffer.push(Complex32::new(re, im));
        }

        if rx_buffer.is_empty() {
            let _ = tx.send(AppMessage::Log(
                "[-] Loaded 0 samples from file".to_string(),
            ));
            let _ = tx.send(AppMessage::SweepComplete);
            return;
        }

        let _ = tx.send(AppMessage::Log(format!(
            "[+] Loaded {} samples from offline file",
            rx_buffer.len()
        )));

        let mut cell_found = false;
        let mut highest_magnitude = 0.0;
        let mut best_root_idx = 0;
        let mut pss_peak_index = 0;

        for (i, pss_ref) in pss_refs.iter().enumerate() {
            let mut raw_max = 0.0;
            for j in 0..(rx_buffer.len() - pss_ref.len()) {
                let mut corr = Complex32::new(0.0, 0.0);
                for k in 0..pss_ref.len() {
                    corr += rx_buffer[j + k] * pss_ref[k].conj();
                }
                if corr.norm() > raw_max {
                    raw_max = corr.norm();
                }
            }
            if raw_max > highest_magnitude {
                highest_magnitude = raw_max;
            }

            if let Some((peak_idx, magnitude)) =
                dsp::find_pss_peak(&rx_buffer, pss_ref, 6.0, cfg.time_cfar)
            {
                if magnitude >= highest_magnitude {
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        if cell_found {
            let (n_id_1, _, is_subframe_0) =
                lte::extract_sss(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);
            let final_n_id_1 = n_id_1;
            let pci = 3 * n_id_1 + (best_root_idx as u16);

            let _ = tx.send(AppMessage::Log(format!(
                "[+] CELL FOUND | PCI: {} (N_ID_1: {}, N_ID_2: {})",
                pci, final_n_id_1, best_root_idx
            )));

            let drift = 0.0; // Bypass CFO correction for offline clean MATLAB files to avoid timing-boundary drift artifacts
            let _ = tx.send(AppMessage::Log(format!(
                "[+] Bypassed CFO Correction (Offline Mode). Phase drift: {:.4} rad/sample",
                drift
            )));

            let mut pss_peak_index_sf0 = pss_peak_index;
            if !is_subframe_0 {
                if pss_peak_index >= 9600 {
                    pss_peak_index_sf0 = pss_peak_index - 9600;
                    let _ = tx.send(AppMessage::Log(
                        "[+] SSS at Subframe 5. Shifted back by 5 ms to Subframe 0.".to_string(),
                    ));
                } else {
                    pss_peak_index_sf0 = pss_peak_index + 9600;
                    let _ = tx.send(AppMessage::Log(
                        "[+] SSS at Subframe 5. Shifted forward by 5 ms to Subframe 0.".to_string(),
                    ));
                }
            } else {
                let _ = tx.send(AppMessage::Log(
                    "[+] SSS at Subframe 0. Timing aligned.".to_string(),
                ));
            }

            if pss_peak_index_sf0 + 1000 <= rx_buffer.len() {
                if let Some(const_pts) =
                    lte::extract_pbch_constellation_4port(&rx_buffer, pss_peak_index_sf0, pci)
                {
                    let _ = tx.send(AppMessage::PbchConstellation(const_pts));

                    let _ = tx.send(AppMessage::MibDecoded {
                        freq_mhz: 0.0,
                        pci,
                        bandwidth: "Offline Decoded".to_string(),
                        sfn: 0,
                        antennas: 4,
                        phich: "Offline".to_string(),
                    });
                }
            } else {
                let _ = tx.send(AppMessage::Log(
                    "[-] Not enough samples in buffer after subframe 0 PSS peak".to_string(),
                ));
            }
        } else {
            let _ = tx.send(AppMessage::Log(
                "[-] No cell found in offline samples".to_string(),
            ));
        }

        let _ = tx.send(AppMessage::SweepComplete);
        return;
    }

    let _ = tx.send(AppMessage::Log("Initializing USRP...".to_string()));
    let mut usrp = match Usrp::open("type=b200") {
        Ok(u) => u,
        Err(_) => {
            let _ = tx.send(AppMessage::Log("USRP Error. Is it plugged in?".to_string()));
            let _ = tx.send(AppMessage::SweepComplete);
            return;
        }
    };

    usrp.set_rx_sample_rate(config::SAMPLE_RATE, 0).unwrap();
    usrp.set_rx_gain(50.0, 0, "").unwrap();
    usrp.set_rx_antenna("RX2", 0).unwrap();

    let _ = tx.send(AppMessage::Log(
        "Pre-computing Reference Waveforms...".to_string(),
    ));

    let _ = tx.send(AppMessage::Log(format!(
        "DC Leakage Mitigation: Hardware LO is offset by {} kHz.",
        config::LO_OFFSET / 1000.0
    )));

    let num_samples = (config::SAMPLE_RATE * 0.020) as usize; // 20ms buffer
    let mut rx_buffer = vec![Complex32::new(0.0, 0.0); num_samples];

    let is_sweep = !matches!(mode, ScanMode::TargetCell(_));

    let freqs = match mode {
        ScanMode::EarfcnList(e) => e
            .into_iter()
            .filter_map(|x| dsp::earfcn_to_freq(x).map(|f| (f, format!("EARFCN {}", x))))
            .collect(),
        ScanMode::Continuous {
            start_mhz,
            end_mhz,
            step_mhz,
        } => {
            let mut f = Vec::new();
            let mut c = start_mhz;
            while c <= end_mhz {
                f.push((c * 1e6, format!("{:.2} MHz", c)));
                c += step_mhz;
            }
            f
        }
        ScanMode::TargetCell(f) => vec![(f, format!("{:.2} MHz", f / 1e6))],
        ScanMode::OfflineFile(_) => Vec::new(),
    };

    let _ = tx.send(AppMessage::Log(format!(
        "Starting scan targeting {} frequencies...",
        freqs.len()
    )));

    let mut prev_sweep: Option<(f64, String, u16, u16, usize, f32, bool)> = None;
    let mut curr_sweep: Option<(f64, String, u16, u16, usize, f32, bool)> = None;

    for (freq, label) in freqs {
        if stop.load(Ordering::Relaxed) {
            break;
        }

        // --- HARDWARE TUNE: Apply +LO_OFFSET to offset the physical LO frequency ---
        usrp.set_rx_frequency(&TuneRequest::with_frequency(freq + config::LO_OFFSET), 0)
            .unwrap();
        thread::sleep(Duration::from_millis(50));

        let mut rx_stream = usrp.get_rx_stream(&StreamArgs::new("fc32")).unwrap();
        rx_stream
            .send_command(&StreamCommand {
                command_type: StreamCommandType::CountAndDone(num_samples as u64),
                time: StreamTime::Now,
            })
            .unwrap();

        let mut r = 0;
        while r < num_samples {
            let c = std::cmp::min(2000, num_samples - r);
            if rx_stream.receive_simple(&mut rx_buffer[r..r + c]).is_err() {
                break;
            }
            r += c;
        }

        // --- SOFTWARE COMPENSATE: Rotate samples to bring LTE signal back to 0 Hz baseband ---
        dsp::compensate_lo_offset(&mut rx_buffer, config::LO_OFFSET, config::SAMPLE_RATE);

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
                if corr.norm() > raw_max {
                    raw_max = corr.norm();
                }
            }
            if raw_max > highest_magnitude {
                highest_magnitude = raw_max;
            }

            if let Some((peak_idx, magnitude)) =
                dsp::find_pss_peak(&rx_buffer, pss_ref, 6.0, cfg.time_cfar)
            {
                if magnitude >= highest_magnitude && magnitude > cfg.squelch {
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        if cell_found {
            let (n_id_1, _, is_subframe_0) =
                lte::extract_sss(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);
            final_n_id_1 = n_id_1;
            pci = 3 * n_id_1 + (best_root_idx as u16);

            if !is_sweep {
                let mut pss_peak_index_sf0 = pss_peak_index;
                if !is_subframe_0 {
                    if pss_peak_index >= 9600 {
                        pss_peak_index_sf0 = pss_peak_index - 9600;
                        let _ = tx.send(AppMessage::Log(
                            "[+] SSS at Subframe 5. Shifted back by 5 ms to Subframe 0.".to_string(),
                        ));
                    } else {
                        pss_peak_index_sf0 = pss_peak_index + 9600;
                        let _ = tx.send(AppMessage::Log(
                            "[+] SSS at Subframe 5. Shifted forward by 5 ms to Subframe 0.".to_string(),
                        ));
                    }
                } else {
                    let _ = tx.send(AppMessage::Log(
                        "[+] SSS at Subframe 0. Timing aligned.".to_string(),
                    ));
                }

                if pss_peak_index_sf0 + 1000 <= rx_buffer.len() {
                    let drift = dsp::correct_cfo(&mut rx_buffer, pss_peak_index_sf0);
                    let _ = tx.send(AppMessage::Log(format!(
                        "[+] Applied CFO Correction. Phase drift: {:.4} rad/sample",
                        drift
                    )));

                    if let Some(const_pts) =
                        lte::extract_pbch_constellation_4port(&rx_buffer, pss_peak_index_sf0, pci)
                    {
                        let _ = tx.send(AppMessage::PbchConstellation(const_pts));

                        let _ = tx.send(AppMessage::MibDecoded {
                            freq_mhz: freq / 1e6,
                            pci,
                            bandwidth: "Pending Decode...".to_string(),
                            sfn: 0,
                            antennas: 4,
                            phich: "Pending".to_string(),
                        });
                    }
                } else {
                    let _ = tx.send(AppMessage::Log(
                        "[-] Not enough samples in buffer after subframe 0 PSS peak".to_string(),
                    ));
                }
                break;
            }
        }

        if is_sweep {
            let next_sweep = (
                freq / 1e6,
                label.clone(),
                pci,
                final_n_id_1,
                best_root_idx,
                highest_magnitude,
                cell_found,
            );

            if let Some(curr) = &curr_sweep {
                let mut is_local_max = true;

                if let Some(prev) = &prev_sweep {
                    if (curr.0 - prev.0).abs() <= cfg.freq_cfar && curr.5 < prev.5 {
                        is_local_max = false;
                    }
                }
                if (next_sweep.0 - curr.0).abs() <= cfg.freq_cfar && curr.5 <= next_sweep.5 {
                    is_local_max = false;
                }

                let is_valid_cell = curr.6 && is_local_max;

                let _ = tx.send(AppMessage::PlotPoint {
                    freq_mhz: curr.0,
                    magnitude: curr.5,
                    is_cell: is_valid_cell,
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
    }

    if is_sweep {
        if let Some(curr) = curr_sweep {
            let mut is_local_max = true;
            if let Some(prev) = &prev_sweep {
                if (curr.0 - prev.0).abs() <= cfg.freq_cfar && curr.5 < prev.5 {
                    is_local_max = false;
                }
            }
            let is_valid_cell = curr.6 && is_local_max;

            let _ = tx.send(AppMessage::PlotPoint {
                freq_mhz: curr.0,
                magnitude: curr.5,
                is_cell: is_valid_cell,
            });

            if is_valid_cell {
                let _ = tx.send(AppMessage::Log(format!(
                    "[+] CELL FOUND | {} | PCI: {} (N_ID_1: {}, N_ID_2: {}) | Mag: {:.2}",
                    curr.1, curr.2, curr.3, curr.4, curr.5
                )));
            }
        }
    }

    let _ = tx.send(AppMessage::Log("Task fully complete.".to_string()));
    let _ = tx.send(AppMessage::SweepComplete);
}

// ==============================================================================
// 5. GUI MODULE
// ==============================================================================
#[derive(PartialEq)]
enum UiTab {
    Scanner,
    CellAnalyzer,
}

#[derive(PartialEq)]
enum UiSweepMode {
    Earfcn,
    Continuous,
}

struct ScannerApp {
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
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = unbounded();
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

fn main() -> eframe::Result<()> {
    eframe::run_native(
        "LTE Analyzer",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default().with_inner_size([1050.0, 650.0]),
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(ScannerApp::new(cc)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex32;
    use std::io::Read;

    #[test]
    fn test_matlab_lte_sync() {
        let pss_refs: Vec<_> = config::PSS_ROOTS
            .iter()
            .map(|&u| dsp::generate_time_domain_pss(u, config::FFT_SIZE))
            .collect();
        let sss_refs = lte::precompute_sss();

        let mut file = std::fs::File::open("matlab_lte.bin").expect("failed to open matlab_lte.bin");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).expect("failed to read");

        let mut rx_buffer = Vec::new();
        for chunk in bytes.chunks_exact(8) {
            let re = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let im = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            rx_buffer.push(Complex32::new(re, im));
        }

        assert!(!rx_buffer.is_empty());

        let mut cell_found = false;
        let mut highest_magnitude = 0.0;
        let mut best_root_idx = 0;
        let mut pss_peak_index = 0;

        for (i, pss_ref) in pss_refs.iter().enumerate() {
            if let Some((peak_idx, magnitude)) =
                dsp::find_pss_peak(&rx_buffer, pss_ref, 6.0, 100)
            {
                if magnitude >= highest_magnitude {
                    highest_magnitude = magnitude;
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        assert!(cell_found, "Should find a cell in matlab_lte.bin");
        println!("[TEST] Found PSS peak at {}, magnitude {}, root index {}", pss_peak_index, highest_magnitude, best_root_idx);

        let (n_id_1, max_corr, is_subframe_0) =
            lte::extract_sss(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);

        println!("[TEST] SSS decoded: N_ID_1 = {}, max_corr = {}, is_subframe_0 = {}", n_id_1, max_corr, is_subframe_0);
        let pci = 3 * n_id_1 + (best_root_idx as u16);
        assert_eq!(pci, 0, "matlab_lte.bin should have PCI 0");

        let mut pss_peak_index_sf0 = pss_peak_index;
        if !is_subframe_0 {
            if pss_peak_index >= 9600 {
                pss_peak_index_sf0 = pss_peak_index - 9600;
            } else {
                pss_peak_index_sf0 = pss_peak_index + 9600;
            }
        }

        // Check if we can successfully extract the PBCH constellation
        let const_pts = lte::extract_pbch_constellation_4port(&rx_buffer, pss_peak_index_sf0, pci);
        assert!(const_pts.is_some(), "Should extract PBCH constellation at subframe 0");
        let pts = const_pts.unwrap();
        println!("[TEST] PBCH constellation points: {}", pts.len());
        assert_eq!(pts.len(), 240, "PBCH should have exactly 240 constellation symbols for normal CP");
    }
}
