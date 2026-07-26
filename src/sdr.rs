use crossbeam_channel::Sender;
use num_complex::Complex32;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::Duration;
use uhd::{StreamArgs, StreamCommand, StreamCommandType, StreamTime, TuneRequest, Usrp};

use crate::config::{self, AppMessage, ScanMode, ScannerConfig};
use crate::dsp;
use crate::lte;

pub fn run_sdr_thread(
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
                let (decoded_mib, pbch_const) = if let Some((mib, const_pts)) =
                    lte::decode_mib_with_constellation(
                        &rx_buffer,
                        pss_peak_index_sf0,
                        pci,
                        is_subframe_0,
                    ) {
                    (Some(mib), Some(const_pts))
                } else {
                    (
                        None,
                        lte::extract_pbch_constellation_4port(&rx_buffer, pss_peak_index_sf0, pci),
                    )
                };

                if let Some(const_pts) = pbch_const {
                    let _ = tx.send(AppMessage::PbchConstellation(const_pts));
                }

                if let Some(mib) = decoded_mib {
                    let _ = tx.send(AppMessage::MibDecoded {
                        freq_mhz: 0.0,
                        pci,
                        bandwidth: mib.bandwidth.clone(),
                        sfn: mib.sfn,
                        antennas: mib.antennas,
                        phich: mib.phich.clone(),
                    });
                    let _ = tx.send(AppMessage::Log(format!(
                        "[+] Decoded MIB: BW={}, SFN={}, Ports={}",
                        mib.bandwidth, mib.sfn, mib.antennas
                    )));
                } else {
                    let _ = tx.send(AppMessage::Log(
                        "[-] MIB Decoding failed (CRC mismatch)".to_string(),
                    ));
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

    let num_samples = (config::SAMPLE_RATE * 0.400) as usize; // 400ms (0.4 sec) buffer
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

        let mut cell_found = false;
        let mut highest_magnitude = 0.0;
        let mut best_root_idx = 0;
        let mut final_n_id_1 = 0;
        let mut pci = 0;

        loop {
            if stop.load(Ordering::Relaxed) {
                break;
            }

            rx_stream
                .send_command(&StreamCommand {
                    command_type: StreamCommandType::CountAndDone(num_samples as u64),
                    time: StreamTime::Now,
                })
                .unwrap();

            let mut r = 0;
            while r < num_samples {
                let c = std::cmp::min(2000, num_samples - r);
                match rx_stream.receive_simple(&mut rx_buffer[r..r + c]) {
                    Ok(metadata) => {
                        let received = metadata.samples();
                        if received == 0 {
                            thread::sleep(Duration::from_micros(10));
                            continue;
                        }
                        r += received;
                    }
                    Err(_) => {
                        break;
                    }
                }
            }

            // --- SOFTWARE COMPENSATE: Rotate samples to bring LTE signal back to 0 Hz baseband ---
            dsp::compensate_lo_offset(&mut rx_buffer, config::LO_OFFSET, config::SAMPLE_RATE);

            if !is_sweep {
                // Save the raw captured samples (after LO offset compensation) to recent_samples.bin
                let mut file_bytes = Vec::with_capacity(rx_buffer.len() * 8);
                for sample in &rx_buffer {
                    file_bytes.extend_from_slice(&sample.re.to_le_bytes());
                    file_bytes.extend_from_slice(&sample.im.to_le_bytes());
                }
                if let Err(e) = std::fs::write("recent_samples.bin", file_bytes) {
                    let _ = tx.send(AppMessage::Log(format!("[-] Failed to write recent_samples.bin: {}", e)));
                } else {
                    let _ = tx.send(AppMessage::Log("[+] Saved captured samples to recent_samples.bin".to_string()));
                }
            }

            cell_found = false;
            highest_magnitude = 0.0;
            best_root_idx = 0;
            let mut pss_peak_index = 0;
            final_n_id_1 = 0;
            pci = 0;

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
                                "[+] SSS at Subframe 5. Shifted back by 5 ms to Subframe 0."
                                    .to_string(),
                            ));
                        } else {
                            pss_peak_index_sf0 = pss_peak_index + 9600;
                            let _ = tx.send(AppMessage::Log(
                                "[+] SSS at Subframe 5. Shifted forward by 5 ms to Subframe 0."
                                    .to_string(),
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

                        if !is_sweep {
                            // Overwrite recent_samples.bin with the CFO-corrected 1.92 MHz samples
                            let mut file_bytes = Vec::with_capacity(rx_buffer.len() * 8);
                            for sample in &rx_buffer {
                                file_bytes.extend_from_slice(&sample.re.to_le_bytes());
                                file_bytes.extend_from_slice(&sample.im.to_le_bytes());
                            }
                            if let Err(e) = std::fs::write("recent_samples.bin", file_bytes) {
                                let _ = tx.send(AppMessage::Log(format!("[-] Failed to save CFO-corrected recent_samples.bin: {}", e)));
                            }
                        }

                        let (decoded_mib, pbch_const) = if let Some((mib, const_pts)) =
                            lte::decode_mib_with_constellation(
                                &rx_buffer,
                                pss_peak_index_sf0,
                                pci,
                                is_subframe_0,
                            ) {
                            (Some(mib), Some(const_pts))
                        } else {
                            (
                                None,
                                lte::extract_pbch_constellation_4port(
                                    &rx_buffer,
                                    pss_peak_index_sf0,
                                    pci,
                                ),
                            )
                        };

                        if let Some(const_pts) = pbch_const {
                            let _ = tx.send(AppMessage::PbchConstellation(const_pts));
                        }

                        if let Some(mib) = decoded_mib {
                            let _ = tx.send(AppMessage::MibDecoded {
                                freq_mhz: freq / 1e6,
                                pci,
                                bandwidth: mib.bandwidth.clone(),
                                sfn: mib.sfn,
                                antennas: mib.antennas,
                                phich: mib.phich.clone(),
                            });
                            let _ = tx.send(AppMessage::Log(format!(
                                "[+] Decoded MIB: BW={}, SFN={}, Ports={}",
                                mib.bandwidth, mib.sfn, mib.antennas
                            )));

                            // If wide bandwidth is detected and we are in targeted analyzer mode (not sweep), re-capture at full bandwidth sample rate to record full SIB1/PDCCH/PDSCH
                            let high_sample_rate = match mib.bandwidth.as_str() {
                                "3 MHz (15 PRB)" => Some(3.84e6),
                                "5 MHz (25 PRB)" => Some(7.68e6),
                                "10 MHz (50 PRB)" => Some(15.36e6),
                                "15 MHz (75 PRB)" => Some(23.04e6),
                                "20 MHz (100 PRB)" => Some(30.72e6),
                                _ => None,
                            };

                            if !is_sweep {
                                if let Some(rate) = high_sample_rate {
                                    let _ = tx.send(AppMessage::Log(format!(
                                        "[+] Wide bandwidth ({}) detected. Re-capturing at {:.2} MHz to record full PDCCH/PDSCH/SIB1 signal...",
                                        mib.bandwidth, rate / 1e6
                                    )));

                                    // 1. Stop current rx stream
                                    std::mem::drop(rx_stream);

                                    // 2. Set new sample rate on USRP
                                    usrp.set_rx_sample_rate(rate, 0).unwrap();
                                    thread::sleep(Duration::from_millis(50));

                                    // 3. Recreate rx stream
                                    let mut high_rx_stream = usrp.get_rx_stream(&StreamArgs::new("fc32")).unwrap();

                                    // 4. Allocate buffer for 400ms (0.4 sec) at the high sample rate
                                    let high_num_samples = (rate * 0.400) as usize;
                                    let mut high_rx_buffer = vec![Complex32::new(0.0, 0.0); high_num_samples];

                                    // 5. Capture the samples
                                    high_rx_stream
                                        .send_command(&StreamCommand {
                                            command_type: StreamCommandType::CountAndDone(high_num_samples as u64),
                                            time: StreamTime::Now,
                                        })
                                        .unwrap();

                                    let mut r = 0;
                                    while r < high_num_samples {
                                        let c = std::cmp::min(2000, high_num_samples - r);
                                        match high_rx_stream.receive_simple(&mut high_rx_buffer[r..r + c]) {
                                            Ok(metadata) => {
                                                let received = metadata.samples();
                                                if received == 0 {
                                                    thread::sleep(Duration::from_micros(10));
                                                    continue;
                                                }
                                                r += received;
                                            }
                                            Err(_) => {
                                                break;
                                            }
                                        }
                                    }

                                    // 6. Compensate LO offset on the high-sample-rate buffer
                                    dsp::compensate_lo_offset(&mut high_rx_buffer, config::LO_OFFSET, rate);

                                    // 6b. Estimate & correct fresh CFO on high-sample-rate buffer using its own PSS peak
                                    let high_fft_size = (rate / 1.92e6 * 128.0) as usize;
                                    let (high_cp0, high_cpn) = (high_fft_size * 80 / 1024, high_fft_size * 72 / 1024);
                                    let high_pss_ref = dsp::generate_time_domain_pss(config::PSS_ROOTS[best_root_idx], high_fft_size);
                                    if let Some((high_peak, _)) = dsp::find_pss_peak(&high_rx_buffer, &high_pss_ref, 2.0, cfg.time_cfar) {
                                        let high_cfo = dsp::correct_cfo_generic(&mut high_rx_buffer, high_peak, high_fft_size, high_cp0, high_cpn);
                                        let _ = tx.send(AppMessage::Log(format!(
                                            "[+] Fresh High-rate CFO Estimated & Corrected on capture: {:.4} rad/sample",
                                            high_cfo
                                        )));
                                    }

                                    // 7. Save high-sample-rate buffer to recent_samples.bin
                                    let mut file_bytes = Vec::with_capacity(high_rx_buffer.len() * 8);
                                    for sample in &high_rx_buffer {
                                        file_bytes.extend_from_slice(&sample.re.to_le_bytes());
                                        file_bytes.extend_from_slice(&sample.im.to_le_bytes());
                                    }
                                    if let Err(e) = std::fs::write("recent_samples.bin", file_bytes) {
                                        let _ = tx.send(AppMessage::Log(format!(
                                            "[-] Failed to write recent_samples.bin: {}", e
                                        )));
                                    } else {
                                        let _ = tx.send(AppMessage::Log(format!(
                                            "[+] Saved full-bandwidth capture ({:.2} MHz, {} samples) to recent_samples.bin",
                                            rate / 1e6, high_rx_buffer.len()
                                        )));
                                    }

                                    // 8. Restore the USRP sample rate back to 1.92 MHz and recreate rx_stream
                                    std::mem::drop(high_rx_stream);
                                    usrp.set_rx_sample_rate(config::SAMPLE_RATE, 0).unwrap();
                                    thread::sleep(Duration::from_millis(50));
                                    rx_stream = usrp.get_rx_stream(&StreamArgs::new("fc32")).unwrap();
                                } else {
                                    let _ = tx.send(AppMessage::Log(
                                        "[+] MIB decoded successfully. Saved 1.92 MHz capture to recent_samples.bin.".to_string(),
                                    ));
                                }

                                break;
                            }
                        } else {
                            let _ = tx.send(AppMessage::Log(
                                "[-] MIB Decoding failed (CRC mismatch)".to_string(),
                            ));
                        }
                    } else {
                        let _ = tx.send(AppMessage::Log(
                            "[-] Not enough samples in buffer after subframe 0 PSS peak".to_string(),
                        ));
                    }
                }
            } else if !is_sweep {
                let _ = tx.send(AppMessage::Log("[-] No cell found in this window".to_string()));
            }

            if is_sweep {
                break;
            }

            thread::sleep(Duration::from_millis(100));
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
