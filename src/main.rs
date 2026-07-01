pub mod config;
pub mod dsp;
pub mod gui;
pub mod lte;
pub mod sdr;

pub use config::{AppMessage, ScanMode, ScannerConfig};

fn main() -> eframe::Result<()> {
    gui::run_gui()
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

        let mut file =
            std::fs::File::open("matlab_lte.bin").expect("failed to open matlab_lte.bin");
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
            if let Some((peak_idx, magnitude)) = dsp::find_pss_peak(&rx_buffer, pss_ref, 6.0, 100) {
                if magnitude >= highest_magnitude {
                    highest_magnitude = magnitude;
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        assert!(cell_found, "Should find a cell in matlab_lte.bin");
        println!(
            "[TEST] Found PSS peak at {}, magnitude {}, root index {}",
            pss_peak_index, highest_magnitude, best_root_idx
        );

        let (n_id_1, max_corr, is_subframe_0) =
            lte::extract_sss(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);

        println!(
            "[TEST] SSS decoded: N_ID_1 = {}, max_corr = {}, is_subframe_0 = {}",
            n_id_1, max_corr, is_subframe_0
        );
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
        assert!(
            const_pts.is_some(),
            "Should extract PBCH constellation at subframe 0"
        );
        let pts = const_pts.unwrap();
        println!("[TEST] PBCH constellation points: {}", pts.len());
        assert_eq!(
            pts.len(),
            240,
            "PBCH should have exactly 240 constellation symbols for normal CP"
        );

        // Decode MIB and check results
        let mib_opt = lte::decode_mib(&rx_buffer, pss_peak_index_sf0, pci, is_subframe_0);
        assert!(mib_opt.is_some(), "Should decode MIB successfully");
        let mib = mib_opt.unwrap();
        println!("[TEST] Decoded MIB: {:?}", mib);
        assert_eq!(mib.bandwidth, "1.4 MHz (6 PRB)");
        assert_eq!(mib.sfn, 0);
        assert_eq!(mib.antennas, 4);
        assert_eq!(mib.phich, "Normal, Resource: 1/6");
    }

    #[test]
    fn test_recent_samples() {
        let pss_refs: Vec<_> = config::PSS_ROOTS
            .iter()
            .map(|&u| dsp::generate_time_domain_pss(u, config::FFT_SIZE))
            .collect();
        let sss_refs = lte::precompute_sss();

        let mut file =
            std::fs::File::open("recent_samples.bin").expect("failed to open recent_samples.bin");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).expect("failed to read");

        let mut rx_buffer = Vec::new();
        for chunk in bytes.chunks_exact(8) {
            let re = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let im = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            rx_buffer.push(Complex32::new(re, im));
        }

        if rx_buffer.len() != 38400 && rx_buffer.len() != 76800 {
            println!("[RECENT TEST] Skipping test because recent_samples.bin is a wide-bandwidth recording ({} samples)", rx_buffer.len());
            return;
        }

        assert!(!rx_buffer.is_empty());

        let mut cell_found = false;
        let mut highest_magnitude = 0.0;
        let mut best_root_idx = 0;
        let mut pss_peak_index = 0;

        for (i, pss_ref) in pss_refs.iter().enumerate() {
            if let Some((peak_idx, magnitude)) = dsp::find_pss_peak(&rx_buffer, pss_ref, 6.0, 100) {
                if magnitude >= highest_magnitude {
                    highest_magnitude = magnitude;
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        assert!(cell_found, "Should find a cell in recent_samples.bin");
        println!(
            "[RECENT TEST] Found PSS peak at {}, magnitude {}, root index {}",
            pss_peak_index, highest_magnitude, best_root_idx
        );

        let (n_id_1, max_corr, is_subframe_0) =
            lte::extract_sss(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);

        println!(
            "[RECENT TEST] SSS decoded: N_ID_1 = {}, max_corr = {}, is_subframe_0 = {}",
            n_id_1, max_corr, is_subframe_0
        );
        let pci = 3 * n_id_1 + (best_root_idx as u16);
        println!("[RECENT TEST] PCI = {}", pci);

        let mut pss_peak_index_sf0 = pss_peak_index;
        if !is_subframe_0 {
            if pss_peak_index >= 9600 {
                pss_peak_index_sf0 = pss_peak_index - 9600;
            } else {
                pss_peak_index_sf0 = pss_peak_index + 9600;
            }
        }

        // Decode MIB and check results
        let mib_opt = lte::decode_mib(&rx_buffer, pss_peak_index_sf0, pci, is_subframe_0);
        println!("[RECENT TEST] Decoded MIB: {:?}", mib_opt);
    }

    #[test]
    fn test_rate_recover_debug() {
        let mut full_input = vec![0.0f32; 1920];
        let llr_test = vec![
            1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0,
            -1.0, 1.0, 1.0, 1.0,
        ];
        let scram_seq = lte::prbs_gen(0, 1920);
        let mut descrambled_llr = vec![0.0f32; 480];
        for i in 0..20 {
            let coef = if scram_seq[i] == 0 { 1.0 } else { -1.0 };
            descrambled_llr[i] = llr_test[i] * coef;
        }
        full_input[0..480].copy_from_slice(&descrambled_llr);

        let out_conv = lte::rate_recover_convolutional(&full_input, 120);

        println!(
            "Rust convolutional rate recovery first 20: {:?}",
            &out_conv[0..20]
        );
    }
}
