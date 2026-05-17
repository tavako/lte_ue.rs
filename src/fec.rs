/// Reverses the 3GPP Rate Matching (Puncturing/Repetition)
/// Converts the 1920 PBCH soft bits back to the 120 bits needed for Viterbi
pub fn rate_dematch_pbch(descrambled_llrs: &[f32]) -> Vec<f32> {
    // The PBCH transmits 1920 bits over 4 subframes.
    // The actual encoded payload is only 40 bits * 3 (Rate 1/3) = 120 bits.
    // Rate matching cyclically repeats these 120 bits 16 times (16 * 120 = 1920).
    
    let mut dematched = vec![0.0; 120];
    
    for (i, &llr) in descrambled_llrs.iter().enumerate() {
        // By adding the Log-Likelihood Ratios (LLRs) together, we mathematically 
        // combine the 16 redundant transmissions to pull the signal out of the noise.
        dematched[i % 120] += llr; 
    }
    
    dematched
}

/// Viterbi Decoder for LTE 1/3 Rate Tail-Biting Convolutional Code (K=7)
/// Inputs 120 LLRs and outputs the 40 hard bits (5 bytes: 3 for MIB, 2 for CRC).
pub fn viterbi_decode(rate_dematched_llrs: &[f32]) -> Result<[u8; 5], &'static str> {
    if rate_dematched_llrs.len() != 120 {
        return Err("Dematched LLR buffer must be exactly 120 bits long");
    }

    // 64 states for constraint length K=7
    let mut metrics = [0.0f32; 64];
    let mut paths = [0u64; 64]; // u64 perfectly holds our 40-bit payload history

    // LTE Generator Polynomials (Octal: 133, 171, 165)
    // Reversed because the shift register shifts left (D^0 is at LSB)
    let poly0: usize = 0x6D; 
    let poly1: usize = 0x4F;
    let poly2: usize = 0x57;

    // Because LTE uses a Tail-Biting code (the shift register doesn't start at 0, 
    // it starts with the last 6 bits of the payload), we run the 40-bit Viterbi loop 
    // twice. The first run acts as a "warm-up" to converge on the correct starting state.
    for _run in 0..2 {
        for i in 0..40 {
            let l0 = rate_dematched_llrs[i * 3];
            let l1 = rate_dematched_llrs[i * 3 + 1];
            let l2 = rate_dematched_llrs[i * 3 + 2];

            let mut next_metrics = [-1_000_000.0f32; 64];
            let mut next_paths = [0u64; 64];

            for prev_state in 0..64 {
                for input_bit in 0..2 {
                    // Shift register state transition
                    let shift_reg = (prev_state << 1) | input_bit;
                    let next_state = shift_reg & 0x3F; // Keep only bottom 6 bits

                    // Calculate expected parity bits
                    let p0 = (shift_reg & poly0).count_ones() % 2;
                    let p1 = (shift_reg & poly1).count_ones() % 2;
                    let p2 = (shift_reg & poly2).count_ones() % 2;

                    // Correlate expected bits against received LLRs
                    let branch_metric = 
                        (if p0 == 0 { l0 } else { -l0 }) +
                        (if p1 == 0 { l1 } else { -l1 }) +
                        (if p2 == 0 { l2 } else { -l2 });

                    let total_metric = metrics[prev_state] + branch_metric;

                    // Add-Compare-Select (ACS)
                    if total_metric > next_metrics[next_state] {
                        next_metrics[next_state] = total_metric;
                        // Push the input bit into the history path
                        next_paths[next_state] = (paths[prev_state] << 1) | (input_bit as u64);
                    }
                }
            }
            metrics = next_metrics;
            paths = next_paths;
        }
    }

    // Find the state with the highest confidence
    let mut best_state = 0;
    let mut max_metric = metrics[0];
    for state in 1..64 {
        if metrics[state] > max_metric {
            max_metric = metrics[state];
            best_state = state;
        }
    }

    // Extract the winning 40-bit path
    let best_path = paths[best_state];
    let mut decoded = [0u8; 5];
    
    // Shift the lowest 40 bits into 5 bytes
    for i in 0..5 {
        decoded[i] = ((best_path >> (32 - (i * 8))) & 0xFF) as u8;
    }

    Ok(decoded)
}

/// Checks the 16-bit CRC of the 40-bit payload and extracts the Antenna Mask.
/// Returns a tuple containing the clean 24-bit (3 byte) MIB and the number of Antennas.
pub fn check_pbch_crc(decoded_bytes: &[u8; 5]) -> Option<([u8; 3], u8)> {
    // CCITT-16 CRC Polynomial: x^16 + x^12 + x^5 + 1 (0x1021)
    let mut crc: u16 = 0x0000;

    // Calculate CRC over the first 24 bits (MIB)
    for i in 0..24 {
        let byte = decoded_bytes[i / 8];
        let bit = (byte >> (7 - (i % 8))) & 1;
        
        let msb = (crc >> 15) & 1;
        crc <<= 1;
        if msb ^ (bit as u16) == 1 {
            crc ^= 0x1021;
        }
    }

    // Read the embedded 16-bit CRC from the payload
    let received_crc = ((decoded_bytes[3] as u16) << 8) | (decoded_bytes[4] as u16);
    
    // XORing the calculated CRC against the received CRC reveals the antenna mask
    let mask = crc ^ received_crc;

    let antennas = match mask {
        0x0000 => 1,
        0xFFFF => 2,
        0x5555 => 4,
        _ => return None, // CRC failed, data is corrupt
    };

    let mib_payload = [decoded_bytes[0], decoded_bytes[1], decoded_bytes[2]];
    Some((mib_payload, antennas))
}