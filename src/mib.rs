#[derive(Debug, Clone)]
pub struct MibData {
    pub bandwidth_mhz: f32,
    pub bandwidth_prb: u8,
    pub phich_duration: String,
    pub phich_resource: String,
    pub sfn: u32,
}

/// Parses the 24-bit decoded MIB payload
pub fn parse(payload: &[u8; 3]) -> Result<MibData, &'static str> {
    // Byte 0: [dl_bw(3 bits)] [phich_dur(1 bit)] [phich_res(2 bits)] [sfn_msb(2 bits)]
    // Byte 1: [sfn_lsb(6 bits)] [spare(2 bits)]
    // Byte 2: [spare(8 bits)]

    let dl_bw_bits = payload[0] >> 5;
    let (bandwidth_mhz, bandwidth_prb) = match dl_bw_bits {
        0 => (1.4, 6),
        1 => (3.0, 15),
        2 => (5.0, 25),
        3 => (10.0, 50),
        4 => (15.0, 75),
        5 => (20.0, 100),
        _ => return Err("Invalid Bandwidth Bits in MIB"),
    };

    let phich_dur_bit = (payload[0] >> 4) & 1;
    let phich_duration = if phich_dur_bit == 0 {
        "Normal"
    } else {
        "Extended"
    }
    .to_string();

    let phich_res_bits = (payload[0] >> 2) & 0b11;
    let phich_resource = match phich_res_bits {
        0 => "1/6",
        1 => "1/2",
        2 => "1",
        3 => "2",
        _ => "Unknown",
    }
    .to_string();

    // SFN is 10 bits. MIB only broadcasts the top 8 MSBs.
    // The bottom 2 bits are derived from the 40ms PBCH frame timing (which phase decoded).
    let sfn_msb_2 = (payload[0] & 0b11) as u32;
    let sfn_lsb_6 = (payload[1] >> 2) as u32;
    let base_sfn = (sfn_msb_2 << 6) | sfn_lsb_6;

    // Multiply by 4 because MIB only updates every 4 frames
    let sfn = base_sfn * 4;

    Ok(MibData {
        bandwidth_mhz,
        bandwidth_prb,
        phich_duration,
        phich_resource,
        sfn,
    })
}
