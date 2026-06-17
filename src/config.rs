pub const PSS_ROOTS: [usize; 3] = [25, 29, 34];
pub const FFT_SIZE: usize = 128;
pub const SSS_GROUPS: usize = 168;
pub const SAMPLE_RATE: f64 = 1.92e6;

// --- FIX: Center Offset ---
// Offset the hardware LO by 250 kHz to prevent DC leakage from corrupting
// the exact center subcarriers (DC null, PSS, SSS) of the LTE signal.
pub const LO_OFFSET: f64 = 250_000.0;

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
