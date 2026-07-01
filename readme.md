# 📡 LTE Cell Detection & MIB Decoder

A real-time LTE cell scanner, synchronizer, and Master Information Block (MIB) decoder built in Rust. It utilizes Ettus USRP SDRs to sweep LTE frequencies, synchronize with cells using PSS/SSS, and decode the physical broadcast channel (PBCH) to extract essential cell parameters.

---

## 🚀 Features

*   **Frequency Sweep:** Efficient sweeps to detect Primary Synchronization Signals (PSS).
*   **SFBC-FSTD Decoding:** Decodes $4 \times 1$ Space-Frequency Block Coding / Frequency-Switched Transmit Diversity signals.
*   **Live Recording:** Capture raw IQ data streams directly from Ettus USRP B200 devices.
*   **Visualizations:** Plotting equalized QPSK constellations and signal status via an interactive UI.

---

## 🛠️ In Progress

*   [ ] SIB (System Information Block) decoding
*   [ ] PRACH (Physical Random Access Channel) reception and analysis
*   [ ] Full real-time processing operations
*   [ ] Support for additional MIMO antenna configurations

---

## 📐 System Architecture

```mermaid
graph TD
    A[USRP SDR Capture / Offline Binary] -->|IQ Samples| B[LO Offset Correction & Resampling]
    B --> C[PSS Search: Time-Domain Cross-Correlation]
    C -->|Subframe Timing & N_ID_2| D[SSS Search: Frequency-Domain Correlation]
    D -->|Frame Boundary, Subframe ID & N_ID_1| E[PCI Determination: 3*N_ID_1 + N_ID_2]
    E --> F[PBCH Extraction & Channel Estimation]
    F -->|Zero-Forcing Equalization via CRS| G[QPSK Demapping & LLR Generation]
    G --> H[Descrambling & Convolutional Rate Recovery]
    H --> I[Viterbi Decoder & CRC Check]
    I -->|MibDecoded Message| J[egui Dashboard GUI]
```
---

## ⚙️ Prerequisites

Before building `lte_analyzer`, ensure you have the following installed:

1.  **Rust Toolchain:**
    ```bash
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
    ```
2.  **UHD (USRP Hardware Driver):**
    *   **Ubuntu/Debian:**
        ```bash
        sudo apt-get install libuhd-dev uhd-host
        ```
    *   Make sure you download the required USRP FPGA images if using physical hardware:
        ```bash
        sudo uhd_images_downloader
        ```
3.  *(Optional)* **MATLAB / GNU Octave:** Needed if you plan to run the generation or verification scripts (`.m` files).

---

## 🏃 Running the Application

### 1. Build and Run GUI (Development/Release)
To start the real-time analyzer dashboard:
```bash
cargo run --release
```

### 2. Run Test Suite
The repository includes offline test vectors (`matlab_lte.bin` and `recent_samples.bin`) containing pre-captured/simulated LTE frames. You can run cargo tests to verify that the synchronization and PBCH demodulation logic decodes the MIB perfectly:
```bash
cargo test -- --nocapture
```

---

## 💡 Troubleshooting & Offset Design Note

> [!IMPORTANT]
> **Why LO Offset is Critical**
> Direct-conversion (zero-IF) receivers suffer from **DC leakage** or **LO leakage**, which creates a spike right at the center frequency of your captured band. In LTE, the most critical synchronization signals (PSS, SSS) and the broadcast channel (PBCH) are centered perfectly in the middle 6 Resource Blocks (1.08 MHz) of the channel.
> 
> To prevent this leakage from corrupting the receiver:
> 1. `lte_analyzer` configures the USRP hardware to tune **+250 kHz above** the target LTE carrier center frequency (`LO_OFFSET`).
> 2. The incoming IQ sample stream is digitally mixed downwards by **-250 kHz** in software before feeding into the PSS/SSS/PBCH decoding chain.
> 3. This shifts the DC leakage spike safely out of the LTE synchronization band.

decode_sib build : g++ -O3 -std=c++14 decode_sib1.cpp -o decode_sib1 -L/usr/local/lib -lrrc_asn1 -lasn1_utils -lsrslog -lsrsran_common -lfmt

temp decoded sib1 :

Index 146 (1 bit): 0 (indicates tdd-Config is not present).
Indices 147–149 (3 bits): 1 0 1 (decodes to ms20 / 20 ms for si-WindowLength).
Indices 150–154 (5 bits): 0 1 0 0 1 (decodes to 9 for systemInfoValueTag).
Index 155 (1 bit): 0 (indicates nonCriticalExtension is not present).