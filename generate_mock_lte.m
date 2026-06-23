%% generate_mock_lte.m
% This MATLAB script simulates a standard-compliant 4-port LTE transmit diversity 
% (SFBC-FSTD) downlink air interface using MATLAB's official LTE Toolbox.
% 1. Configures a standard 1.4 MHz (6 PRB) cell with 4 Antenna Ports.
% 2. Generates a 20 ms frame (20 subframes) with PSS/SSS, CRS pilots, MIB, PCFICH, PDCCH, and SIB1 (PDSCH).
% 3. Modulates to the time domain using lteOFDMModulate.
% 4. Applies a toggleable 4-channel independent multipath fading channel.
% 5. Saves the resulting interleaved float32 binary file for the Rust LTE Analyzer.

clear; clc;

%% 1. Configuration Switches
enable_multipath = false;     % Toggle multipath frequency-selective fading (true/false)
enable_noise     = false;     % Toggle minor AWGN noise floor (true/false)
pci              = 0;        % Physical Cell ID (PCI)

%% 2. Configure LTE Cell using LTE Toolbox
enb = struct;
enb.NDLRB = 6;               % 6 Resource Blocks (1.4 MHz bandwidth)
enb.CellRefP = 4;            % 4 Antenna Ports
enb.NCellID = pci;           % Physical Cell ID
enb.CP = 'Normal';           % Normal Cyclic Prefix
enb.Ng = 'Sixth';            % PHICH resource size (Sixth/Half/One/Two)
enb.PHICHDuration = 'Normal'; % PHICH duration (Normal/Extended)
enb.DuplexMode = 'FDD';      % Duplex mode

fprintf('Generating MATLAB LTE Toolbox 20ms baseband signal (Multipath: %s, PCI: %d)...\n', ...
    string(enable_multipath), pci);

%% 3. Construct 20 Subframes (20ms)
time_waveform_all = [];

for ns = 0:19
    enb.NSubframe = mod(ns, 10);
    enb.NFrame = floor(ns / 10);
    
    % Construct empty resource grid for this subframe
    subframe_grid = lteDLResourceGrid(enb);
    
    % A. Generate SSS and PSS (only in subframes 0 and 5)
    if enb.NSubframe == 0 || enb.NSubframe == 5
        sssSym = lteSSS(enb);
        sssInd = lteSSSIndices(enb);
        subframe_grid(sssInd) = sssSym;
        
        pssSym = ltePSS(enb);
        pssInd = ltePSSIndices(enb);
        subframe_grid(pssInd) = pssSym;
    end
    
    % B. Generate CRS (Cell-Specific Reference Signals for all 4 ports)
    crsSym = lteCellRS(enb);
    crsInd = lteCellRSIndices(enb);
    subframe_grid(crsInd) = crsSym;
    
    % C. Generate PBCH (Physical Broadcast Channel) carrying MIB on Subframe 0
    if enb.NSubframe == 0
        mib = struct;
        mib.NDLRB = enb.NDLRB;                     % 6 Resource Blocks
        mib.PHICHConfig.Duration = 'Normal';       % Normal PHICH duration
        mib.PHICHConfig.Resource = 'OneSixth';     % 1/6 PHICH resource scale
        mib.NFrame = enb.NFrame;                   % Current Frame number
        mib.TxPort = enb.CellRefP;                 % 4 Tx ports
        
        % Encode MIB payload to BCH bits (24 bits)
        bchBits = lteMIB(enb, mib);
        
        % Standard BCH encoder (includes CRC-16 attachment and 1/3 tail-biting convolutional coding)
        bchCoded = lteBCH(enb, bchBits);
        
        % Set transmission scheme
        enb.TxScheme = 'TxDiversity';
        enb.NLayers = enb.CellRefP;
        
        % Rate matching, Gold sequence scrambling, QPSK modulation, layer mapping, and precoding
        pbchPrecoded = ltePBCH(enb, bchCoded);
        
        % Extract the first subframe's PBCH symbols (240 symbols per port)
        % For subframe 0, we take the corresponding 40ms frame's subframe (1 to 240)
        pbchPrecodedSubframe = pbchPrecoded(1:240, :);
        pbchInd = ltePBCHIndices(enb);
        subframe_grid(pbchInd) = pbchPrecodedSubframe;
    end
    
    % D. Generate PCFICH (Physical Control Format Indicator Channel) in every subframe
    cfi = 3;
    enb.CFI = cfi;
    cfiBits = lteCFI(enb);
    pcfichSym = ltePCFICH(enb, cfiBits);
    pcfichInd = ltePCFICHIndices(enb);
    subframe_grid(pcfichInd) = pcfichSym;
    
    % E. Generate PDCCH (Physical Downlink Control Channel) in every subframe
    % Create DCI Format 1A to schedule SIB1
    dci = struct;
    dci.DCIFormat = 'Format1A';
    dci.AllocationType = 0; % Localized VRB
    dci.Allocation = struct('RIV', 11); % Contiguous allocation of all 6 PRBs (RIV=11 for 6 PRBs start=0)
    dci.ModCoding = 5; % MCS 5
    dci.RV = 0;
    dci.TPCPUCCH = 1;
    dci.NewData = 1;
    dci.HARQNo = 0;
    dci.DuplexMode = 'FDD';
    dci.NTxAnts = enb.CellRefP;
    
    [~, dciBits] = lteDCI(enb, dci);
    pdcch = struct('RNTI', 65535, 'PDCCHFormat', 2);
    pdcchBits = lteDCIEncode(pdcch, dciBits); % Mask CRC with SI-RNTI = 0xFFFF (65535)
    pdcchSymbols = ltePDCCH(enb, pdcchBits);
    pdcchIndices = ltePDCCHIndices(enb);
    subframe_grid(pdcchIndices) = pdcchSymbols;
    
    % F. Generate PDSCH containing SIB1 (only in Subframe 5 of the first frame, i.e., ns == 5)
    if ns == 5
        % BCD MCC=262, MNC=95, TAC=100, CellID=1, Band=3
        mcc_bcd = [0 0 1 0   0 1 1 0   0 0 1 0]; % 2, 6, 2
        mnc_bcd = [1 0 0 1   0 1 0 1];           % 9, 5
        tac_bits = [0 0 0 0 0 0 0 0   0 1 1 0 0 1 0 0]; % 100
        cell_id_bits = [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1]; % 1
        band_bits = [0 0 0 0 0 0 1 1]; % 3
        sib1_payload = [mcc_bcd, mnc_bcd, tac_bits, cell_id_bits, band_bits].'; % 72 bits
        
        pdsch = struct;
        pdsch.TxScheme = 'TxDiversity';
        pdsch.Modulation = 'QPSK';
        pdsch.NLayers = enb.CellRefP;
        pdsch.PRBSet = (0:5).';
        pdsch.RNTI = 65535; % SI-RNTI
        pdsch.RV = 0;
        
        pdschIndices = ltePDSCHIndices(enb, pdsch, pdsch.PRBSet);
        pdschCodedLen = length(pdschIndices) * 2;
        dlschCoded = lteDLSCH(enb, pdsch, pdschCodedLen, sib1_payload);
        pdschSymbols = ltePDSCH(enb, pdsch, dlschCoded);
        subframe_grid(pdschIndices) = pdschSymbols;
    end
    
    % OFDM Modulation
    [subframe_waveform, info] = lteOFDMModulate(enb, subframe_grid, 5);
    time_waveform_all = [time_waveform_all; subframe_waveform];
end

Fs = info.SamplingRate;      % Standard 1.92 MHz sample rate

%% 4. Channel Model (Multipath / Fading / AWGN)
tx0 = time_waveform_all(:, 1);
tx1 = time_waveform_all(:, 2);
tx2 = time_waveform_all(:, 3);
tx3 = time_waveform_all(:, 4);

if enable_multipath
    % Unique 3-tap impulse responses for Port 0, 1, 2, 3 (delays at 0, 2, 4 samples)
    h0_taps = [0.8; 0.0; 0.4*exp(1i*0.5); 0.0; 0.2*exp(-1i*1.2)];
    h1_taps = [0.7*exp(1i*1.5); 0.0; 0.5*exp(-1i*0.4); 0.0; 0.3*exp(1i*0.8)];
    h2_taps = [0.9*exp(-1i*0.9); 0.0; 0.3*exp(1i*1.2); 0.0; 0.1*exp(1i*0.2)];
    h3_taps = [0.6*exp(1i*0.2); 0.0; 0.6*exp(-1i*1.5); 0.0; 0.4*exp(-1i*0.6)];

    % Normalize channels to unit average power
    h0_taps = h0_taps / norm(h0_taps);
    h1_taps = h1_taps / norm(h1_taps);
    h2_taps = h2_taps / norm(h2_taps);
    h3_taps = h3_taps / norm(h3_taps);

    % Filter each port time-domain stream through its fading channel
    rx0 = filter(h0_taps, 1, tx0);
    rx1 = filter(h1_taps, 1, tx1);
    rx2 = filter(h2_taps, 1, tx2);
    rx3 = filter(h3_taps, 1, tx3);

    % Combine streams at the single receive antenna
    rx_signal = rx0 + rx1 + rx2 + rx3;
else
    % Flat AWGN channel: direct sum of the four port streams (identity channels, h = 1.0)
    rx_signal = tx0 + tx1 + tx2 + tx3;
end
target_snr_db = 20;
    
% Measure the actual empirical power of your generated signal
P_signal = mean(abs(rx_signal).^2); 

% Convert target SNR from dB to linear scale
snr_linear = 10^(target_snr_db / 10);

% Calculate total required noise power
P_noise_required = P_signal / snr_linear;

% Calculate amplitude multiplier (accounting for complex noise variance of 2)
noise_multiplier = sqrt(P_noise_required / 2);

% Add AWGN thermal noise floor
if enable_noise
    noise = (randn(length(rx_signal), 1) + 1i * randn(length(rx_signal), 1)) * noise_multiplier;
    rx_signal = rx_signal + noise;
end

%% 5. Interleave and Export as Float32 Binary
iq = zeros(2 * length(rx_signal), 1);
iq(1:2:end) = real(rx_signal);
iq(2:2:end) = imag(rx_signal);

filename = 'matlab_lte.bin';
fid = fopen(filename, 'wb');
fwrite(fid, iq, 'float32');
fclose(fid);

fprintf('[+] Successfully generated LTE 20ms baseband file using LTE Toolbox to "%s"\n', filename);
