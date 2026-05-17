/// 3GPP TS 36.211 Section 7.2: Pseudo-random sequence generator (Gold Sequence)
pub struct GoldSequence {
    x1: u32,
    x2: u32,
}

impl GoldSequence {
    /// Initialize the Gold Sequence with a specific c_init value.
    /// For PBCH, c_init = Physical Cell ID (PCI).
    pub fn new(c_init: u32) -> Self {
        let mut seq = Self {
            x1: 1, // x1 is initialized with first bit = 1, rest = 0
            x2: c_init,
        };

        // The sequence must be clocked 1600 times before use per 3GPP spec
        for _ in 0..1600 {
            seq.next_bit();
        }
        seq
    }

    /// Clocks the shift registers and returns the next pseudo-random bit (0 or 1)
    pub fn next_bit(&mut self) -> u8 {
        let nc = ((self.x1 >> 3) ^ self.x1) & 1;
        let self_x2_shift = ((self.x2 >> 3) ^ (self.x2 >> 2) ^ (self.x2 >> 1) ^ self.x2) & 1;

        let out = (self.x1 ^ self.x2) & 1;

        self.x1 = (self.x1 >> 1) | (nc << 30);
        self.x2 = (self.x2 >> 1) | (self_x2_shift << 30);

        out as u8
    }

}
