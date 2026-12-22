//! Deterministic 64-bit SplitMix64 pseudo-random number generator shared
//! across synthetic fixtures and coupled 3-arm Common Random Numbers (`INV-04`).

/// Deterministic SplitMix64 PRNG state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Construct a new generator from a 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derive an independent child stream via deterministic bit mixing.
    #[must_use]
    pub const fn fork(self, tag: u64) -> Self {
        let mut z = self
            .state
            .wrapping_add(tag.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self {
            state: z ^ (z >> 31),
        }
    }

    /// Advance the state and return the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Return a 53-bit uniform draw clamped strictly inside `(0, 1)`.
    #[inline]
    pub fn next_uniform01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        let raw = ((self.next_u64() >> 11) as f64) * SCALE;
        raw.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Return a standard Gumbel(0, 1) draw using `-ln(-ln(U))`.
    #[inline]
    pub fn next_gumbel(&mut self) -> f64 {
        let u = self.next_uniform01();
        -(-u.ln()).ln()
    }

    /// Return an approximate standard normal draw via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform01();
        let u2 = self.next_uniform01();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }

    /// Return a uniform integer in `0..upper` (requires `upper > 0`).
    #[inline]
    pub fn next_bounded_u64(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        self.next_u64() % upper
    }
}
