//! Deterministic sampling: splitmix64, a per-game stream, and a bounded draw.
//!
//! No `rand`: a seed in a manifest is only a provenance record while the byte
//! stream behind it never moves. splitmix64 is Sebastiano Vigna's
//! public-domain generator.

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// The next value of the generator, advancing `state`.
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(GAMMA);
    mix(*state)
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One game's generator.
#[derive(Debug)]
pub(crate) struct Stream(u64);

/// The stream for game `game` of a run seeded `seed`: seeded with the
/// `game`-th output (from 0) of the run's own splitmix64 sequence, which is
/// `O(1)` to reach.
pub(crate) fn game_stream(seed: u64, game: u64) -> Stream {
    Stream(mix(
        seed.wrapping_add(game.wrapping_add(1).wrapping_mul(GAMMA))
    ))
}

impl Stream {
    /// A draw from `0..n`. `n` must be positive.
    ///
    /// The modulo bias at 64 bits is unobservable at the sizes drawn here;
    /// determinism is the contract.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "a draw from an empty range");
        #[allow(clippy::cast_possible_truncation)]
        let drawn = (splitmix64(&mut self.0) % n as u64) as usize;
        drawn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first outputs from a zero seed, as published for the algorithm.
    #[test]
    fn the_generator_matches_the_published_sequence() {
        let mut state = 0u64;
        assert_eq!(splitmix64(&mut state), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(&mut state), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(splitmix64(&mut state), 0x06C4_5D18_8009_454F);
    }

    /// Catches a jump that is off by one or skips the mix: game `g`'s seed is
    /// the run's `g`-th output.
    #[test]
    fn a_game_stream_starts_from_the_runs_output() {
        let seed = 0x1234_5678_9ABC_DEF0;
        let mut state = seed;
        for game in 0..100 {
            let expected = splitmix64(&mut state);
            assert_eq!(game_stream(seed, game).0, expected, "game {game}");
        }
    }

    #[test]
    fn a_draw_stays_below_its_bound() {
        let mut stream = game_stream(7, 0);
        let mut seen = [false; 5];
        for _ in 0..200 {
            seen[stream.below(5)] = true;
        }
        assert!(seen.iter().all(|s| *s), "{seen:?}");
    }
}
