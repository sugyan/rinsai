//! rinsai's self-play data generator.
//!
//! Games are played by one [`rinsai_search::NegamaxSearcher`] taking both
//! sides from a random opening, refereed by [`rinsai_game`], and every
//! searched position is written as a fixed-length [`record`] labelled with the
//! search's score, the move played and the game's result.

mod play;
pub mod record;
mod rng;
mod sha256;
