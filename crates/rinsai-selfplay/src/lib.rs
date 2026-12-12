//! rinsai's self-play data generator.
//!
//! Games are played by one [`rinsai_search::NegamaxSearcher`] taking both
//! sides from a random opening, refereed by [`rinsai_game`], and every
//! searched position is written as a fixed-length [`record`] labelled with the
//! search's score, the move played and the game's result.

pub mod cli;
pub mod config;
pub mod manifest;
mod play;
pub mod record;
mod rng;
pub mod run;
mod sha256;
// The build script's; compiled here for its tests only.
#[cfg(test)]
mod source_rev;
