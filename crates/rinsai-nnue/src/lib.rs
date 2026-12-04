//! NNUE inference for [`rinsai`](https://github.com/sugyan/rinsai): the HalfKP
//! inputs, the network file, and the [`Accumulator`] a search keeps per ply.
//!
//! No crate calls this one yet. Its caller is `rinsai-search`'s evaluation,
//! which owns what parallels the search: the stack of accumulators, and which
//! inputs a move turns off and on. What is here is arithmetic on one network
//! and one position — no game history, and no `shunsai`.
//!
//! The arithmetic is scalar and safe.

mod accumulator;
mod features;
mod network;
#[cfg(test)]
mod testing;

pub use accumulator::Accumulator;
pub use features::{INPUT_DIM, MAX_ACTIVE, active_features, board_index, hand_index};
pub use network::{LoadError, Network, load_network};
