//! NNUE inference for [`rinsai`](https://github.com/sugyan/rinsai): the HalfKP
//! inputs, the network file, and the [`Accumulator`].
//!
//! Callers: `rinsai-search`'s evaluation, and `rinsai`'s reading of a network
//! file. What is here is arithmetic on one network and one position — no game
//! history, and no `shunsai`.
//!
//! The arithmetic is scalar and safe.

mod accumulator;
mod backend;
mod features;
mod network;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use accumulator::{Accumulator, MAX_CHANGED};
pub use features::{INPUT_DIM, MAX_ACTIVE, active_features, board_index, hand_index};
pub use network::{Activations, LoadError, MAX_FILE_BYTES, Network, load_network};
