//! The rinsai engine.
//!
//! The library target exists so that tests can drive the protocols
//! in-process: a test that spawns a process per case is slower, and — because
//! it has to guess when the engine has finished writing — far less precise.

pub mod bench;
pub mod csa;
mod eval_file;
mod line;
pub mod output;
pub mod usi;
