//! The engine as a client of a CSA-protocol server, such as floodgate.

// Never panic on what a server sends. ⚠️ `restriction` lints, so `-D warnings`
// alone does not enable them.
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

mod client;
mod notation;
mod position;
mod session;
mod summary;
mod time;

pub use client::{CONFIG_ERROR_STATUS, Config, ConfigError, PASSWORD_ENV, run};
