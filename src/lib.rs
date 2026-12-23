#![doc = include_str!("../readme.md")]

mod algebra;
mod conversion;
pub mod gaussian_process;
mod parameters;
pub use algebra::{SMatrix, SRowVector, SVector};
pub use conversion::Input;
pub use parameters::*;
