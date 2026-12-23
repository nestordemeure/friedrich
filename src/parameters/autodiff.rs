//! # Automatic differentiation
//!
//! Lets you define a kernel from its formula only, its gradient is computed with [dual numbers](https://docs.rs/num-dual).
//! It requires the `friedrich_autodiff` feature.
//!
//! ```rust
//! use friedrich::autodiff::{AutoDiff, AutoDiffKernel, DualNum};
//! use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::SRowVector;
//! use nalgebra::{storage::Storage, Dyn, U1};
//!
//! /// k(x,y) = exp(-||x-y|| / l)
//! struct Laplacian
//! {
//!     ls: f64
//! }
//!
//! impl Default for Laplacian
//! {
//!     fn default() -> Self
//!     {
//!         Laplacian { ls: 1. }
//!     }
//! }
//!
//! impl AutoDiffKernel<1> for Laplacian
//! {
//!     fn evaluate<D: DualNum<Primitive = f64>, S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(
//!         &self,
//!         x1: &SRowVector<S1>,
//!         x2: &SRowVector<S2>,
//!         [ls]: [D; 1])
//!         -> D
//!     {
//!         let distance = (x1 - x2).norm();
//!         (ls.abs().recip() * -distance).exp()
//!     }
//!
//!     fn get_parameters(&self) -> [f64; 1]
//!     {
//!         [self.ls]
//!     }
//!
//!     fn set_parameters(&mut self, [ls]: [f64; 1])
//!     {
//!         self.ls = ls;
//!     }
//! }
//!
//! let inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
//! let outputs = vec![3.0, 4.0, -2.0, -2.0];
//! let gp = GaussianProcess::builder(inputs, outputs).set_kernel(AutoDiff(Laplacian::default()))
//!                                                   .fit_kernel()
//!                                                   .train();
//! println!("prediction: {}", gp.predict(&vec![1.0]));
//! ```
//!
//! The cost of a gradient grows with the number of parameters.
//! Prefer a [`Kernel`] with a manual gradient if you have more than a few parameters.

use super::kernel::Kernel;
use crate::algebra::{SMatrix, SRowVector, SVector};
use nalgebra::{storage::Storage, Const, Dyn, U1};
use num_dual::{Derivative, DualSVec64};

pub use num_dual::DualNum;

/// A kernel with `N` parameters that is defined by its formula only.
///
/// Wrap it in [`AutoDiff`] to use it as a [`Kernel`].
pub trait AutoDiffKernel<const N: usize>: Default
{
    /// Takes two equal length slices (row vector) and the parameters, returns a scalar.
    ///
    /// Use the `parameters` argument and not the parameters stored in `self`, which are not differentiated.
    ///
    /// NOTE: By default, the fit does not change the sign of the parameters but the users can set illegal ones (such as negative parameters),
    /// it is the duty of the function implementer to deal with them properly (such as using an absolute value).
    ///
    /// The gradient is not finite where a function has no derivative, such as the square root of zero.
    /// It is also not finite for `x.powd(p)`, a power with a parameter as its exponent, if `x` is not strictly positive.
    fn evaluate<D: DualNum<Primitive = f64>, S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                                   x1: &SRowVector<S1>,
                                                                                                   x2: &SRowVector<S2>,
                                                                                                   parameters: [D; N])
                                                                                                   -> D;

    /// Returns all the parameters of the kernel.
    fn get_parameters(&self) -> [f64; N];

    /// Sets all the parameters of the kernel, in the same order as `get_parameters`.
    fn set_parameters(&mut self, parameters: [f64; N]);

    /// See [`Kernel::is_scalable`].
    fn is_scalable(&self) -> bool
    {
        false
    }

    /// See [`Kernel::rescale`]. You must implement it if `is_scalable` returns `true`.
    fn rescale(&mut self, _scale: f64)
    {
        unimplemented!("Please implement the `rescale` function if you set `is_scalable` to true.")
    }

    /// See [`Kernel::can_change_sign`].
    fn can_change_sign(&self, _parameter: usize) -> bool
    {
        false
    }

    /// See [`Kernel::heuristic_fit`].
    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            _training_inputs: &SMatrix<SM>,
                                                                            _training_outputs: &SVector<SV>)
    {
    }
}

/// Turns an [`AutoDiffKernel`] into a [`Kernel`].
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct AutoDiff<K, const N: usize>(pub K);

impl<K: AutoDiffKernel<N>, const N: usize> Kernel for AutoDiff<K, N>
{
    fn nb_parameters(&self) -> usize
    {
        N
    }

    fn is_scalable(&self) -> bool
    {
        self.0.is_scalable()
    }

    fn rescale(&mut self, scale: f64)
    {
        self.0.rescale(scale)
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.0.evaluate(x1, x2, self.0.get_parameters())
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let values = self.0.get_parameters();
        let parameters = std::array::from_fn(|i| {
            let mut derivative = nalgebra::SVector::<f64, N>::zeros();
            derivative[i] = 1.;
            DualSVec64::<N>::new(values[i], Derivative::some(derivative))
        });
        let result = self.0.evaluate(x1, x2, parameters);
        result.eps.unwrap_generic(Const::<N>, U1).as_slice().to_vec()
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        self.0.get_parameters().to_vec()
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.0.set_parameters(std::array::from_fn(|i| parameters[i]))
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        self.0.can_change_sign(parameter)
    }

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        self.0.heuristic_fit(training_inputs, training_outputs)
    }
}
