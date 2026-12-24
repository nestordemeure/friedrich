//! # Automatic differentiation
//!
//! Lets you define a kernel from its formula only, its gradient is computed with [dual numbers](https://docs.rs/num-dual).
//! It requires the `friedrich_autodiff` feature.
//!
//! ```rust
//! use friedrich::autodiff::{AutoDiff, AutoDiffKernel, DualNum};
//! use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::kernel::distance_squared;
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
//!     fn evaluate<D: DualNum<Primitive = f64>>(&self, x: &[f64], y: &[f64], [ls]: [D; 1]) -> D
//!     {
//!         let distance = distance_squared(x, y).sqrt();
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
//! It is also the only way to share computations between inputs, see [the documentation of the kernels](crate::kernel#speed-up-the-computation).

use super::kernel::{Inputs, Kernel};
use nalgebra::{Const, DMatrix, DVector, U1};
use num_dual::{Derivative, DualSVec64};

pub use num_dual::DualNum;

/// A kernel with `N` parameters that is defined by its formula only.
///
/// Wrap it in [`AutoDiff`] to use it as a [`Kernel`].
pub trait AutoDiffKernel<const N: usize>: Default
{
    /// Computes the covariance between two inputs from the parameters of the kernel.
    ///
    /// Use the `parameters` argument and not the parameters stored in `self`, which are not differentiated.
    ///
    /// By default, the fit does not change the sign of the parameters, but a user can set a negative value: use its absolute value.
    ///
    /// The gradient is not finite where a function has no derivative, such as the square root of zero.
    /// It is also not finite for `x.powd(p)`, a power with a parameter as its exponent, if `x` is not strictly positive.
    fn evaluate<D: DualNum<Primitive = f64>>(&self, x: &[f64], y: &[f64], parameters: [D; N]) -> D;

    /// Optional, computes the part of the covariance that is the same for all the inputs, from the parameters of the kernel.
    /// `evaluate` must then return the covariance without this constant, see [`Kernel::constant`].
    ///
    /// For example, a kernel `ampl * exp(-d)` can return `ampl` here and `ampl * (-d).exp_m1()` in `evaluate`.
    fn constant<D: DualNum<Primitive = f64>>(&self, _parameters: [D; N]) -> D
    {
        D::from(0.)
    }

    /// Returns all the parameters of the kernel.
    fn get_parameters(&self) -> [f64; N];

    /// Sets all the parameters of the kernel, in the same order as `get_parameters`.
    fn set_parameters(&mut self, parameters: [f64; N]);

    /// See [`Kernel::rescale`].
    fn rescale(&mut self, _scale: f64) -> bool
    {
        false
    }

    /// See [`Kernel::can_change_sign`].
    fn can_change_sign(&self, _parameter: usize) -> bool
    {
        false
    }

    /// See [`Kernel::heuristic_fit`].
    fn heuristic_fit(&mut self, _training_inputs: &DMatrix<f64>, _training_outputs: &DVector<f64>) {}
}

/// Turns an [`AutoDiffKernel`] into a [`Kernel`].
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct AutoDiff<K, const N: usize>(pub K);

impl<K: AutoDiffKernel<N>, const N: usize> AutoDiff<K, N>
{
    /// Returns the parameters, each one with a derivative of one for itself.
    fn dual_parameters(&self) -> [DualSVec64<N>; N]
    {
        let values = self.0.get_parameters();
        std::array::from_fn(|i| {
            let mut derivative = nalgebra::SVector::<f64, N>::zeros();
            derivative[i] = 1.;
            DualSVec64::<N>::new(values[i], Derivative::some(derivative))
        })
    }
}

/// Returns the derivative of a value for each parameter.
fn derivatives<const N: usize>(value: DualSVec64<N>) -> [f64; N]
{
    value.eps.unwrap_generic(Const::<N>, U1).into()
}

impl<K: AutoDiffKernel<N>, const N: usize> Kernel for AutoDiff<K, N>
{
    fn nb_parameters(&self) -> usize
    {
        N
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.0.rescale(scale)
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.0.evaluate(x, y, self.0.get_parameters())
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        let result = self.0.evaluate(x, y, self.dual_parameters());
        gradient.copy_from_slice(&derivatives(result));
    }

    fn constant(&self) -> f64
    {
        self.0.constant(self.0.get_parameters())
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.copy_from_slice(&derivatives(self.0.constant(self.dual_parameters())));
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        let parameters = self.0.get_parameters();
        for (row, covariance) in covariances.iter_mut().enumerate()
        {
            *covariance = self.0.evaluate(x, inputs.row(row), parameters);
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let nb_inputs = inputs.nrows();
        let parameters = self.dual_parameters();
        for row in 0..nb_inputs
        {
            let gradient = derivatives(self.0.evaluate(x, inputs.row(row), parameters));
            for (p, value) in gradient.into_iter().enumerate()
            {
                gradients[p * nb_inputs + row] = value;
            }
        }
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

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.0.heuristic_fit(training_inputs, training_outputs)
    }
}
