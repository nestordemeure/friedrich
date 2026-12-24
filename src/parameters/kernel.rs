//! # Kernels
//!
//! A kernel is a function that measures the similarity of two inputs: the model expects similar outputs for similar inputs.
//!
//! ```rust
//! # use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::kernel::{Gaussian, KernelArith, Periodic};
//!
//! // A pattern that repeats itself about every 2 units but changes slowly.
//! let kernel = KernelArith(Gaussian::default()) * KernelArith(Periodic::new(1., 2., 1.));
//!
//! # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
//! # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
//! let gp = GaussianProcess::builder(training_inputs, training_outputs).set_kernel(kernel)
//!                                                                     .fit_kernel()
//!                                                                     .train();
//! ```
//!
//! ## Provided kernels
//!
//! Kernel | Use it for
//! ---|---
//! [`Gaussian`] | Smooth functions, this is the default.
//! [`Matern2`], [`Matern1`], [`Exponential`] | Functions that are less and less smooth.
//! [`RationalQuadratic`], [`InverseMultiquadric`] | Functions that vary at several length scales.
//! [`GaussianArd`], [`Matern2Ard`] | Inputs with different units or that do not have the same importance.
//! [`Periodic`] | Functions that repeat themselves.
//! [`Linear`], [`Polynomial`] | Trends.
//! [`NeuralNetwork`] | Functions with sudden changes, such as steps.
//! [`Hamming`] | Categories.
//! [`Constant`] | An amplitude or an offset, in combination with other kernels.
//! [`HyperTan`] | Reproducing a support vector machine.
//!
//! Most kernels have two parameters:
//!
//! - the length scale `ls` is the distance over which the outputs change, in the unit of the inputs,
//! - the amplitude `ampl` is the variance of the function, in the unit of the outputs *squared*: use `9.` for variations of about `3.` around the prior. The noise is a standard deviation, it is not squared.
//!
//! The covariance of two inputs is `kernel.constant() + kernel.kernel(x, y)`, see [`Kernel::constant`].
//!
//! Use [`KernelArith`] to add and multiply kernels, and [`OnColumns`] to apply a kernel to some of the inputs.
//!
//! To learn more about the properties of the provided kernels, we recommend the [Usual covariance functions](https://en.wikipedia.org/wiki/Gaussian_process#Usual_covariance_functions) section of Wikipedia and the [kernel functions for machine learning applications](http://crsouza.com/2010/03/17/kernel-functions-for-machine-learning-applications/#kernel_functions) article.
//!
//! ## Your own kernels
//!
//! User-defined kernels should implement the [`Kernel`] trait, which requires a formula, its gradient and its parameters:
//!
//! ```rust
//! use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::kernel::{distance_squared, Kernel};
//!
//! /// k(x,y) = A exp(-||x-y|| / l)
//! struct Laplacian
//! {
//!     ls: f64,
//!     ampl: f64
//! }
//!
//! impl Default for Laplacian
//! {
//!     fn default() -> Self
//!     {
//!         Laplacian { ls: 1., ampl: 1. }
//!     }
//! }
//!
//! impl Kernel for Laplacian
//! {
//!     fn nb_parameters(&self) -> usize
//!     {
//!         2
//!     }
//!
//!     fn kernel(&self, x: &[f64], y: &[f64]) -> f64
//!     {
//!         self.ampl * (-distance_squared(x, y).sqrt() / self.ls).exp()
//!     }
//!
//!     fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
//!     {
//!         let distance = distance_squared(x, y).sqrt();
//!         let similarity = (-distance / self.ls).exp();
//!         gradient[0] = self.ampl * similarity * distance / (self.ls * self.ls);
//!         gradient[1] = similarity;
//!     }
//!
//!     fn get_parameters(&self) -> Vec<f64>
//!     {
//!         vec![self.ls, self.ampl]
//!     }
//!
//!     fn set_parameters(&mut self, parameters: &[f64])
//!     {
//!         self.ls = parameters[0];
//!         self.ampl = parameters[1];
//!     }
//! }
//!
//! let inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
//! let outputs = vec![3.0, 4.0, -2.0, -2.0];
//! let gp = GaussianProcess::builder(inputs, outputs).set_kernel(Laplacian::default())
//!                                                   .fit_kernel()
//!                                                   .train();
//! println!("prediction: {}", gp.predict(&vec![1.0]));
//! ```
//!
//! With the `friedrich_autodiff` feature, the `autodiff` module lets you define a kernel without writing its gradient.
//!
//! This is enough if you know good starting values for the parameters, otherwise [help the fit](#help-the-fit).
//! The other functions of the trait are optional:
//!
//! Function | Implement it to
//! ---|---
//! [`rescale`](Kernel::rescale), [`heuristic_fit`](Kernel::heuristic_fit) | Start the fit from values that are adapted to the data, recommended.
//! [`can_change_sign`](Kernel::can_change_sign) | Fit a parameter that can be negative, such as a position.
//! [`constant`](Kernel::constant), [`constant_gradient`](Kernel::constant_gradient) | Improve the precision with large length scales.
//! [`kernel_batch`](Kernel::kernel_batch), [`gradient_batch`](Kernel::gradient_batch) | Speed up the computation.
//!
//! ### Help the fit
//!
//! The fit finds the best parameters near its starting point.
//! If the starting length scale is very different from the distances between the inputs, it can conclude that the outputs are only noise.
//!
//! `heuristic_fit` chooses the starting point from the data, and `rescale` lets the fit find the best amplitude directly:
//!
//! ```rust
//! # use friedrich::gaussian_process::GaussianProcess;
//! # use friedrich::kernel::{distance_squared, Kernel};
//! # use nalgebra::{DMatrix, DVector};
//! # #[derive(Default)]
//! # struct Laplacian { ls: f64, ampl: f64 }
//! impl Kernel for Laplacian
//! {
//! #   fn nb_parameters(&self) -> usize { 2 }
//! #   fn get_parameters(&self) -> Vec<f64> { vec![self.ls, self.ampl] }
//! #   fn set_parameters(&mut self, parameters: &[f64]) { self.ls = parameters[0]; self.ampl = parameters[1]; }
//! #   fn kernel(&self, x: &[f64], y: &[f64]) -> f64 { self.ampl * (-distance_squared(x, y).sqrt() / self.ls).exp() }
//! #   fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
//! #   {
//! #       let distance = distance_squared(x, y).sqrt();
//! #       let similarity = (-distance / self.ls).exp();
//! #       gradient[0] = self.ampl * similarity * distance / (self.ls * self.ls);
//! #       gradient[1] = similarity;
//! #   }
//!     fn rescale(&mut self, scale: f64) -> bool
//!     {
//!         // The covariance is proportional to the amplitude.
//!         self.ampl *= scale;
//!         true
//!     }
//!
//!     fn heuristic_fit(&mut self, inputs: &DMatrix<f64>, outputs: &DVector<f64>)
//!     {
//!         // Uses half of the largest standard deviation of a column, and the variance of the outputs.
//!         let deviation = inputs.column_iter().map(|column| column.variance().sqrt()).fold(0., f64::max);
//!         if deviation > 0. && outputs.variance() > 0.
//!         {
//!             self.ls = deviation / 2.;
//!             self.ampl = outputs.variance();
//!         }
//!     }
//! }
//! # let inputs: Vec<_> = (0..40).map(|i| vec![1000. * i as f64]).collect();
//! # let outputs: Vec<_> = inputs.iter().map(|x| 1e4 * (x[0] / 5000.).sin()).collect();
//! # let gp = GaussianProcess::builder(inputs, outputs).set_kernel(Laplacian { ls: 1., ampl: 1. }).fit_kernel().train();
//! # assert!((gp.predict(&vec![5500.]) - 1e4 * (1.1f64).sin()).abs() < 500., "{} {}", gp.predict(&vec![5500.]), gp.noise());
//! ```
//!
//! ### Improve the precision
//!
//! When the length scale is large compared with the distances, all the covariances are almost equal to the amplitude `A`.
//! What matters is their differences, but a covariance such as `0.999999999999 A` leaves few digits for them.
//! This happens when a smooth kernel is fitted on data that is smooth and has little noise.
//!
//! To keep these digits, split the kernel into a constant and a rest that is close to zero for similar inputs:
//!
//! - `constant` returns the constant, here `A`,
//! - `kernel` returns the rest, here `A (exp(-d) - 1)`,
//! - `gradient` and `constant_gradient` return the derivatives of these two parts.
//!
//! The covariance is the sum of the two parts. The model removes the constant with a formula that does not lose digits.
//!
//! ```rust
//! # use friedrich::kernel::{distance_squared, Inputs, Kernel};
//! # #[derive(Default)]
//! # struct Laplacian { ls: f64, ampl: f64 }
//! impl Kernel for Laplacian
//! {
//! #   fn nb_parameters(&self) -> usize { 2 }
//! #   fn get_parameters(&self) -> Vec<f64> { vec![self.ls, self.ampl] }
//! #   fn set_parameters(&mut self, parameters: &[f64]) { self.ls = parameters[0]; self.ampl = parameters[1]; }
//!     fn constant(&self) -> f64
//!     {
//!         self.ampl
//!     }
//!
//!     fn constant_gradient(&self, gradient: &mut [f64])
//!     {
//!         // The constant does not depend on the length scale.
//!         gradient[0] = 0.;
//!         gradient[1] = 1.;
//!     }
//!
//!     fn kernel(&self, x: &[f64], y: &[f64]) -> f64
//!     {
//!         // `exp_m1` computes `exp(x) - 1` without a loss of digits.
//!         self.ampl * (-distance_squared(x, y).sqrt() / self.ls).exp_m1()
//!     }
//!
//!     fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
//!     {
//!         let distance = distance_squared(x, y).sqrt();
//!         let similarity_m1 = (-distance / self.ls).exp_m1();
//!         gradient[0] = self.ampl * (similarity_m1 + 1.) * distance / (self.ls * self.ls);
//!         gradient[1] = similarity_m1;
//!     }
//! }
//! # let (kernel, x, y) = (Laplacian { ls: 2., ampl: 3. }, [0.5], [1.5]);
//! # assert!((kernel.constant() + kernel.kernel(&x, &y) - 3. * (-0.5f64).exp()).abs() < 1e-14);
//! # let (mut g, mut c) = ([0.; 2], [0.; 2]);
//! # kernel.gradient(&x, &y, &mut g);
//! # kernel.constant_gradient(&mut c);
//! # assert!((g[0] + c[0] - 0.75 * (-0.5f64).exp()).abs() < 1e-14 && (g[1] + c[1] - (-0.5f64).exp()).abs() < 1e-14);
//! ```
//!
//! The rest must be computed without the constant: `A * (-d).exp() - A` has already lost the digits, and brings nothing.
//! If your kernel has no such constant, do not implement these functions. In particular:
//!
//! - The constant must be close to the variance of the kernel, `kernel(x,x)` is then almost zero. If `kernel(x,x)` is larger than the constant, it is not removed and the precision is the usual one.
//! - A kernel that uses another kernel must also use its constant: the covariance is always the sum of `constant` and `kernel`.
//!
//! ### Speed up the computation
//!
//! The model mostly computes the kernel between one input and many others.
//! By default, `kernel_batch` calls `kernel` for each of them.
//! Your own version can share a computation between the inputs, or use simple loops on the columns that the compiler can apply to several values at the same time.
//!
//! [`Inputs`] gives access to the values by [row](Inputs::row), one per input, or by [column](Inputs::column):
//!
//! ```rust
//! use nalgebra::DMatrix;
//! # use friedrich::kernel::{distance_squared, Inputs, Kernel};
//! # #[derive(Default)]
//! # struct Laplacian { ls: f64, ampl: f64 }
//! impl Kernel for Laplacian
//! {
//! #   fn nb_parameters(&self) -> usize { 2 }
//! #   fn get_parameters(&self) -> Vec<f64> { vec![self.ls, self.ampl] }
//! #   fn set_parameters(&mut self, parameters: &[f64]) { self.ls = parameters[0]; self.ampl = parameters[1]; }
//! #   fn kernel(&self, x: &[f64], y: &[f64]) -> f64 { self.ampl * (-distance_squared(x, y).sqrt() / self.ls).exp() }
//! #   fn gradient(&self, _x: &[f64], _y: &[f64], _gradient: &mut [f64]) { unimplemented!() }
//!     fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
//!     {
//!         // Computes all the squared distances, column by column.
//!         covariances.fill(0.);
//!         for (column, value) in x.iter().enumerate()
//!         {
//!             for (sum, other) in covariances.iter_mut().zip(inputs.column(column))
//!             {
//!                 *sum += (value - other) * (value - other);
//!             }
//!         }
//!         // Replaces them by the covariances.
//!         for covariance in covariances
//!         {
//!             *covariance = self.ampl * (-covariance.sqrt() / self.ls).exp();
//!         }
//!     }
//! }
//!
//! // Both functions must give the same results.
//! let kernel = Laplacian { ls: 2., ampl: 3. };
//! let matrix = DMatrix::from_row_slice(2, 2, &[0., 1., 2., 0.]);
//! let transpose = matrix.transpose();
//! let inputs = Inputs::new(&matrix, &transpose);
//! let x = [0.5, 0.2];
//! let mut covariances = vec![0.; 2];
//! kernel.kernel_batch(&x, &inputs, &mut covariances);
//! for (row, covariance) in covariances.iter().enumerate()
//! {
//!     assert!((covariance - kernel.kernel(&x, inputs.row(row))).abs() < 1e-12);
//! }
//! ```
//!
//! `gradient_batch` works in the same way, its output contains the derivatives of the first parameter for all the inputs, then the ones of the second parameter.
//!
//! They must give the same results as `kernel` and `gradient`, which are still used for single values.
//!
//! They matter most for the predictions. On large datasets, most of the time of a fit is spent on matrix operations that do not depend on the kernel.
//!
//! ## To learn more
//!
//! To learn more about the implementation of kernels adapted to a particular problem, we recommend chapters two (*Expressing Structure with Kernels*) and three (*Automatic Model Construction*) of the very good [Automatic Model Construction with Gaussian Processes](http://www.cs.toronto.edu/~duvenaud/thesis.pdf).
//!
//! This implementation is inspired by [rusty-machine's](https://github.com/AtheMathmo/rusty-machine/blob/master/src/learning/toolkit/kernel.rs).

use crate::algebra::{is_constant, output_variance, EMatrix};
pub use crate::algebra::Inputs;
use nalgebra::{DMatrix, DVector};
use std::ops::{Add, Mul};

//---------------------------------------------------------------------------------------
// TRAIT

/// A measure of the similarity of two inputs.
///
/// User-defined kernels should implement this trait, see the [example](crate::kernel#your-own-kernels).
///
/// The covariance between two inputs is `constant() + kernel(x,y)`, where the constant is zero unless you define it.
pub trait Kernel: Default
{
    /// Returns the number of parameters (such as the length scale and the amplitude) of the kernel.
    ///
    /// This value should not change once the model is trained.
    fn nb_parameters(&self) -> usize;

    /// Computes the covariance between two inputs, without the [`Kernel::constant`].
    ///
    /// By default, the fit does not change the sign of the parameters, but a user can set a negative value: use its absolute value.
    fn kernel(&self, x: &[f64], y: &[f64]) -> f64;

    /// Computes the derivative of [`Kernel::kernel`] for each parameter, in the same order as `get_parameters`.
    ///
    /// The slice has one value per parameter. It can contain old values: write all of them, including the zeros.
    ///
    /// If [`Kernel::kernel`] uses the absolute value of a parameter, multiply its derivative by the sign of the parameter.
    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64]);

    /// Returns a vector containing all the parameters of the kernel.
    fn get_parameters(&self) -> Vec<f64>;

    /// Sets all the parameters of the kernel, in the same order as `get_parameters`.
    fn set_parameters(&mut self, parameters: &[f64]);

    /// Optional, can the fit change the sign of this parameter? The index follows the order of `get_parameters`.
    ///
    /// By default, the fit multiplies the parameters by a positive factor, which is adapted to length scales and amplitudes.
    /// Return `true` for a parameter such as a position, for which zero is not a special value.
    fn can_change_sign(&self, _parameter: usize) -> bool
    {
        false
    }

    /// Optional, sets the kernel parameters from the training data using fast heuristics.
    /// The outputs are what is left once the prior is removed, unless it explains them exactly.
    /// This is used as a starting point for the fit.
    fn heuristic_fit(&mut self, _training_inputs: &DMatrix<f64>, _training_outputs: &DVector<f64>) {}

    /// Optional, multiplies the covariances by `scale`, usually by changing the amplitude.
    /// Returns `false`, without a change, if the kernel cannot do it.
    ///
    /// When possible, do implement this function as it lets the fit start with the best amplitude.
    fn rescale(&mut self, _scale: f64) -> bool
    {
        false
    }

    /// Optional, a positive constant that is a part of all the covariances. It is zero by default.
    ///
    /// It improves the precision of the models with a large length scale: all the covariances are then almost equal to the amplitude, and a `f64` has few digits left for their differences.
    /// For example, a kernel `A exp(-d)` can return `A` here and `A * (-d).exp_m1()` in [`Kernel::kernel`].
    ///
    /// You must also implement [`Kernel::constant_gradient`], see the [example](crate::kernel#improve-the-precision).
    fn constant(&self) -> f64
    {
        0.
    }

    /// Optional, computes the derivative of [`Kernel::constant`] for each parameter.
    ///
    /// The slice can contain old values: write all of them.
    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.fill(0.);
    }

    /// Optional, computes [`Kernel::kernel`] between an input and several others.
    ///
    /// Implement it if it can be faster than one call per input, see the [example](crate::kernel#speed-up-the-computation).
    /// The results must be the same. The slice can contain old values: write all of them.
    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        for (row, covariance) in covariances.iter_mut().enumerate()
        {
            *covariance = self.kernel(x, inputs.row(row));
        }
    }

    /// Optional, computes [`Kernel::gradient`] between an input and several others.
    /// `gradients` contains the derivatives of the first parameter for all the inputs, then the ones of the second parameter.
    ///
    /// Implement it if it can be faster than one call per input, see the [example](crate::kernel#speed-up-the-computation).
    /// The results must be the same. The slice can contain old values: write all of them.
    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let nb_inputs = inputs.nrows();
        let mut gradient = vec![0.; self.nb_parameters()];
        for row in 0..nb_inputs
        {
            self.gradient(x, inputs.row(row), &mut gradient);
            for (p, &value) in gradient.iter().enumerate()
            {
                gradients[p * nb_inputs + row] = value;
            }
        }
    }
}

//---------------------------------------------------------------------------------------
// FIT

/// Provides a rough estimate for the bandwidth.
///
/// Uses half of the mean distance between points: a fit that starts with a bandwidth that is too large can mistake the signal for noise.
/// Returns `None` if all the points are identical, up to rounding errors.
fn fit_bandwidth_mean(training_inputs: &DMatrix<f64>) -> Option<f64>
{
    // Builds the sum of all distances between different samples.
    let mut sum_distances = 0.;
    for (sample_index, sample) in training_inputs.row_iter().enumerate()
    {
        for sample2 in training_inputs.row_iter().skip(sample_index + 1)
        {
            let distance = (sample - sample2).norm();
            sum_distances += distance;
        }
    }

    // Counts the number of distances that have been computed.
    let nb_samples = training_inputs.nrows();
    let nb_distances = ((nb_samples * nb_samples - nb_samples) / 2) as f64;

    // Half of the mean distance.
    Some(sum_distances / nb_distances).filter(|&d| d > 1e-14 * training_inputs.amax()).map(|d| d / 2.)
}

/// Outputs the variance of the outputs as a best guess of the amplitude.
/// Returns `None` if all the outputs are identical.
fn fit_amplitude_var(training_outputs: &DVector<f64>) -> Option<f64>
{
    Some(output_variance(training_outputs)).filter(|&v| v > 0.)
}

/// Limits a squared distance, as an infinity would give a NaN once multiplied by a similarity of zero.
fn limit_distance_squared(distance_squared: f64) -> f64
{
    // Keeps the NaN produced by illegal inputs, `min` would remove them.
    if distance_squared > 1e200 { 1e200 } else { distance_squared }
}

/// Computes the squared distance between two inputs, limited to a finite value.
pub fn distance_squared(x: &[f64], y: &[f64]) -> f64
{
    limit_distance_squared(x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum())
}

/// Computes the squared distances between an input and several others.
/// Each dimension is divided by its length scale, a missing value is equivalent to one.
fn distances_squared(x: &[f64], inputs: &Inputs, ls: &[f64], distances: &mut [f64])
{
    distances.fill(0.);
    for (column, &a) in x.iter().enumerate()
    {
        let l = ls.get(column).copied().unwrap_or(1.);
        for (distance, b) in distances.iter_mut().zip(inputs.column(column))
        {
            *distance += ((a - b) / l) * ((a - b) / l);
        }
    }
    distances.iter_mut().for_each(|distance| *distance = limit_distance_squared(*distance));
}

/// Computes `exp(x)` and `exp(x) - 1` for a negative x.
///
/// It is as precise as `exp` and `exp_m1`, but the compiler can apply it to several values at the same time.
#[inline(always)]
fn exp_and_exp_m1(x: f64) -> (f64, f64)
{
    // Inverse of the factorials, from 13 to 2.
    const COEFFICIENTS: [f64; 12] = [1. / 6227020800.,
                                     1. / 479001600.,
                                     1. / 39916800.,
                                     1. / 3628800.,
                                     1. / 362880.,
                                     1. / 40320.,
                                     1. / 5040.,
                                     1. / 720.,
                                     1. / 120.,
                                     1. / 24.,
                                     1. / 6.,
                                     1. / 2.];
    // ln(2), as the sum of a number with few digits and a correction.
    const LN_2_HIGH: f64 = 0.693_147_180_369_123_8;
    const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;
    // Adding it to a number rounds the number, its last bits are then an integer.
    const ROUND: f64 = 6755399441055744.;

    debug_assert!(x <= 0. || x.is_nan(), "The formula is only valid for negative values.");
    // The exponential is negligible below this limit, NaN are kept.
    let is_negligible = x < -700.;
    let x = if is_negligible { -700. } else { x };
    // formula: exp(x) = 2^k * exp(rest), where rest is small enough to use a Taylor series
    let shifted = x * std::f64::consts::LOG2_E + ROUND;
    let k = shifted - ROUND;
    let rest = (x - k * LN_2_HIGH) - k * LN_2_LOW;
    let mut series = 0.;
    for coefficient in COEFFICIENTS
    {
        series = (series + coefficient) * rest;
    }
    let exp_m1_rest = rest + series * rest;
    let power = f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52);
    let exp = power * exp_m1_rest + power;
    (if is_negligible { 0. } else { exp }, power * exp_m1_rest + (power - 1.))
}

/// Computes `exp(x) - 1` for a negative x, without rounding errors when x is small.
#[inline(always)]
fn exp_m1_negative(x: f64) -> f64
{
    exp_and_exp_m1(x).1
}

/// Limits a distance once it is divided by the length scale, its powers must stay finite.
#[inline(always)]
fn limit_scaled_distance(distance: f64) -> f64
{
    if distance > 1e50 { 1e50 } else { distance }
}

/// Computes `x² * sum(coefficients * x^k)`.
#[inline(always)]
fn series(x: f64, coefficients: &[f64]) -> f64
{
    let mut sum = 0.;
    for &coefficient in coefficients.iter().rev()
    {
        sum = sum * x + coefficient;
    }
    x * x * sum
}

/// Computes `(1 + x) * exp(-x) - 1` without rounding errors when x is small.
#[inline(always)]
fn matern1_m1(x: f64) -> f64
{
    // formula: (-1)^k / k! * (1 - k), starting at k = 2
    const COEFFICIENTS: [f64; 15] = [-1. / 2.,
                                     1. / 3.,
                                     -1. / 8.,
                                     1. / 30.,
                                     -1. / 144.,
                                     1. / 840.,
                                     -1. / 5760.,
                                     1. / 45360.,
                                     -1. / 403200.,
                                     1. / 3991680.,
                                     -1. / 43545600.,
                                     1. / 518918400.,
                                     -1. / 6706022400.,
                                     1. / 93405312000.,
                                     -1. / 1394852659200.];
    let direct = (1. + x) * exp_and_exp_m1(-x).0 - 1.;
    let series = series(x, &COEFFICIENTS);
    if x < 0.5 { series } else { direct }
}

/// Computes `(1 + x + x²/3) * exp(-x) - 1` without rounding errors when x is small.
#[inline(always)]
fn matern2_m1(x: f64) -> f64
{
    // formula: (-1)^k / k! * (1 - k) * (3 - k) / 3, starting at k = 2
    const COEFFICIENTS: [f64; 15] = [-1. / 6.,
                                     0.,
                                     1. / 24.,
                                     -1. / 45.,
                                     1. / 144.,
                                     -1. / 630.,
                                     1. / 3456.,
                                     -1. / 22680.,
                                     1. / 172800.,
                                     -1. / 1496880.,
                                     1. / 14515200.,
                                     -1. / 155675520.,
                                     1. / 1828915200.,
                                     -1. / 23351328000.,
                                     1. / 321889075200.];
    let direct = (1. + x + x * x / 3.) * exp_and_exp_m1(-x).0 - 1.;
    let series = series(x, &COEFFICIENTS);
    if x < 0.5 { series } else { direct }
}

/// Mean of the squared outputs, a guess of the amplitude for the kernels that also model the mean of the data.
/// Returns `None` if all the outputs are zero.
fn fit_amplitude_square(training_outputs: &DVector<f64>) -> Option<f64>
{
    Some(training_outputs.norm_squared() / training_outputs.nrows() as f64).filter(|&v| v > 0.)
}

/// Mean of the squared norm of the inputs.
/// Returns `None` if all the inputs are zero.
fn fit_input_square(training_inputs: &DMatrix<f64>) -> Option<f64>
{
    Some(training_inputs.norm_squared() / training_inputs.nrows() as f64).filter(|&v| v > 0.)
}

/// Provides a rough estimate for the bandwidth of each input dimension.
///
/// They are such that the typical scaled distance between two points is close to two.
fn fit_bandwidth_per_dimension(training_inputs: &DMatrix<f64>) -> Vec<f64>
{
    let nb_dimensions = training_inputs.ncols() as f64;
    training_inputs.column_iter()
                   .map(|column| {
                       // The mean squared difference between two values is two times the variance.
                       if is_constant(&column) { 1. } else { (nb_dimensions * column.variance() / 2.).sqrt() }
                   })
                   .collect()
}

/// Computes the squared distance between two inputs after a division by the length scale of each dimension.
fn scaled_distance_squared(x: &[f64], y: &[f64], ls: &[f64]) -> f64
{
    let distance_squared = x.iter()
                            .zip(y)
                            .zip(ls.iter().copied().chain(std::iter::repeat(1.)))
                            .map(|((a, b), l)| ((a - b) / l).powi(2))
                            .sum();
    limit_distance_squared(distance_squared)
}

/// Panics if there are too many length scales.
fn check_length_scales(x: &[f64], ls: &[f64])
{
    assert!(ls.len() <= x.len(), "There are more length scales than input dimensions.");
}

/// Can the kernel be multiplied by a constant?
fn is_scalable<K: Kernel>(kernel: &mut K) -> bool
{
    kernel.rescale(1.)
}

/// Computes the dot products of an input and several others.
fn dots(x: &[f64], inputs: &Inputs, products: &mut [f64])
{
    products.fill(0.);
    for (column, a) in x.iter().enumerate()
    {
        for (product, b) in products.iter_mut().zip(inputs.column(column))
        {
            *product += a * b;
        }
    }
}

/// Computes the squared norm of several inputs.
fn squared_norms(inputs: &Inputs) -> Vec<f64>
{
    let mut norms = vec![0.; inputs.nrows()];
    for column in 0..inputs.ncols()
    {
        for (norm, value) in norms.iter_mut().zip(inputs.column(column))
        {
            *norm += value * value;
        }
    }
    norms
}

/// Computes a power, faster for the small exponents.
#[inline(always)]
fn power(x: f64, exponent: f64) -> f64
{
    if exponent == 0.
    {
        1.
    }
    else if exponent == 1.
    {
        x
    }
    else if exponent == 2.
    {
        x * x
    }
    else if exponent == 3.
    {
        x * x * x
    }
    else
    {
        x.powf(exponent)
    }
}

/// Computes the dot product of two inputs.
fn dot(x: &[f64], y: &[f64]) -> f64
{
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

//---------------------------------------------------------------------------------------
// KERNEL COMBINATION

/// The sum of two kernels.
///
/// It is created by adding two kernels, see [`KernelArith`].
///
/// This is an easy way to test different combinations, it is more efficient to implement the final kernel yourself.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct KernelSum<T, U>
    where T: Kernel,
          U: Kernel
{
    k1: T,
    k2: U
}

/// Computes the sum of the two associated kernels.
impl<T, U> Kernel for KernelSum<T, U>
    where T: Kernel,
          U: Kernel
{
    fn nb_parameters(&self) -> usize
    {
        self.k1.nb_parameters() + self.k2.nb_parameters()
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.k1.kernel(x, y) + self.k2.kernel(x, y)
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        let (gradient1, gradient2) = gradient.split_at_mut(self.k1.nb_parameters());
        self.k1.gradient(x, y, gradient1);
        self.k2.gradient(x, y, gradient2);
    }

    fn constant(&self) -> f64
    {
        self.k1.constant() + self.k2.constant()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        let (gradient1, gradient2) = gradient.split_at_mut(self.k1.nb_parameters());
        self.k1.constant_gradient(gradient1);
        self.k2.constant_gradient(gradient2);
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        let mut covariances2 = vec![0.; covariances.len()];
        self.k1.kernel_batch(x, inputs, covariances);
        self.k2.kernel_batch(x, inputs, &mut covariances2);
        covariances.iter_mut().zip(covariances2).for_each(|(c1, c2)| *c1 += c2);
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let (gradients1, gradients2) = gradients.split_at_mut(self.k1.nb_parameters() * inputs.nrows());
        self.k1.gradient_batch(x, inputs, gradients1);
        self.k2.gradient_batch(x, inputs, gradients2);
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        let is_scalable = is_scalable(&mut self.k1) && is_scalable(&mut self.k2);
        is_scalable && self.k1.rescale(scale) && self.k2.rescale(scale)
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        let mut parameters = self.k1.get_parameters();
        parameters.append(&mut self.k2.get_parameters());
        parameters
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        let (parameters1, parameters2) = parameters.split_at(self.k1.nb_parameters());
        self.k1.set_parameters(parameters1);
        self.k2.set_parameters(parameters2);
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        match parameter.checked_sub(self.k1.nb_parameters())
        {
            None => self.k1.can_change_sign(parameter),
            Some(parameter) => self.k2.can_change_sign(parameter)
        }
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.k1.heuristic_fit(training_inputs, training_outputs);
        self.k2.heuristic_fit(training_inputs, training_outputs);
    }
}

impl<T: Kernel, U: Kernel> Default for KernelSum<T, U>
{
    fn default() -> Self
    {
        let k1 = T::default();
        let k2 = U::default();
        KernelSum { k1, k2 }
    }
}

/// The point-wise product of two kernels.
///
/// It is created by multiplying two kernels, see [`KernelArith`].
///
/// This is an easy way to test different combinations, it is more efficient to implement the final kernel yourself.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct KernelProd<T, U>
    where T: Kernel,
          U: Kernel
{
    k1: T,
    k2: U
}

/// Computes the product of the two associated kernels.
impl<T, U> Kernel for KernelProd<T, U>
    where T: Kernel,
          U: Kernel
{
    fn nb_parameters(&self) -> usize
    {
        self.k1.nb_parameters() + self.k2.nb_parameters()
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        // formula: (c1 + k1) * (c2 + k2) - c1 * c2
        let k2 = self.k2.kernel(x, y);
        self.k1.kernel(x, y) * (self.k2.constant() + k2) + self.k1.constant() * k2
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        let nb_parameters1 = self.k1.nb_parameters();
        let (k1, k2) = (self.k1.kernel(x, y), self.k2.kernel(x, y));
        let (gradient1, gradient2) = gradient.split_at_mut(nb_parameters1);
        self.k1.gradient(x, y, gradient1);
        self.k2.gradient(x, y, gradient2);
        let mut constant_gradient = vec![0.; self.nb_parameters()];
        self.k1.constant_gradient(&mut constant_gradient[..nb_parameters1]);
        self.k2.constant_gradient(&mut constant_gradient[nb_parameters1..]);
        for (g, c) in gradient1.iter_mut().zip(&constant_gradient[..nb_parameters1])
        {
            *g = *g * (self.k2.constant() + k2) + c * k2;
        }
        for (g, c) in gradient2.iter_mut().zip(&constant_gradient[nb_parameters1..])
        {
            *g = *g * (self.k1.constant() + k1) + c * k1;
        }
    }

    fn constant(&self) -> f64
    {
        self.k1.constant() * self.k2.constant()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        let (gradient1, gradient2) = gradient.split_at_mut(self.k1.nb_parameters());
        self.k1.constant_gradient(gradient1);
        self.k2.constant_gradient(gradient2);
        gradient1.iter_mut().for_each(|g| *g *= self.k2.constant());
        gradient2.iter_mut().for_each(|g| *g *= self.k1.constant());
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        let (constant1, constant2) = (self.k1.constant(), self.k2.constant());
        let mut covariances2 = vec![0.; covariances.len()];
        self.k1.kernel_batch(x, inputs, covariances);
        self.k2.kernel_batch(x, inputs, &mut covariances2);
        for (k1, k2) in covariances.iter_mut().zip(covariances2)
        {
            *k1 = *k1 * (constant2 + k2) + constant1 * k2;
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let nb_inputs = inputs.nrows();
        let nb_parameters1 = self.k1.nb_parameters();
        let (mut covariances1, mut covariances2) = (vec![0.; nb_inputs], vec![0.; nb_inputs]);
        self.k1.kernel_batch(x, inputs, &mut covariances1);
        self.k2.kernel_batch(x, inputs, &mut covariances2);
        let mut constant_gradient = vec![0.; self.nb_parameters()];
        self.k1.constant_gradient(&mut constant_gradient[..nb_parameters1]);
        self.k2.constant_gradient(&mut constant_gradient[nb_parameters1..]);

        let (gradients1, gradients2) = gradients.split_at_mut(nb_parameters1 * nb_inputs);
        self.k1.gradient_batch(x, inputs, gradients1);
        self.k2.gradient_batch(x, inputs, gradients2);
        for (p, gradients) in gradients.chunks_exact_mut(nb_inputs.max(1)).enumerate()
        {
            // The derivative of a kernel is multiplied by the other kernel.
            let (constant, covariances) = if p < nb_parameters1
            {
                (self.k2.constant(), &covariances2)
            }
            else
            {
                (self.k1.constant(), &covariances1)
            };
            for (g, k) in gradients.iter_mut().zip(covariances)
            {
                *g = *g * (constant + k) + constant_gradient[p] * k;
            }
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.k1.rescale(scale) || self.k2.rescale(scale)
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        let mut parameters = self.k1.get_parameters();
        parameters.append(&mut self.k2.get_parameters());
        parameters
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        let (parameters1, parameters2) = parameters.split_at(self.k1.nb_parameters());
        self.k1.set_parameters(parameters1);
        self.k2.set_parameters(parameters2);
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        match parameter.checked_sub(self.k1.nb_parameters())
        {
            None => self.k1.can_change_sign(parameter),
            Some(parameter) => self.k2.can_change_sign(parameter)
        }
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        // Only one of the kernels should take the amplitude of the outputs.
        let standard_deviation = output_variance(training_outputs).sqrt();
        let normalized_outputs = if standard_deviation > 0.
        {
            training_outputs / standard_deviation
        }
        else
        {
            training_outputs.clone()
        };
        if is_scalable(&mut self.k1)
        {
            self.k1.heuristic_fit(training_inputs, training_outputs);
            self.k2.heuristic_fit(training_inputs, &normalized_outputs);
        }
        else
        {
            self.k1.heuristic_fit(training_inputs, &normalized_outputs);
            self.k2.heuristic_fit(training_inputs, training_outputs);
        }
    }
}

impl<T: Kernel, U: Kernel> Default for KernelProd<T, U>
{
    fn default() -> Self
    {
        let k1 = T::default();
        let k2 = U::default();
        KernelProd { k1, k2 }
    }
}

/// A wrapper used to add and multiply kernels.
///
/// ```rust
/// # use friedrich::kernel::*;
/// // Wrap the kernels, their sum and product are kernels.
/// let trend_and_pattern = KernelArith(Linear::default()) + KernelArith(Periodic::default());
///
/// // Wrap the result to combine it again.
/// let kernel = KernelArith(trend_and_pattern) * KernelArith(Gaussian::default());
/// ```
///
/// Use [`Kernel::get_parameters`] to read the parameters of the result:
///
/// ```rust
/// use friedrich::kernel::{Gaussian, Kernel, KernelArith, Periodic};
///
/// let kernel = KernelArith(Gaussian::new(10., 1.)) * KernelArith(Periodic::new(1., 2., 1.));
/// // The parameters of the first kernel (length scale, amplitude), then the ones of the second (length scale, period, amplitude).
/// assert_eq!(kernel.get_parameters(), vec![10., 1., 1., 2., 1.]);
/// ```
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct KernelArith<K: Kernel>(pub K);

impl<T: Kernel, U: Kernel> Add<KernelArith<T>> for KernelArith<U>
{
    type Output = KernelSum<U, T>;

    fn add(self, ker: KernelArith<T>) -> KernelSum<U, T>
    {
        KernelSum { k1: self.0, k2: ker.0 }
    }
}

impl<T: Kernel, U: Kernel> Mul<KernelArith<T>> for KernelArith<U>
{
    type Output = KernelProd<U, T>;

    fn mul(self, ker: KernelArith<T>) -> KernelProd<U, T>
    {
        KernelProd { k1: self.0, k2: ker.0 }
    }
}

/// Applies a kernel to some of the columns of the input.
///
/// It lets you use a different kernel for each input:
///
/// ```rust
/// # use friedrich::gaussian_process::GaussianProcess;
/// # use friedrich::kernel::*;
/// // The first column is a time, the second is a category.
/// let inputs = vec![vec![0.1, 0.], vec![0.9, 1.], vec![2.1, 0.], vec![2.8, 1.]];
/// let outputs = vec![1., 3., 0.5, 2.];
///
/// let time = OnColumns::new(vec![0], Gaussian::default());
/// let category = OnColumns::new(vec![1], Hamming::default());
/// let gp = GaussianProcess::builder(inputs, outputs).set_kernel(KernelArith(time) * KernelArith(category))
///                                                   .fit_kernel()
///                                                   .train();
/// ```
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct OnColumns<K: Kernel>
{
    /// Indices of the columns, starting from zero. All the columns are used if it is empty.
    pub columns: Vec<usize>,
    /// Kernel applied to the columns.
    pub kernel: K
}

impl<K: Kernel> OnColumns<K>
{
    /// Applies a kernel to the given columns, their indices start from zero.
    pub fn new(columns: Vec<usize>, kernel: K) -> Self
    {
        OnColumns { columns, kernel }
    }
}

/// Maximum number of columns that are copied without an allocation.
const MAX_STACK_COLUMNS: usize = 8;

/// Copies some columns of an input, `buffer` is used if it is large enough.
fn select_columns<'a>(input: &[f64],
                      columns: &[usize],
                      buffer: &'a mut [f64; MAX_STACK_COLUMNS],
                      allocated: &'a mut Vec<f64>)
                      -> &'a [f64]
{
    check_columns(columns, input.len());
    let nb_columns = columns.len();
    let values = if nb_columns <= MAX_STACK_COLUMNS
    {
        &mut buffer[..nb_columns]
    }
    else
    {
        allocated.resize(nb_columns, 0.);
        allocated.as_mut_slice()
    };
    for (value, &column) in values.iter_mut().zip(columns)
    {
        *value = input[column];
    }
    values
}

/// Panics if a column does not exist.
fn check_columns(columns: &[usize], nb_columns: usize)
{
    for &column in columns
    {
        assert!(column < nb_columns,
                "OnColumns: there is no column {column}, the inputs have {nb_columns} columns.");
    }
}

impl<K: Kernel> Kernel for OnColumns<K>
{
    fn nb_parameters(&self) -> usize
    {
        self.kernel.nb_parameters()
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        if self.columns.is_empty()
        {
            return self.kernel.kernel(x, y);
        }
        let (mut buffer_x, mut buffer_y) = ([0.; MAX_STACK_COLUMNS], [0.; MAX_STACK_COLUMNS]);
        let (mut allocated_x, mut allocated_y) = (Vec::new(), Vec::new());
        let x = select_columns(x, &self.columns, &mut buffer_x, &mut allocated_x);
        let y = select_columns(y, &self.columns, &mut buffer_y, &mut allocated_y);
        self.kernel.kernel(x, y)
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        if self.columns.is_empty()
        {
            return self.kernel.gradient(x, y, gradient);
        }
        let (mut buffer_x, mut buffer_y) = ([0.; MAX_STACK_COLUMNS], [0.; MAX_STACK_COLUMNS]);
        let (mut allocated_x, mut allocated_y) = (Vec::new(), Vec::new());
        let x = select_columns(x, &self.columns, &mut buffer_x, &mut allocated_x);
        let y = select_columns(y, &self.columns, &mut buffer_y, &mut allocated_y);
        self.kernel.gradient(x, y, gradient)
    }

    fn constant(&self) -> f64
    {
        self.kernel.constant()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        self.kernel.constant_gradient(gradient)
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        if self.columns.is_empty()
        {
            return self.kernel.kernel_batch(x, inputs, covariances);
        }
        let (mut buffer, mut allocated) = ([0.; MAX_STACK_COLUMNS], Vec::new());
        let x = select_columns(x, &self.columns, &mut buffer, &mut allocated);
        let inputs = EMatrix::new(inputs.select_columns(&self.columns));
        self.kernel.kernel_batch(x, &inputs.as_inputs(), covariances)
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        if self.columns.is_empty()
        {
            return self.kernel.gradient_batch(x, inputs, gradients);
        }
        let (mut buffer, mut allocated) = ([0.; MAX_STACK_COLUMNS], Vec::new());
        let x = select_columns(x, &self.columns, &mut buffer, &mut allocated);
        let inputs = EMatrix::new(inputs.select_columns(&self.columns));
        self.kernel.gradient_batch(x, &inputs.as_inputs(), gradients)
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.kernel.rescale(scale)
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        self.kernel.get_parameters()
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.kernel.set_parameters(parameters)
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        self.kernel.can_change_sign(parameter)
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        if self.columns.is_empty()
        {
            self.kernel.heuristic_fit(training_inputs, training_outputs)
        }
        else
        {
            check_columns(&self.columns, training_inputs.ncols());
            self.kernel.heuristic_fit(&training_inputs.select_columns(&self.columns), training_outputs)
        }
    }
}

//---------------------------------------------------------------------------------------
// CLASSICAL KERNELS

/// The Linear Kernel.
///
/// k(x,y) = x^Ty + c
///
/// It expects slopes that are close to one. Use a [`Polynomial`] kernel with `d = 1` to also fit the scale of the slope.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Linear
{
    /// The constant added to the inner product.
    pub c: f64
}

impl Linear
{
    /// Constructs a new Linear Kernel.
    pub fn new(c: f64) -> Linear
    {
        Linear { c }
    }
}

/// Constructs the default Linear Kernel.
///
/// The defaults are:
/// - c = 1
impl Default for Linear
{
    fn default() -> Linear
    {
        Linear { c: 1f64 }
    }
}

impl Kernel for Linear
{
    fn nb_parameters(&self) -> usize
    {
        1
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        dot(x, y)
    }

    fn gradient(&self, _x: &[f64], _y: &[f64], gradient: &mut [f64])
    {
        gradient[0] = 0.;
    }

    fn constant(&self) -> f64
    {
        self.c.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient[0] = self.c.signum();
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        dots(x, inputs, covariances);
    }

    fn gradient_batch(&self, _x: &[f64], _inputs: &Inputs, gradients: &mut [f64])
    {
        gradients.fill(0.);
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.c]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.c = parameters[0];
    }

    fn heuristic_fit(&mut self, _training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.c = fit_amplitude_square(training_outputs).unwrap_or(self.c);
    }
}

//-----------------------------------------------

/// The Polynomial Kernel.
///
/// k(x,y) = (αx^Ty + c)^d
///
/// `d` is not modified when the parameters are fitted, as the kernel is only valid in general if `d` is an integer.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Polynomial
{
    /// The scaling of the inner product.
    pub alpha: f64,
    /// The constant added to the inner product.
    pub c: f64,
    /// The power to raise the sum to.
    pub d: f64
}

impl Polynomial
{
    /// Constructs a new Polynomial Kernel.
    pub fn new(alpha: f64, c: f64, d: f64) -> Polynomial
    {
        Polynomial { alpha, c, d }
    }
}

/// Constructs the default Polynomial Kernel.
///
/// The defaults are:
/// - alpha = 1
/// - c = 1
/// - d = 2
impl Default for Polynomial
{
    fn default() -> Polynomial
    {
        Polynomial { alpha: 1f64, c: 1f64, d: 2f64 }
    }
}

/// Computes `(c + x)^exponent - c^exponent` for a positive c, without rounding errors when x is small.
#[inline(always)]
fn power_difference(c: f64, x: f64, exponent: f64) -> f64
{
    if exponent == 0.
    {
        0.
    }
    else if exponent == 1.
    {
        x
    }
    else if exponent == 2.
    {
        x * (2. * c + x)
    }
    else if exponent == 3.
    {
        x * (3. * c * (c + x) + x * x)
    }
    else if x.abs() < 0.5 * c
    {
        power(c, exponent) * (exponent * (x / c).ln_1p()).exp_m1()
    }
    else
    {
        power(c + x, exponent) - power(c, exponent)
    }
}

impl Polynomial
{
    /// Computes the kernel without its constant from the dot product of the inputs.
    #[inline(always)]
    fn covariance(&self, product: f64) -> f64
    {
        let (x, c) = (self.alpha.abs() * product, self.c.abs());
        if self.constant() == 0. { power(c + x, self.d) } else { power_difference(c, x, self.d) }
    }

    /// Computes the derivative of the kernel for alpha and c, without its constant, from the dot product of the inputs.
    #[inline(always)]
    fn covariance_gradient(&self, product: f64) -> (f64, f64)
    {
        let (x, c) = (self.alpha.abs() * product, self.c.abs());
        let grad_alpha = self.alpha.signum() * product * self.d * power(c + x, self.d - 1.);
        let grad_inner = if self.constant() == 0.
        {
            power(c + x, self.d - 1.)
        }
        else
        {
            power_difference(c, x, self.d - 1.)
        };
        (grad_alpha, self.c.signum() * self.d * grad_inner)
    }
}

impl Kernel for Polynomial
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.covariance(dot(x, y))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        (gradient[0], gradient[1]) = self.covariance_gradient(dot(x, y));
    }

    fn constant(&self) -> f64
    {
        let constant = power(self.c.abs(), self.d);
        // The formulas without the constant require a c that is not zero.
        if self.c != 0. && constant.is_normal() { constant } else { 0. }
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        let has_constant = self.constant() != 0.;
        gradient[0] = 0.;
        gradient[1] =
            if has_constant { self.c.signum() * self.d * power(self.c.abs(), self.d - 1.) } else { 0. };
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        dots(x, inputs, covariances);
        covariances.iter_mut().for_each(|covariance| *covariance = self.covariance(*covariance));
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let (gradients_alpha, gradients_c) = gradients.split_at_mut(inputs.nrows());
        dots(x, inputs, gradients_alpha);
        for (gradient_alpha, gradient_c) in gradients_alpha.iter_mut().zip(gradients_c)
        {
            (*gradient_alpha, *gradient_c) = self.covariance_gradient(*gradient_alpha);
        }
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.alpha, self.c]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.alpha = parameters[0];
        self.c = parameters[1];
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        // Both terms have the scale of the outputs once they are raised to the power d.
        if let Some(amplitude) = fit_amplitude_square(training_outputs)
        {
            self.c = amplitude.powf(1. / self.d);
            self.alpha = self.c / fit_input_square(training_inputs).unwrap_or(1.);
        }
    }
}

//-----------------------------------------------

/// A kernel with an amplitude and a length scale, that only depends on the distance between its inputs.
trait Isotropic
{
    /// Computes the similarity of two inputs minus one, from their squared distance.
    fn similarity_m1(&self, distance_squared: f64) -> f64;

    /// Computes the similarity minus one and its derivative for the length scale.
    fn similarity_gradient(&self, distance_squared: f64) -> (f64, f64);

    /// Converts a typical distance to a length scale.
    fn length_scale(distance: f64) -> f64
    {
        distance
    }
}

/// Implements the `Kernel` trait for an `Isotropic` kernel.
macro_rules! implement_isotropic_kernel {
    ($kernel:ident) => {
        impl Kernel for $kernel
        {
            fn nb_parameters(&self) -> usize
            {
                2
            }

            fn kernel(&self, x: &[f64], y: &[f64]) -> f64
            {
                self.ampl.abs() * self.similarity_m1(distance_squared(x, y))
            }

            fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
            {
                let (similarity_m1, grad_ls) = self.similarity_gradient(distance_squared(x, y));
                gradient[0] = self.ampl.abs() * grad_ls;
                gradient[1] = self.ampl.signum() * similarity_m1;
            }

            fn constant(&self) -> f64
            {
                self.ampl.abs()
            }

            fn constant_gradient(&self, gradient: &mut [f64])
            {
                gradient.copy_from_slice(&[0., self.ampl.signum()]);
            }

            fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
            {
                distances_squared(x, inputs, &[], covariances);
                for covariance in covariances
                {
                    *covariance = self.ampl.abs() * self.similarity_m1(*covariance);
                }
            }

            fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
            {
                let (gradients_ls, gradients_ampl) = gradients.split_at_mut(inputs.nrows());
                distances_squared(x, inputs, &[], gradients_ls);
                for (gradient_ls, gradient_ampl) in gradients_ls.iter_mut().zip(gradients_ampl)
                {
                    let (similarity_m1, grad_ls) = self.similarity_gradient(*gradient_ls);
                    *gradient_ls = self.ampl.abs() * grad_ls;
                    *gradient_ampl = self.ampl.signum() * similarity_m1;
                }
            }

            fn rescale(&mut self, scale: f64) -> bool
            {
                self.ampl *= scale;
                true
            }

            fn get_parameters(&self) -> Vec<f64>
            {
                vec![self.ls, self.ampl]
            }

            fn set_parameters(&mut self, parameters: &[f64])
            {
                self.ls = parameters[0];
                self.ampl = parameters[1];
            }

            fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
            {
                self.ls = fit_bandwidth_mean(training_inputs).map_or(self.ls, Self::length_scale);
                self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
            }
        }
    };
}

//-----------------------------------------------

/// The Gaussian Kernel.
///
/// Equivalent to a squared exponential kernel.
///
/// k(x,y) = A exp(-||x-y||² / 2l²)
///
/// Where A is the amplitude and l the length scale.
pub type Gaussian = SquaredExp;

/// The Squared Exponential Kernel.
///
/// Equivalent to a gaussian kernel.
///
/// k(x,y) = A exp(-||x-y||² / 2l²)
///
/// Where A is the amplitude and l the length scale.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct SquaredExp
{
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl SquaredExp
{
    /// Constructs a new Squared Exponential Kernel.
    pub fn new(ls: f64, ampl: f64) -> SquaredExp
    {
        SquaredExp { ls, ampl }
    }
}

/// Constructs the default Squared Exponential Kernel.
///
/// The defaults are:
/// - ls = 1
/// - ampl = 1
impl Default for SquaredExp
{
    fn default() -> SquaredExp
    {
        SquaredExp { ls: 1f64, ampl: 1f64 }
    }
}

impl Isotropic for SquaredExp
{
    #[inline(always)]
    fn similarity_m1(&self, distance_squared: f64) -> f64
    {
        exp_m1_negative(-distance_squared / (2. * self.ls * self.ls))
    }

    #[inline(always)]
    fn similarity_gradient(&self, distance_squared: f64) -> (f64, f64)
    {
        let (similarity, similarity_m1) = exp_and_exp_m1(-distance_squared / (2. * self.ls * self.ls));
        (similarity_m1, distance_squared * similarity / (self.ls * self.ls * self.ls))
    }
}

implement_isotropic_kernel!(SquaredExp);

//-----------------------------------------------

/// The Exponential Kernel.
///
/// k(x,y) = A exp(-||x-y|| / 2l²)
///
/// Where A is the amplitude and l is the length scale.
/// The distance is divided by `2l²`: this length scale is the square root of a distance.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Exponential
{
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Exponential
{
    /// Constructs a new Exponential Kernel.
    pub fn new(ls: f64, ampl: f64) -> Exponential
    {
        Exponential { ls, ampl }
    }
}

/// Constructs the default Exponential Kernel.
///
/// The defaults are:
/// - ls = 1
/// - ampl = 1
impl Default for Exponential
{
    fn default() -> Exponential
    {
        Exponential { ls: 1f64, ampl: 1f64 }
    }
}

impl Isotropic for Exponential
{
    #[inline(always)]
    fn similarity_m1(&self, distance_squared: f64) -> f64
    {
        exp_m1_negative(-distance_squared.sqrt() / (2. * self.ls * self.ls))
    }

    #[inline(always)]
    fn similarity_gradient(&self, distance_squared: f64) -> (f64, f64)
    {
        let distance = distance_squared.sqrt();
        let (similarity, similarity_m1) = exp_and_exp_m1(-distance / (2. * self.ls * self.ls));
        (similarity_m1, distance * similarity / (self.ls * self.ls * self.ls))
    }

    fn length_scale(distance: f64) -> f64
    {
        // Two points at this distance have a similarity of exp(-1), as the kernel divides the distance by 2l².
        (distance / 2.).sqrt()
    }
}

implement_isotropic_kernel!(Exponential);

//-----------------------------------------------

/// The Matérn1 Kernel, which is differentiable once and corresponds to a classical Matérn kernel with nu=3/2.
///
/// k(x,y) = A (1 + ||x-y||sqrt(3)/l) exp(-||x-y||sqrt(3)/l)
///
/// Where A is the amplitude and l is the length scale.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Matern1
{
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Matern1
{
    /// Constructs a new Matérn1 Kernel.
    pub fn new(ls: f64, ampl: f64) -> Matern1
    {
        Matern1 { ls, ampl }
    }
}

/// Constructs the default Matérn1 Kernel.
///
/// The defaults are:
/// - ls = 1
/// - ampl = 1
impl Default for Matern1
{
    fn default() -> Matern1
    {
        Matern1 { ls: 1f64, ampl: 1f64 }
    }
}

impl Isotropic for Matern1
{
    #[inline(always)]
    fn similarity_m1(&self, distance_squared: f64) -> f64
    {
        matern1_m1(limit_scaled_distance((3. * distance_squared).sqrt() / self.ls.abs()))
    }

    #[inline(always)]
    fn similarity_gradient(&self, distance_squared: f64) -> (f64, f64)
    {
        let x = limit_scaled_distance((3. * distance_squared).sqrt() / self.ls.abs());
        (matern1_m1(x), x * x * exp_and_exp_m1(-x).0 / self.ls)
    }
}

implement_isotropic_kernel!(Matern1);

//-----------------------------------------------

/// The Matérn2 Kernel, which is differentiable twice and corresponds to a classical Matérn kernel with nu=5/2.
///
/// k(x,y) = A (1 + ||x-y||sqrt(5)/l + ||x-y||²5/3l²) exp(-||x-y||sqrt(5)/l)
///
/// Where A is the amplitude and l is the length scale.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Matern2
{
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Matern2
{
    /// Constructs a new Matérn2 Kernel.
    pub fn new(ls: f64, ampl: f64) -> Matern2
    {
        Matern2 { ls, ampl }
    }
}

/// Constructs the default Matérn2 Kernel.
///
/// The defaults are:
/// - ls = 1
/// - ampl = 1
impl Default for Matern2
{
    fn default() -> Matern2
    {
        Matern2 { ls: 1f64, ampl: 1f64 }
    }
}

impl Isotropic for Matern2
{
    #[inline(always)]
    fn similarity_m1(&self, distance_squared: f64) -> f64
    {
        matern2_m1(limit_scaled_distance((5. * distance_squared).sqrt() / self.ls.abs()))
    }

    #[inline(always)]
    fn similarity_gradient(&self, distance_squared: f64) -> (f64, f64)
    {
        let x = limit_scaled_distance((5. * distance_squared).sqrt() / self.ls.abs());
        (matern2_m1(x), x * x * (1. + x) * exp_and_exp_m1(-x).0 / (3. * self.ls))
    }
}

implement_isotropic_kernel!(Matern2);

//-----------------------------------------------

/// The Hyperbolic Tangent Kernel.
///
/// k(x,y) = tanh(αx^Ty + c)
///
/// *WARNING:* this is not a valid covariance function for all parameters and data, training can thus fail.
/// Start with a small `alpha` and a large noise if you fit it.
///
/// It comes from support vector machines, where it is also called the sigmoid kernel.
/// Use it to reproduce such a model, or if you know that it is valid for your data.
/// Prefer [`NeuralNetwork`] to model functions that look like the output of a neural network, it is always valid.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct HyperTan
{
    /// The scaling of the inner product.
    pub alpha: f64,
    /// The constant added to the inner product.
    pub c: f64
}

impl HyperTan
{
    /// Constructs a new Hyperbolic Tangent Kernel.
    pub fn new(alpha: f64, c: f64) -> HyperTan
    {
        HyperTan { alpha, c }
    }
}

/// Constructs the default Hyperbolic Tangent Kernel.
///
/// The defaults are:
/// - alpha = 1
/// - c = 0
impl Default for HyperTan
{
    fn default() -> HyperTan
    {
        HyperTan { alpha: 1f64, c: 0f64 }
    }
}

impl HyperTan
{
    /// Computes the kernel without its constant from the dot product of the inputs.
    fn covariance(&self, product: f64) -> f64
    {
        let x = self.alpha * product;
        let constant = self.constant();
        if constant == 0. || x.abs() > 1.
        {
            return (x + self.c).tanh() - constant;
        }
        // formula: tanh(x + c) - tanh(c) = tanh(x) * (1 - tanh(c)²) / (1 + tanh(x) * tanh(c))
        let tanh = x.tanh();
        tanh / (self.c.cosh().powi(2) * (1. + tanh * constant))
    }

    /// Computes the derivative of the kernel for alpha and c, without its constant, from the dot product of the inputs.
    fn covariance_gradient(&self, product: f64) -> (f64, f64)
    {
        let derivative = 1. / (self.alpha * product + self.c).cosh().powi(2);
        let constant = self.constant();
        // formula: 1 / cosh(a)² - 1 / cosh(b)² = (tanh(b) - tanh(a)) * (tanh(b) + tanh(a))
        let covariance = self.covariance(product);
        let grad_c = if constant == 0. { derivative } else { -covariance * (covariance + 2. * constant) };
        (product * derivative, grad_c)
    }
}

impl Kernel for HyperTan
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.covariance(dot(x, y))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        (gradient[0], gradient[1]) = self.covariance_gradient(dot(x, y));
    }

    fn constant(&self) -> f64
    {
        self.c.tanh().max(0.)
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient[0] = 0.;
        gradient[1] = if self.constant() > 0. { 1. / self.c.cosh().powi(2) } else { 0. };
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        dots(x, inputs, covariances);
        covariances.iter_mut().for_each(|covariance| *covariance = self.covariance(*covariance));
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let (gradients_alpha, gradients_c) = gradients.split_at_mut(inputs.nrows());
        dots(x, inputs, gradients_alpha);
        for (gradient_alpha, gradient_c) in gradients_alpha.iter_mut().zip(gradients_c)
        {
            (*gradient_alpha, *gradient_c) = self.covariance_gradient(*gradient_alpha);
        }
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.alpha, self.c]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.alpha = parameters[0];
        self.c = parameters[1];
    }
}

//-----------------------------------------------

/// The Inverse Multiquadric Kernel.
///
/// k(x,y) = A / sqrt(1 + ||x-y||² / l²)
///
/// Where A is the amplitude and l the length scale.
///
/// It decreases slowly with the distance, which keeps far away points correlated.
/// It is a [`RationalQuadratic`] kernel with `alpha = 1/2`.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct InverseMultiquadric
{
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl InverseMultiquadric
{
    /// Constructs a new Inverse Multiquadric Kernel.
    pub fn new(ls: f64, ampl: f64) -> InverseMultiquadric
    {
        InverseMultiquadric { ls, ampl }
    }
}

/// Constructs the default Inverse Multiquadric Kernel.
///
/// The defaults are:
/// - ls = 1
/// - ampl = 1
impl Default for InverseMultiquadric
{
    fn default() -> InverseMultiquadric
    {
        InverseMultiquadric { ls: 1f64, ampl: 1f64 }
    }
}

impl Isotropic for InverseMultiquadric
{
    #[inline(always)]
    fn similarity_m1(&self, distance_squared: f64) -> f64
    {
        // formula: 1/sqrt(1+x) - 1 = -x / (sqrt(1+x) * (1 + sqrt(1+x)))
        let x = limit_distance_squared(distance_squared / (self.ls * self.ls));
        let root = (1. + x).sqrt();
        -(x / root) / (1. + root)
    }

    #[inline(always)]
    fn similarity_gradient(&self, distance_squared: f64) -> (f64, f64)
    {
        let x = limit_distance_squared(distance_squared / (self.ls * self.ls));
        let similarity_m1 = self.similarity_m1(distance_squared);
        (similarity_m1, x / (1. + x) / (1. + x).sqrt() / self.ls)
    }
}

implement_isotropic_kernel!(InverseMultiquadric);

//-----------------------------------------------

/// The Rational Quadratic Kernel.
///
/// k(x,y) = A (1 + ||x-y||² / (2αl²))^-α
///
/// Where A is the amplitude, l the length scale and α the weight of the large distances.
/// It is a mix of gaussian kernels with different length scales.
#[derive(Clone, Copy, Debug)]
pub struct RationalQuadratic
{
    /// The weight of the large distances, a large value gives a gaussian kernel.
    pub alpha: f64,
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl RationalQuadratic
{
    /// Constructs a new Rational Quadratic Kernel.
    pub fn new(alpha: f64, ls: f64, ampl: f64) -> RationalQuadratic
    {
        RationalQuadratic { alpha, ls, ampl }
    }
}

/// Constructs the default Rational Quadratic Kernel.
///
/// The defaults are:
/// - alpha = 1
/// - ls = 1
/// - ampl = 1
impl Default for RationalQuadratic
{
    fn default() -> RationalQuadratic
    {
        RationalQuadratic { alpha: 1f64, ls: 1f64, ampl: 1f64 }
    }
}

impl RationalQuadratic
{
    /// Computes the kernel from a squared distance.
    #[inline(always)]
    fn covariance(&self, distance_squared: f64) -> f64
    {
        // The minimum avoids a division by zero, the kernel is constant if alpha is zero.
        let alpha = self.alpha.abs().max(1e-100);
        let base = distance_squared / (2. * self.ls * self.ls * alpha);
        // Equal to (1 + base)^-alpha - 1, without the rounding errors of 1 + base that a large alpha amplifies.
        self.ampl.abs() * exp_m1_negative(-alpha * base.ln_1p())
    }

    /// Computes the derivative of the kernel for each parameter from a squared distance.
    #[inline(always)]
    fn covariance_gradient(&self, distance_squared: f64) -> [f64; 3]
    {
        let alpha = self.alpha.abs();
        let base = distance_squared / (2. * self.ls * self.ls * alpha);
        let log_term = base.ln_1p();
        let (similarity, similarity_m1) = exp_and_exp_m1(-alpha * log_term);
        let kernel = self.ampl.abs() * similarity;
        [self.alpha.signum() * kernel * (base / (1. + base) - log_term),
         kernel * distance_squared / ((1. + base) * self.ls * self.ls * self.ls),
         self.ampl.signum() * similarity_m1]
    }
}

impl Kernel for RationalQuadratic
{
    fn nb_parameters(&self) -> usize
    {
        3
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.covariance(distance_squared(x, y))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        gradient.copy_from_slice(&self.covariance_gradient(distance_squared(x, y)));
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.copy_from_slice(&[0., 0., self.ampl.signum()]);
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        distances_squared(x, inputs, &[], covariances);
        covariances.iter_mut().for_each(|covariance| *covariance = self.covariance(*covariance));
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let nb_inputs = inputs.nrows();
        let mut distances = vec![0.; nb_inputs];
        distances_squared(x, inputs, &[], &mut distances);
        for (row, distance_squared) in distances.into_iter().enumerate()
        {
            for (p, gradient) in self.covariance_gradient(distance_squared).into_iter().enumerate()
            {
                gradients[p * nb_inputs + row] = gradient;
            }
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.alpha, self.ls, self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.alpha = parameters[0];
        self.ls = parameters[1];
        self.ampl = parameters[2];
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.ls = fit_bandwidth_mean(training_inputs).unwrap_or(self.ls);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Constant Kernel.
///
/// k(x,y) = A
///
/// It is meant to be combined with other kernels.
/// Multiply by it to give an amplitude to a kernel that has none, add it to model an unknown offset of the outputs.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Constant
{
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Constant
{
    /// Constructs a new Constant Kernel.
    pub fn new(ampl: f64) -> Constant
    {
        Constant { ampl }
    }
}

/// Constructs the default Constant Kernel.
///
/// The defaults are:
/// - ampl = 1
impl Default for Constant
{
    fn default() -> Constant
    {
        Constant { ampl: 1f64 }
    }
}

impl Kernel for Constant
{
    fn nb_parameters(&self) -> usize
    {
        1
    }

    fn kernel(&self, _x: &[f64], _y: &[f64]) -> f64
    {
        0.
    }

    fn gradient(&self, _x: &[f64], _y: &[f64], gradient: &mut [f64])
    {
        gradient[0] = 0.;
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient[0] = self.ampl.signum();
    }

    fn kernel_batch(&self, _x: &[f64], _inputs: &Inputs, covariances: &mut [f64])
    {
        covariances.fill(0.);
    }

    fn gradient_batch(&self, _x: &[f64], _inputs: &Inputs, gradients: &mut [f64])
    {
        gradients.fill(0.);
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.ampl = parameters[0];
    }

    fn heuristic_fit(&mut self, _training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Periodic Kernel, also called the Exp-Sine-Squared Kernel.
///
/// k(x,y) = A exp(-2 Σ sin²(π(x_i-y_i)/p) / l²)
///
/// Where A is the amplitude, l the length scale and p the period, which is shared by all the input dimensions.
///
/// Use it for functions that repeat themselves.
/// Multiply it by a [`Gaussian`] if the pattern changes slowly.
///
/// The fit only improves the period locally, start from a value that is within a few percent of the expected one.
/// If you do not know the period, try several starting values and keep the model with the best [likelihood](crate::gaussian_process::GaussianProcess::likelihood):
///
/// ```rust
/// # use friedrich::gaussian_process::GaussianProcess;
/// # use friedrich::kernel::Periodic;
/// # let inputs: Vec<_> = (0..40).map(|i| vec![0.7 * i as f64]).collect();
/// # let outputs: Vec<_> = inputs.iter().map(|x| (x[0] * std::f64::consts::TAU / 7.3).sin()).collect();
/// let train = |period: f64| {
///     GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(Periodic::new(1., period, 1.))
///                                                              .fit_kernel()
///                                                              .train()
/// };
/// let gp = [5., 6., 7., 8., 9.].map(train)
///                                .into_iter()
///                                .max_by(|a, b| a.likelihood().total_cmp(&b.likelihood()))
///                                .unwrap();
/// println!("period: {}", gp.kernel().period);
/// # assert!((gp.kernel().period - 7.3).abs() < 0.05, "{}", gp.kernel().period);
/// ```
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Periodic
{
    /// The length scale of the kernel, relative to the period.
    pub ls: f64,
    /// The distance between repetitions.
    pub period: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Periodic
{
    /// Constructs a new Periodic Kernel.
    pub fn new(ls: f64, period: f64, ampl: f64) -> Periodic
    {
        Periodic { ls, period, ampl }
    }
}

/// Constructs the default Periodic Kernel.
///
/// The defaults are:
/// - ls = 1
/// - period = 1
/// - ampl = 1
impl Default for Periodic
{
    fn default() -> Periodic
    {
        Periodic { ls: 1f64, period: 1f64, ampl: 1f64 }
    }
}

impl Kernel for Periodic
{
    fn nb_parameters(&self) -> usize
    {
        3
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        let sum: f64 =
            x.iter().zip(y).map(|(a, b)| (std::f64::consts::PI * (a - b) / self.period).sin().powi(2)).sum();
        self.ampl.abs() * exp_m1_negative(-2. * sum / self.ls.powi(2))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        let mut sum = 0.;
        let mut sum_period = 0.;
        for (a, b) in x.iter().zip(y)
        {
            let angle = std::f64::consts::PI * (a - b) / self.period;
            let (sin, cos) = angle.sin_cos();
            sum += sin * sin;
            sum_period += angle * sin * cos;
        }
        let (similarity, similarity_m1) = exp_and_exp_m1(-2. * sum / self.ls.powi(2));
        let kernel = self.ampl.abs() * similarity;
        gradient[0] = kernel * 4. * sum / self.ls.powi(3);
        gradient[1] = kernel * 4. * sum_period / (self.ls.powi(2) * self.period);
        gradient[2] = self.ampl.signum() * similarity_m1;
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.copy_from_slice(&[0., 0., self.ampl.signum()]);
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        covariances.fill(0.);
        for (column, a) in x.iter().enumerate()
        {
            for (sum, b) in covariances.iter_mut().zip(inputs.column(column))
            {
                *sum += (std::f64::consts::PI * (a - b) / self.period).sin().powi(2);
            }
        }
        for covariance in covariances
        {
            *covariance = self.ampl.abs() * exp_m1_negative(-2. * *covariance / (self.ls * self.ls));
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let nb_inputs = inputs.nrows();
        gradients.fill(0.);
        let (gradients_ls, gradients_others) = gradients.split_at_mut(nb_inputs);
        let (gradients_period, gradients_ampl) = gradients_others.split_at_mut(nb_inputs);
        for (column, a) in x.iter().enumerate()
        {
            for ((sum, sum_period), b) in
                gradients_ls.iter_mut().zip(gradients_period.iter_mut()).zip(inputs.column(column))
            {
                let angle = std::f64::consts::PI * (a - b) / self.period;
                let (sin, cos) = angle.sin_cos();
                *sum += sin * sin;
                *sum_period += angle * sin * cos;
            }
        }
        let ls_squared = self.ls * self.ls;
        for ((gradient_ls, gradient_period), gradient_ampl) in
            gradients_ls.iter_mut().zip(gradients_period).zip(gradients_ampl)
        {
            let (similarity, similarity_m1) = exp_and_exp_m1(-2. * *gradient_ls / ls_squared);
            let kernel = self.ampl.abs() * similarity;
            *gradient_ls *= 4. * kernel / (ls_squared * self.ls);
            *gradient_period *= 4. * kernel / (ls_squared * self.period);
            *gradient_ampl = self.ampl.signum() * similarity_m1;
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.ls, self.period, self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.ls = parameters[0];
        self.period = parameters[1];
        self.ampl = parameters[2];
    }

    fn heuristic_fit(&mut self, _training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Gaussian Kernel with one length scale per input dimension.
///
/// k(x,y) = A exp(-r² / 2)
///
/// Where A is the amplitude, l_i the length scale of the input dimension i, and r² = Σ (x_i-y_i)²/l_i².
///
/// Use it when the input dimensions have different units or do not have the same importance.
/// The fit gives a large length scale to the dimensions that have little influence on the output.
///
/// There is one length scale per input dimension (this is known as Automatic Relevance Determination).
/// They are set when the kernel is fitted by the builder, otherwise give one value per dimension.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct GaussianArd
{
    /// The length scale of each input dimension, a missing value is equivalent to one.
    pub ls: Vec<f64>,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl GaussianArd
{
    /// Constructs a new Gaussian Kernel with one length scale per dimension.
    pub fn new(ls: Vec<f64>, ampl: f64) -> GaussianArd
    {
        GaussianArd { ls, ampl }
    }
}

/// Constructs the default Gaussian Kernel with one length scale per dimension.
///
/// The defaults are:
/// - ls = 1 for all dimensions
/// - ampl = 1
impl Default for GaussianArd
{
    fn default() -> GaussianArd
    {
        GaussianArd { ls: vec![], ampl: 1f64 }
    }
}

impl GaussianArd
{
    /// Computes the similarity of two inputs minus one, from their scaled squared distance.
    #[inline(always)]
    fn similarity_m1(distance_squared: f64) -> f64
    {
        exp_m1_negative(-distance_squared / 2.)
    }

    /// Computes the similarity minus one and `-2` times its derivative for the scaled squared distance.
    #[inline(always)]
    fn similarity_gradient(distance_squared: f64) -> (f64, f64)
    {
        let (similarity, similarity_m1) = exp_and_exp_m1(-distance_squared / 2.);
        (similarity_m1, similarity)
    }
}

impl Kernel for GaussianArd
{
    fn nb_parameters(&self) -> usize
    {
        self.ls.len() + 1
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        check_length_scales(x, &self.ls);
        self.ampl.abs() * Self::similarity_m1(scaled_distance_squared(x, y, &self.ls))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        check_length_scales(x, &self.ls);
        let (similarity_m1, factor) = Self::similarity_gradient(scaled_distance_squared(x, y, &self.ls));
        // d(r²)/d(l_i) = -2 (x_i-y_i)² / l_i³
        for (((g, l), a), b) in gradient.iter_mut().zip(&self.ls).zip(x).zip(y)
        {
            *g = self.ampl.abs() * factor * (a - b) * (a - b) / l.powi(3);
        }
        gradient[self.ls.len()] = self.ampl.signum() * similarity_m1;
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.fill(0.);
        gradient[self.ls.len()] = self.ampl.signum();
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        check_length_scales(x, &self.ls);
        distances_squared(x, inputs, &self.ls, covariances);
        for covariance in covariances
        {
            *covariance = self.ampl.abs() * Self::similarity_m1(*covariance);
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        check_length_scales(x, &self.ls);
        let (gradients_ls, gradients_ampl) = gradients.split_at_mut(self.ls.len() * inputs.nrows());
        let mut factors = vec![0.; inputs.nrows()];
        distances_squared(x, inputs, &self.ls, &mut factors);
        for (factor, gradient_ampl) in factors.iter_mut().zip(gradients_ampl)
        {
            let (similarity_m1, similarity_factor) = Self::similarity_gradient(*factor);
            *factor = self.ampl.abs() * similarity_factor;
            *gradient_ampl = self.ampl.signum() * similarity_m1;
        }
        let nb_inputs = inputs.nrows().max(1);
        for (column, gradients) in gradients_ls.chunks_exact_mut(nb_inputs).enumerate()
        {
            let (a, cube) = (x[column], self.ls[column].powi(3));
            for ((gradient, factor), b) in gradients.iter_mut().zip(&factors).zip(inputs.column(column))
            {
                *gradient = factor * (a - b) * (a - b) / cube;
            }
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        self.ls.iter().copied().chain([self.ampl]).collect()
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        let (ampl, ls) = parameters.split_last().expect("There should be at least one parameter.");
        self.ls.copy_from_slice(ls);
        self.ampl = *ampl;
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.ls = fit_bandwidth_per_dimension(training_inputs);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Matérn2 Kernel with one length scale per input dimension.
///
/// k(x,y) = A (1 + sqrt(5)r + 5r²/3) exp(-sqrt(5)r)
///
/// Where A is the amplitude, l_i the length scale of the input dimension i, and r² = Σ (x_i-y_i)²/l_i².
///
/// Use it when the input dimensions have different units or do not have the same importance.
/// The fit gives a large length scale to the dimensions that have little influence on the output.
///
/// There is one length scale per input dimension (this is known as Automatic Relevance Determination).
/// They are set when the kernel is fitted by the builder, otherwise give one value per dimension.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Matern2Ard
{
    /// The length scale of each input dimension, a missing value is equivalent to one.
    pub ls: Vec<f64>,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Matern2Ard
{
    /// Constructs a new Matérn2 Kernel with one length scale per dimension.
    pub fn new(ls: Vec<f64>, ampl: f64) -> Matern2Ard
    {
        Matern2Ard { ls, ampl }
    }
}

/// Constructs the default Matérn2 Kernel with one length scale per dimension.
///
/// The defaults are:
/// - ls = 1 for all dimensions
/// - ampl = 1
impl Default for Matern2Ard
{
    fn default() -> Matern2Ard
    {
        Matern2Ard { ls: vec![], ampl: 1f64 }
    }
}

impl Matern2Ard
{
    /// Computes the similarity of two inputs minus one, from their scaled squared distance.
    #[inline(always)]
    fn similarity_m1(distance_squared: f64) -> f64
    {
        matern2_m1(limit_scaled_distance((5. * distance_squared).sqrt()))
    }

    /// Computes the similarity minus one and `-2` times its derivative for the scaled squared distance.
    #[inline(always)]
    fn similarity_gradient(distance_squared: f64) -> (f64, f64)
    {
        let x = limit_scaled_distance((5. * distance_squared).sqrt());
        (matern2_m1(x), 5. / 3. * (1. + x) * exp_and_exp_m1(-x).0)
    }
}

impl Kernel for Matern2Ard
{
    fn nb_parameters(&self) -> usize
    {
        self.ls.len() + 1
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        check_length_scales(x, &self.ls);
        self.ampl.abs() * Self::similarity_m1(scaled_distance_squared(x, y, &self.ls))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        check_length_scales(x, &self.ls);
        let (similarity_m1, factor) = Self::similarity_gradient(scaled_distance_squared(x, y, &self.ls));
        // d(r²)/d(l_i) = -2 (x_i-y_i)² / l_i³
        for (((g, l), a), b) in gradient.iter_mut().zip(&self.ls).zip(x).zip(y)
        {
            *g = self.ampl.abs() * factor * (a - b) * (a - b) / l.powi(3);
        }
        gradient[self.ls.len()] = self.ampl.signum() * similarity_m1;
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.fill(0.);
        gradient[self.ls.len()] = self.ampl.signum();
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        check_length_scales(x, &self.ls);
        distances_squared(x, inputs, &self.ls, covariances);
        for covariance in covariances
        {
            *covariance = self.ampl.abs() * Self::similarity_m1(*covariance);
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        check_length_scales(x, &self.ls);
        let (gradients_ls, gradients_ampl) = gradients.split_at_mut(self.ls.len() * inputs.nrows());
        let mut factors = vec![0.; inputs.nrows()];
        distances_squared(x, inputs, &self.ls, &mut factors);
        for (factor, gradient_ampl) in factors.iter_mut().zip(gradients_ampl)
        {
            let (similarity_m1, similarity_factor) = Self::similarity_gradient(*factor);
            *factor = self.ampl.abs() * similarity_factor;
            *gradient_ampl = self.ampl.signum() * similarity_m1;
        }
        let nb_inputs = inputs.nrows().max(1);
        for (column, gradients) in gradients_ls.chunks_exact_mut(nb_inputs).enumerate()
        {
            let (a, cube) = (x[column], self.ls[column].powi(3));
            for ((gradient, factor), b) in gradients.iter_mut().zip(&factors).zip(inputs.column(column))
            {
                *gradient = factor * (a - b) * (a - b) / cube;
            }
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        self.ls.iter().copied().chain([self.ampl]).collect()
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        let (ampl, ls) = parameters.split_last().expect("There should be at least one parameter.");
        self.ls.copy_from_slice(ls);
        self.ampl = *ampl;
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.ls = fit_bandwidth_per_dimension(training_inputs);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Neural Network Kernel, also called the Arcsine Kernel.
///
/// k(x,y) = A 2/π asin(2(b + wx^Ty) / sqrt((1 + 2(b + wx^Tx))(1 + 2(b + wy^Ty))))
///
/// Where A is the amplitude, b the variance of the bias and w the variance of the weights.
///
/// It is the limit of a neural network with one hidden layer when its number of neurons goes to infinity.
/// Use it for functions with sudden changes near the origin that become flat away from it, such as steps.
/// Center the inputs, as it is not invariant by translation.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct NeuralNetwork
{
    /// The variance of the bias.
    pub bias: f64,
    /// The variance of the weights.
    pub weight: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl NeuralNetwork
{
    /// Constructs a new Neural Network Kernel.
    pub fn new(bias: f64, weight: f64, ampl: f64) -> NeuralNetwork
    {
        NeuralNetwork { bias, weight, ampl }
    }
}

/// Constructs the default Neural Network Kernel.
///
/// The defaults are:
/// - bias = 1
/// - weight = 1
/// - ampl = 1
impl Default for NeuralNetwork
{
    fn default() -> NeuralNetwork
    {
        NeuralNetwork { bias: 1f64, weight: 1f64, ampl: 1f64 }
    }
}

impl NeuralNetwork
{
    /// Computes the kernel without its constant and its amplitude, from the dot products of the inputs.
    #[inline(always)]
    fn similarity(&self, xy: f64, xx: f64, yy: f64) -> f64
    {
        // The constant is the value of the kernel when the inputs are zero.
        // formula: asin(sine) - asin(sine0), where sine0 = 2 * bias / (1 + 2 * bias)
        let bias = 2. * self.bias.abs();
        let weight = 2. * self.weight.abs() / (1. + bias);
        let (xy, xx, yy) = (weight * xy, weight * xx, weight * yy);
        let sine0 = bias / (1. + bias);
        let cosine0 = (1. + 2. * bias).sqrt() / (1. + bias);
        // The square root of the product could be infinite.
        let norm = (1. + xx).sqrt() * (1. + yy).sqrt();
        let norm_m1 = if norm > 2. { norm - 1. } else { (xx + yy + xx * yy) / (1. + norm) };
        // Rounding errors can give a sine that is slightly above one.
        let sine = ((sine0 + xy) / norm).clamp(-1., 1.);
        // formula: cosine² = 1 - sine², without its rounding errors when the sine is close to one
        let cosine_squared = cosine0 * cosine0 + xx + yy + xx * yy - xy * (2. * sine0 + xy);
        let cosine = if cosine_squared.is_finite()
        {
            cosine_squared.max(0.).sqrt() / norm
        }
        else
        {
            (1. - sine * sine).sqrt()
        };
        // Equal to sine - sine0.
        let difference = (xy - sine0 * norm_m1) / norm;
        // formula: angle - angle0 = atan(sin(angle - angle0) / cos(angle - angle0))
        let difference_sine = difference * (cosine0 + sine0 * (sine + sine0) / (cosine + cosine0));
        let difference_cosine = cosine * cosine0 + sine * sine0;
        // The arcsine is faster, but it is not precise when the sine is close to one.
        let angle = if difference_sine.abs() < 0.7 && difference_cosine > 0.
        {
            difference_sine.asin()
        }
        else
        {
            difference_sine.atan2(difference_cosine)
        };
        std::f64::consts::FRAC_2_PI * angle
    }

    /// Computes the derivative of the kernel for each parameter, without its constant, from the dot products of the inputs.
    fn covariance_gradient(&self, xy: f64, xx: f64, yy: f64) -> [f64; 3]
    {
        let factor = self.ampl.abs() * std::f64::consts::FRAC_2_PI;
        let (bias, weight) = (2. * self.bias.abs(), 2. * self.weight.abs());
        let (wxy, wxx, wyy) = (weight * xy, weight * xx, weight * yy);
        let d = 1. + bias;
        let (d1, d2) = (d + wxx, d + wyy);
        // formula: derivative of asin(product / sqrt(d1 * d2)) = numerator / (v * w), where
        // v = d1 * d2, w = sqrt(d1 * d2 - product²), numerator = 2 * d1 * d2 - product * (d1 + d2) for the bias
        let product = bias + wxy;
        let v = d1 * d2;
        let v_difference = d * (wxx + wyy) + wxx * wyy;
        let w_squared_difference = v_difference - wxy * (2. * bias + wxy);
        let w = (1. + 2. * bias + w_squared_difference).max(f64::EPSILON * v).sqrt();
        let grad_weight = factor * (2. * xy - product * (xx / d1 + yy / d2)) / w;

        // The derivative for the bias minus its value when the inputs are zero, which is numerator0 / (v0 * w0).
        let (numerator0, v0, w0) = (2. * d, d * d, (1. + 2. * bias).sqrt());
        let numerator_difference = 2. * v_difference - bias * (wxx + wyy) - wxy * (2. * d + wxx + wyy);
        let w_difference = w_squared_difference / (w + w0);
        let grad_bias = factor
                        * (numerator_difference / (v * w)
                           - numerator0 / v0 / w0 * (v_difference / v + v0 / v * w_difference / w));
        [self.bias.signum() * grad_bias,
         self.weight.signum() * grad_weight,
         self.ampl.signum() * self.similarity(xy, xx, yy)]
    }
}

impl Kernel for NeuralNetwork
{
    fn nb_parameters(&self) -> usize
    {
        3
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.ampl.abs() * self.similarity(dot(x, y), dot(x, x), dot(y, y))
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        gradient.copy_from_slice(&self.covariance_gradient(dot(x, y), dot(x, x), dot(y, y)));
    }

    fn constant(&self) -> f64
    {
        let bias = 2. * self.bias.abs();
        self.ampl.abs() * std::f64::consts::FRAC_2_PI * (bias / (1. + bias)).asin()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        let bias = 2. * self.bias.abs();
        gradient[0] = self.bias.signum() * self.ampl.abs() * std::f64::consts::FRAC_2_PI * 2.
                      / ((1. + bias) * (1. + 2. * bias).sqrt());
        gradient[1] = 0.;
        gradient[2] = self.ampl.signum() * std::f64::consts::FRAC_2_PI * (bias / (1. + bias)).asin();
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        let xx = dot(x, x);
        dots(x, inputs, covariances);
        for (covariance, yy) in covariances.iter_mut().zip(squared_norms(inputs))
        {
            *covariance = self.ampl.abs() * self.similarity(*covariance, xx, yy);
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let nb_inputs = inputs.nrows();
        let xx = dot(x, x);
        let mut products = vec![0.; nb_inputs];
        dots(x, inputs, &mut products);
        for (row, (xy, yy)) in products.into_iter().zip(squared_norms(inputs)).enumerate()
        {
            for (p, gradient) in self.covariance_gradient(xy, xx, yy).into_iter().enumerate()
            {
                gradients[p * nb_inputs + row] = gradient;
            }
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.bias, self.weight, self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.bias = parameters[0];
        self.weight = parameters[1];
        self.ampl = parameters[2];
    }

    fn heuristic_fit(&mut self, training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        // Large variances let the kernel start with sudden changes.
        self.bias = 10.;
        self.weight = fit_input_square(training_inputs).map_or(self.weight, |square| 10. / square);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Hamming Kernel.
///
/// k(x,y) = A exp(-n / l)
///
/// Where A is the amplitude, l the length scale and n the number of input dimensions that are different.
///
/// Use it for categories, such as colors, that are encoded as numbers whose order has no meaning.
/// Combine it with [`OnColumns`] if only some of the inputs are categories.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Hamming
{
    /// The length scale of the kernel.
    pub ls: f64,
    /// The amplitude of the kernel.
    pub ampl: f64
}

impl Hamming
{
    /// Constructs a new Hamming Kernel.
    pub fn new(ls: f64, ampl: f64) -> Hamming
    {
        Hamming { ls, ampl }
    }
}

/// Constructs the default Hamming Kernel.
///
/// The defaults are:
/// - ls = 1
/// - ampl = 1
impl Default for Hamming
{
    fn default() -> Hamming
    {
        Hamming { ls: 1f64, ampl: 1f64 }
    }
}

/// Counts the dimensions that are different between an input and several others.
fn count_differences(x: &[f64], inputs: &Inputs, counts: &mut [f64])
{
    counts.fill(0.);
    for (column, a) in x.iter().enumerate()
    {
        for (count, b) in counts.iter_mut().zip(inputs.column(column))
        {
            *count += if a == b { 0. } else { 1. };
        }
    }
}

/// Counts the dimensions that are different.
fn nb_differences(x: &[f64], y: &[f64]) -> f64
{
    x.iter().zip(y).filter(|(a, b)| a != b).count() as f64
}

impl Kernel for Hamming
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.ampl.abs() * exp_m1_negative(-nb_differences(x, y) / self.ls.abs())
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        let nb_differences = nb_differences(x, y);
        let (similarity, similarity_m1) = exp_and_exp_m1(-nb_differences / self.ls.abs());
        gradient[0] = self.ls.signum() * self.ampl.abs() * similarity * nb_differences / self.ls.powi(2);
        gradient[1] = self.ampl.signum() * similarity_m1;
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self, gradient: &mut [f64])
    {
        gradient.copy_from_slice(&[0., self.ampl.signum()]);
    }

    fn kernel_batch(&self, x: &[f64], inputs: &Inputs, covariances: &mut [f64])
    {
        count_differences(x, inputs, covariances);
        for covariance in covariances
        {
            *covariance = self.ampl.abs() * exp_m1_negative(-*covariance / self.ls.abs());
        }
    }

    fn gradient_batch(&self, x: &[f64], inputs: &Inputs, gradients: &mut [f64])
    {
        let (gradients_ls, gradients_ampl) = gradients.split_at_mut(inputs.nrows());
        count_differences(x, inputs, gradients_ls);
        let factor = self.ls.signum() * self.ampl.abs() / (self.ls * self.ls);
        for (gradient_ls, gradient_ampl) in gradients_ls.iter_mut().zip(gradients_ampl)
        {
            let (similarity, similarity_m1) = exp_and_exp_m1(-*gradient_ls / self.ls.abs());
            *gradient_ls *= factor * similarity;
            *gradient_ampl = self.ampl.signum() * similarity_m1;
        }
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.ampl *= scale;
        true
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.ls, self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.ls = parameters[0];
        self.ampl = parameters[1];
    }

    fn heuristic_fit(&mut self, _training_inputs: &DMatrix<f64>, training_outputs: &DVector<f64>)
    {
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

#[cfg(test)]
mod tests
{
    use super::*;

    /// Computes the covariance between two inputs.
    fn covariance<K: Kernel>(kernel: &K, x: &[f64], y: &[f64]) -> f64
    {
        kernel.constant() + kernel.kernel(x, y)
    }

    /// Computes the gradient of the covariance between two inputs.
    fn covariance_gradient<K: Kernel>(kernel: &K, x: &[f64], y: &[f64]) -> Vec<f64>
    {
        let nb_parameters = kernel.nb_parameters();
        let (mut gradient, mut constant_gradient) =
            (vec![f64::NAN; nb_parameters], vec![f64::NAN; nb_parameters]);
        kernel.gradient(x, y, &mut gradient);
        kernel.constant_gradient(&mut constant_gradient);
        gradient.iter().zip(constant_gradient).map(|(g, c)| g + c).collect()
    }

    /// Compares the gradient of a kernel with central differences.
    fn check_gradient<K: Kernel>(name: &str, mut kernel: K)
    {
        let step = 1e-5;
        let parameters = kernel.get_parameters();
        assert_eq!(parameters.len(), kernel.nb_parameters(), "{name}: wrong number of parameters");

        // The dot products stay positive to keep the polynomial kernel defined.
        let x1 = vec![0.5, 1.0];
        for offset in [0.0, 0.5, 1.0, 2.0]
        {
            let x2 = vec![0.5 + offset, 1.0];
            let gradient = covariance_gradient(&kernel, &x1, &x2);
            assert_eq!(gradient.len(), parameters.len(), "{name}: wrong gradient size");

            for (p, &grad) in gradient.iter().enumerate()
            {
                let mut shifted = parameters.clone();
                shifted[p] = parameters[p] + step;
                kernel.set_parameters(&shifted);
                let above = covariance(&kernel, &x1, &x2);
                shifted[p] = parameters[p] - step;
                kernel.set_parameters(&shifted);
                let below = covariance(&kernel, &x1, &x2);
                kernel.set_parameters(&parameters);

                let expected = (above - below) / (2. * step);
                assert!((grad - expected).abs() < 1e-6,
                        "{name}: parameter {p} at distance {offset}: gradient {grad}, expected {expected}");
            }
        }
    }

    #[test]
    fn linear_gradient()
    {
        check_gradient("Linear", Linear::new(0.7));
        check_gradient("Linear", Linear::new(-0.7));
    }

    #[test]
    fn polynomial_gradient()
    {
        check_gradient("Polynomial", Polynomial::new(0.8, 0.6, 1.7));
        check_gradient("Polynomial", Polynomial::new(-0.8, -0.6, 1.7));
    }

    #[test]
    fn polynomial_gradient_is_finite_at_zero()
    {
        let zero = vec![0.0];
        assert_eq!(covariance_gradient(&Polynomial::new(1.0, 0.0, 1.0), &zero, &zero), vec![0.0, 1.0]);
    }

    // The users can set a negative length scale or amplitude.
    #[test]
    fn squared_exp_gradient()
    {
        check_gradient("SquaredExp", SquaredExp::new(1.3, 0.7));
        check_gradient("SquaredExp", SquaredExp::new(-1.3, -0.7));
    }

    #[test]
    fn exponential_gradient()
    {
        check_gradient("Exponential", Exponential::new(1.3, 0.7));
        check_gradient("Exponential", Exponential::new(-1.3, -0.7));
    }

    #[test]
    fn matern1_gradient()
    {
        check_gradient("Matern1", Matern1::new(1.3, 0.7));
        check_gradient("Matern1", Matern1::new(-1.3, -0.7));
    }

    #[test]
    fn matern2_gradient()
    {
        check_gradient("Matern2", Matern2::new(1.3, 0.7));
        check_gradient("Matern2", Matern2::new(-1.3, -0.7));
    }

    #[test]
    fn hyper_tan_gradient()
    {
        check_gradient("HyperTan", HyperTan::new(0.4, 0.3));
    }

    #[test]
    fn inverse_multiquadric_gradient()
    {
        check_gradient("InverseMultiquadric", InverseMultiquadric::new(1.3, 0.7));
        check_gradient("InverseMultiquadric", InverseMultiquadric::new(-1.3, -0.7));
    }

    #[test]
    fn rational_quadratic_gradient()
    {
        check_gradient("RationalQuadratic", RationalQuadratic::new(1.4, 0.7, 0.8));
        check_gradient("RationalQuadratic", RationalQuadratic::new(-1.4, -0.7, -0.8));
        check_gradient("RationalQuadratic", RationalQuadratic::new(2000.0, 0.7, 0.8));
    }

    #[test]
    fn combined_kernels_gradient()
    {
        let k1 = KernelArith(SquaredExp::new(1.3, 0.7));
        let k2 = KernelArith(Matern2::new(0.9, 1.2));
        check_gradient("KernelSum", k1 + k2);
        check_gradient("KernelProd", k1 * k2);
    }

    #[test]
    fn new_kernels_gradient()
    {
        for sign in [1.0, -1.0]
        {
            check_gradient("Constant", Constant::new(sign * 0.7));
            check_gradient("Periodic", Periodic::new(sign * 1.3, sign * 1.7, sign * 0.7));
            check_gradient("GaussianArd", GaussianArd::new(vec![sign * 1.3, 0.4], sign * 0.7));
            check_gradient("Matern2Ard", Matern2Ard::new(vec![sign * 1.3, 0.4], sign * 0.7));
            check_gradient("Hamming", Hamming::new(sign * 1.3, sign * 0.7));
            check_gradient("OnColumns", OnColumns::new(vec![0], Periodic::new(sign * 1.3, 1.7, 0.7)));
            check_gradient("NeuralNetwork", NeuralNetwork::new(sign * 0.6, sign * 1.3, sign * 0.7));
        }
    }

    #[test]
    fn ard_kernels_match_the_kernels_with_a_single_length_scale()
    {
        let x1 = vec![0.5, 1.0];
        let x2 = vec![1.5, -0.3];
        let gaussian = covariance(&Gaussian::new(1.3, 0.7), &x1, &x2);
        assert!((covariance(&GaussianArd::new(vec![1.3, 1.3], 0.7), &x1, &x2) - gaussian).abs() < 1e-12);
        let matern = covariance(&Matern2::new(1.3, 0.7), &x1, &x2);
        assert!((covariance(&Matern2Ard::new(vec![1.3, 1.3], 0.7), &x1, &x2) - matern).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "more length scales")]
    fn ard_kernels_reject_extra_length_scales()
    {
        let x = vec![0.5];
        covariance_gradient(&GaussianArd::new(vec![1.0, 2.0], 1.0), &x, &x);
    }

    #[test]
    fn inverse_multiquadric_is_a_rational_quadratic()
    {
        let x1 = vec![0.5, 1.0];
        let x2 = vec![1.5, -0.3];
        let expected = covariance(&RationalQuadratic::new(0.5, 1.3, 0.7), &x1, &x2);
        assert!((covariance(&InverseMultiquadric::new(1.3, 0.7), &x1, &x2) - expected).abs() < 1e-12);
    }

    #[test]
    fn rational_quadratic_accepts_extreme_alphas()
    {
        let x1 = vec![0.5, 1.0];
        let x2 = vec![1.5, -0.3];
        let expected = covariance(&SquaredExp::new(1.3, 0.7), &x1, &x2);
        assert!((covariance(&RationalQuadratic::new(1e12, 1.3, 0.7), &x1, &x2) - expected).abs() < 1e-10);
        for x in [&x1, &x2]
        {
            assert!((covariance(&RationalQuadratic::new(0., 1.3, 0.7), &x1, x) - 0.7).abs() < 1e-12);
        }
    }

    fn check_large_distances<K: Kernel>(name: &str, kernel: K)
    {
        for distance in [1e80, 1e160, 1e300]
        {
            let x1 = vec![0.0, 0.0];
            let x2 = vec![distance, 0.0];
            let value = covariance(&kernel, &x1, &x2);
            assert!((0.0..1e-3).contains(&value), "{name}: {value} at distance {distance}");
            let gradient = covariance_gradient(&kernel, &x1, &x2);
            assert!(gradient.iter().all(|g| g.is_finite()),
                    "{name}: gradient {gradient:?} at distance {distance}");
        }
    }

    #[test]
    fn kernels_support_large_distances()
    {
        check_large_distances("SquaredExp", SquaredExp::new(1.3, 0.7));
        check_large_distances("Exponential", Exponential::new(1.3, 0.7));
        check_large_distances("Matern1", Matern1::new(1.3, 0.7));
        check_large_distances("Matern2", Matern2::new(1.3, 0.7));
        check_large_distances("InverseMultiquadric", InverseMultiquadric::new(1.3, 0.7));
        check_large_distances("RationalQuadratic", RationalQuadratic::new(1.4, 0.7, 0.8));
        check_large_distances("GaussianArd", GaussianArd::new(vec![1.3, 0.4], 0.7));
        check_large_distances("Matern2Ard", Matern2Ard::new(vec![1.3, 0.4], 0.7));
    }

    #[test]
    fn neural_network_supports_large_weights()
    {
        let kernel = NeuralNetwork::new(0.15501991773399001, 823701562465083.0, 0.7);
        let x1 = vec![3.56051165117107];
        let x2 = vec![3.560511654731582];
        assert!((covariance(&kernel, &x1, &x2) - 0.7).abs() < 1e-6);
        assert!(covariance_gradient(&kernel, &x1, &x2).iter().all(|g| g.is_finite()));
    }

    /// A covariance matrix cannot have a negative eigenvalue.
    fn check_covariance<K: Kernel>(name: &str, kernel: K)
    {
        let inputs = DMatrix::from_fn(25, 2, |i, j| ((i * (7 + 6 * j)) % 25) as f64 / 5. - 2.4);
        let categories = DMatrix::from_fn(25, 2, |i, j| ((i / (1 + 3 * j)) % 3) as f64);
        let all_inputs =
            DMatrix::from_fn(25, 4, |i, j| if j < 2 { inputs[(i, j)] } else { categories[(i, j - 2)] });
        let inputs = if name == "Hamming" { all_inputs } else { inputs };
        let rows = EMatrix::new(inputs);
        let row = |i: usize| rows.as_inputs().row(i);
        let covariance = DMatrix::from_fn(25, 25, |i, j| covariance(&kernel, row(i), row(j)));
        let eigenvalues = covariance.symmetric_eigenvalues();
        assert!(eigenvalues.min() > -1e-10 * eigenvalues.max(), "{name}: eigenvalue {}", eigenvalues.min());
    }

    #[test]
    fn kernels_are_valid_covariances()
    {
        // The users can set negative parameters.
        for sign in [1.0, -1.0]
        {
            check_covariance("Linear", Linear::new(sign * 0.7));
            check_covariance("Polynomial", Polynomial::new(sign * 0.8, sign * 0.6, 3.0));
            check_covariance("SquaredExp", SquaredExp::new(sign * 1.3, sign * 0.7));
            check_covariance("Exponential", Exponential::new(sign * 1.3, sign * 0.7));
            check_covariance("Matern1", Matern1::new(sign * 1.3, sign * 0.7));
            check_covariance("Matern2", Matern2::new(sign * 1.3, sign * 0.7));
            check_covariance("InverseMultiquadric", InverseMultiquadric::new(sign * 1.3, sign * 0.7));
            check_covariance("RationalQuadratic", RationalQuadratic::new(sign * 1.4, sign * 0.7, sign * 0.8));
            check_covariance("Constant", Constant::new(sign * 0.7));
            check_covariance("Periodic", Periodic::new(sign * 1.3, sign * 1.7, sign * 0.7));
            check_covariance("GaussianArd", GaussianArd::new(vec![sign * 1.3, sign * 0.4], sign * 0.7));
            check_covariance("Matern2Ard", Matern2Ard::new(vec![sign * 1.3, sign * 0.4], sign * 0.7));
            check_covariance("Hamming", OnColumns::new(vec![2, 3], Hamming::new(sign * 1.3, sign * 0.7)));
            check_covariance("OnColumns", OnColumns::new(vec![1], Matern2::new(sign * 1.3, sign * 0.7)));
            check_covariance("NeuralNetwork", NeuralNetwork::new(sign * 0.6, sign * 1.3, sign * 0.7));
        }
    }

    #[test]
    fn on_columns_only_uses_the_given_columns()
    {
        let x1: Vec<_> = (0..12).map(|j| j as f64 * 0.1).collect();
        let x2: Vec<_> = (0..12).map(|j| (j * j) as f64 * 0.02).collect();
        // With and without an allocation.
        for columns in [vec![3, 1], (1..11).collect::<Vec<_>>()]
        {
            let select = |x: &[f64]| columns.iter().map(|&j| x[j]).collect::<Vec<_>>();
            let kernel = GaussianArd::new((0..columns.len()).map(|i| 1. + i as f64).collect(), 0.7);
            let on_columns = OnColumns::new(columns.clone(), kernel.clone());
            let (y1, y2) = (select(&x1), select(&x2));
            assert_eq!(on_columns.kernel(&x1, &x2), kernel.kernel(&y1, &y2));
            assert_eq!(covariance_gradient(&on_columns, &x1, &x2), covariance_gradient(&kernel, &y1, &y2));
        }
        let kernel = Gaussian::new(1.3, 0.7);
        assert_eq!(OnColumns::new(vec![], kernel).kernel(&x1, &x2), kernel.kernel(&x1, &x2));
    }

    /// The batched functions must give the same results as the other ones.
    fn check_batch<K: Kernel>(name: &str, kernel: K)
    {
        let data = DMatrix::from_fn(9, 2, |i, j| ((i * (7 + 6 * j)) % 9) as f64 / 3. - 1.3);
        let rows = EMatrix::new(data);
        let nb_parameters = kernel.nb_parameters();
        // Also tests a part of the inputs, and no inputs.
        for start in [0, 4, 9]
        {
            let inputs = rows.as_inputs().skip(start);
            let nb_inputs = inputs.nrows();
            let x = rows.as_inputs().row(2);
            let mut covariances = vec![f64::NAN; nb_inputs];
            kernel.kernel_batch(x, &inputs, &mut covariances);
            let mut gradients = vec![f64::NAN; nb_inputs * nb_parameters];
            kernel.gradient_batch(x, &inputs, &mut gradients);
            for i in 0..nb_inputs
            {
                let expected = kernel.kernel(x, inputs.row(i));
                assert!((covariances[i] - expected).abs() <= 1e-14 * expected.abs(), "{name}: row {i}");
                let mut gradient = vec![f64::NAN; nb_parameters];
                kernel.gradient(x, inputs.row(i), &mut gradient);
                for (p, expected) in gradient.into_iter().enumerate()
                {
                    let difference = (gradients[p * nb_inputs + i] - expected).abs();
                    assert!(difference <= 1e-14 * expected.abs(), "{name}: row {i}, parameter {p}");
                }
            }
        }
    }

    #[test]
    fn batches_match_single_computations()
    {
        check_batch("Linear", Linear::new(0.7));
        for d in [0., 1., 2., 3., 4., 5.]
        {
            check_batch("Polynomial", Polynomial::new(-0.8, 0.6, d));
        }
        check_batch("Polynomial", Polynomial::new(0.3, 6., 1.7));
        check_batch("HyperTan", HyperTan::new(-0.4, 0.3));
        check_batch("RationalQuadratic", RationalQuadratic::new(1.4, -1.3, 0.7));
        check_batch("Constant", Constant::new(-0.7));
        check_batch("Periodic", Periodic::new(-1.3, 1.7, 0.7));
        check_batch("NeuralNetwork", NeuralNetwork::new(0.6, -1.3, 0.7));
        check_batch("Hamming", Hamming::new(-1.3, 0.7));
        check_batch("SquaredExp", SquaredExp::new(1.3, -0.7));
        check_batch("Exponential", Exponential::new(1.3, 0.7));
        check_batch("Matern1", Matern1::new(-1.3, 0.7));
        check_batch("Matern2", Matern2::new(1.3, 0.7));
        check_batch("InverseMultiquadric", InverseMultiquadric::new(1.3, 0.7));
        check_batch("GaussianArd", GaussianArd::new(vec![1.3, -0.4], 0.7));
        check_batch("GaussianArd", GaussianArd::new(vec![1.3], 0.7));
        check_batch("GaussianArd", GaussianArd::new(vec![], 0.7));
        check_batch("Matern2Ard", Matern2Ard::new(vec![1.3, -0.4], 0.7));
        check_batch("OnColumns", OnColumns::new(vec![1], Matern2::new(1.3, 0.7)));
        check_batch("OnColumns", OnColumns::new(vec![], Periodic::new(1.3, 1.7, 0.7)));
        let (k1, k2) = (KernelArith(GaussianArd::new(vec![1.3, 0.4], 0.7)), KernelArith(Linear::new(0.5)));
        check_batch("KernelSum", k1.clone() + k2);
        check_batch("KernelProd", k1.clone() * k2);
        check_batch("KernelProd", KernelArith(k1 * k2) * KernelArith(Polynomial::new(0.8, 0.6, 2.)));
    }

    #[test]
    fn exponential_is_as_precise_as_the_standard_library()
    {
        let check = |x: f64| {
            let (exp, exp_m1) = exp_and_exp_m1(x);
            assert!((exp - x.exp()).abs() <= 5e-16 * x.exp(), "exp({x:e}): {exp:e}");
            assert!((exp_m1 - x.exp_m1()).abs() <= 5e-16 * x.exp_m1().abs(), "exp_m1({x:e}): {exp_m1:e}");
            assert!((-1.0..=0.).contains(&exp_m1), "exp_m1({x:e}): {exp_m1:e}");
        };
        for x in [0., -0., -5e-324, -1e-310, -f64::MIN_POSITIVE, -1e-100, -700.]
        {
            check(x);
        }
        for i in 0..20000
        {
            // From -1e-18 to -700.
            check(-(10f64.powf(-18. + 20.845 * i as f64 / 20000.)));
        }
        // The decomposition of x changes at these values.
        for k in 0..1009
        {
            let limit = -(k as f64 + 0.5) * std::f64::consts::LN_2;
            for x in [limit.next_down(), limit, limit.next_up()]
            {
                check(x);
            }
        }
        for x in [-701., -1e300, f64::NEG_INFINITY]
        {
            assert!(exp_and_exp_m1(x).0 < 1e-300 && exp_m1_negative(x) == -1., "{x:e}");
        }
        assert!(exp_m1_negative(f64::NAN).is_nan());
    }

    #[test]
    fn matern_similarities_are_precise()
    {
        // Computed with 60 digits.
        for (x, matern1, matern2) in [(1e-08, -4.999999966666667e-17, -1.6666666666666667e-17),
                                      (0.001, -4.996667916333403e-07, -1.6666662502221527e-07),
                                      (0.1, -0.00467884016044447, -0.0016627154336579378),
                                      (0.3, -0.03693631311376677, -0.014711766493315237),
                                      (0.499, -0.08990089688555433, -0.03950828252607022),
                                      (0.5, -0.09020401043104986, -0.03965978878833041),
                                      (0.51, -0.09325167599347843, -0.04118870931045497),
                                      (0.8, -0.19120786458900116, -0.09535101891066054),
                                      (2.0, -0.5939941502901619, -0.4135471059746783),
                                      (10.0, -0.9995006007726127, -0.9979872697805299),
                                      (40.0, -0.9999999999999998, -0.9999999999999976),
                                      (600.0, -1.0, -1.0)]
        {
            assert!((matern1_m1(x) / matern1 - 1.).abs() < 1e-14, "Matern1 at {x}: {:e}", matern1_m1(x));
            assert!((matern2_m1(x) / matern2 - 1.).abs() < 1e-14, "Matern2 at {x}: {:e}", matern2_m1(x));
        }
    }

    #[test]
    fn small_differences_with_the_constant_are_precise()
    {
        // Computed with 60 digits.
        for (name, value, expected) in
            [("NeuralNetwork",
              NeuralNetwork::new(1.0, 1.0, 1.).kernel(&[1e-06], &[2e-06]),
              1.8980334491124086e-13),
             ("NeuralNetwork",
              NeuralNetwork::new(10000.0, 0.001, 1.).kernel(&[0.5], &[-0.25]),
              -1.7901692715831477e-06),
             ("NeuralNetwork",
              NeuralNetwork::new(50000.0, 0.0005, 1.).kernel(&[3.0], &[2.5]),
              -1.7782606808449813e-07),
             ("NeuralNetwork", NeuralNetwork::new(0.1, 10.0, 1.).kernel(&[0.75], &[0.5]), 0.5735434864593559),
             ("HyperTan", HyperTan::new(1.0, 0.5).kernel(&[1e-06], &[2e-06]), 1.5728954659304009e-12),
             ("HyperTan", HyperTan::new(0.25, 2.0).kernel(&[0.5], &[-0.5]), -0.004692286761134392),
             ("HyperTan", HyperTan::new(1.0, 0.5).kernel(&[3.0], &[-2.0]), -1.4620837544163137),
             ("Polynomial", Polynomial::new(1.0, 2.0, 2.0).kernel(&[1e-06], &[1e-06]), 4.000000000001e-12),
             ("Polynomial", Polynomial::new(1.0, 2.0, 3.0).kernel(&[0.001], &[-0.001]), -1.1999994000001e-05),
             ("Polynomial", Polynomial::new(0.5, 4.0, 5.0).kernel(&[0.0001], &[0.01]), 0.00064000016000002),
             ("Polynomial",
              Polynomial::new(0.5, 4.0, 1.5).kernel(&[0.0001], &[0.01]),
              1.5000000468749992e-06),
             ("Polynomial", Polynomial::new(1.0, 1.0, 4.0).kernel(&[3.0], &[2.0]), 2400.0)]
        {
            assert!((value / expected - 1.).abs() < 1e-13, "{name}: {value:e}, expected {expected:e}");
        }
    }

    #[test]
    fn similar_inputs_have_a_small_covariance_without_the_constant()
    {
        fn check<K: Kernel>(name: &str, kernel: K)
        {
            let covariance = kernel.kernel(&[1e-3], &[1.1e-3]).abs();
            assert!(kernel.constant() > 0. && covariance < 1e-3 * kernel.constant(), "{name}: {covariance}");
        }
        check("Linear", Linear::default());
        check("Polynomial", Polynomial::default());
        check("SquaredExp", SquaredExp::default());
        check("Exponential", Exponential::default());
        check("Matern1", Matern1::default());
        check("Matern2", Matern2::default());
        check("HyperTan", HyperTan::new(1., 1.));
        check("InverseMultiquadric", InverseMultiquadric::default());
        check("RationalQuadratic", RationalQuadratic::default());
        check("Constant", Constant::default());
        check("Periodic", Periodic::default());
        check("GaussianArd", GaussianArd::default());
        check("Matern2Ard", Matern2Ard::default());
        check("NeuralNetwork", NeuralNetwork::default());
        check("OnColumns", OnColumns::new(vec![0], Gaussian::default()));
        check("KernelSum", KernelArith(Gaussian::default()) + KernelArith(Linear::default()));
        check("KernelProd", KernelArith(Gaussian::default()) * KernelArith(Linear::default()));
        let hamming = Hamming::default();
        assert!(hamming.constant() > 0. && hamming.kernel(&[1.], &[1.]) == 0.);
    }

    #[test]
    fn combined_kernels_can_be_rescaled()
    {
        let (x, y) = (vec![0.5, 1.0], vec![1.5, -0.3]);
        let (scalable, fixed) = (KernelArith(Gaussian::new(1.3, 0.7)), KernelArith(Linear::new(0.5)));
        let mut product = fixed * scalable;
        let expected = 3. * covariance(&product, &x, &y);
        assert!(product.rescale(3.) && (covariance(&product, &x, &y) - expected).abs() < 1e-14);
        // The kernel is unchanged if a part of the sum cannot be rescaled.
        let mut sum = scalable + fixed;
        let parameters = sum.get_parameters();
        assert!(!sum.rescale(3.));
        assert_eq!(sum.get_parameters(), parameters);
    }
}
