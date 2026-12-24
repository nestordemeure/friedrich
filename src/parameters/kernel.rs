//! # Kernels
//!
//! A kernel is a function that maps from two row vectors to a scalar which is used to express the similarity between the vectors.
//!
//! ```rust
//! # use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::kernel::{Gaussian, KernelArith, Periodic};
//!
//! // A pattern that repeats itself but changes slowly.
//! let kernel = KernelArith(Gaussian::default()) * KernelArith(Periodic::default());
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
//! Use [`KernelArith`] to add and multiply kernels, and [`OnColumns`] to apply a kernel to some of the inputs.
//!
//! To learn more about the properties of the provided kernels, we recommend the [Usual covariance functions](https://en.wikipedia.org/wiki/Gaussian_process#Usual_covariance_functions) section of Wikipedia and the [kernel functions for machine learning applications](http://crsouza.com/2010/03/17/kernel-functions-for-machine-learning-applications/#kernel_functions) article.
//!
//! ## Your own kernels
//!
//! User-defined kernels should implement the [`Kernel`] trait.
//! With the `friedrich_autodiff` feature, the `autodiff` module lets you define a kernel without writing its gradient.
//!
//! To learn more about the implementation of kernels adapted to a particular problem, we recommend chapters two (*Expressing Structure with Kernels*) and three (*Automatic Model Construction*) of the very good [Automatic Model Construction with Gaussian Processes](http://www.cs.toronto.edu/~duvenaud/thesis.pdf).
//!
//! This implementation is inspired by [rusty-machine's](https://github.com/AtheMathmo/rusty-machine/blob/master/src/learning/toolkit/kernel.rs).

use crate::algebra::{is_constant, output_variance, SMatrix, SRowVector, SVector};
use nalgebra::{storage::Storage, Dyn, MatrixView, U1};
use std::ops::{Add, Mul};

//---------------------------------------------------------------------------------------
// TRAIT

/// The Kernel trait.
///
/// User-defined kernels should implement this trait.
pub trait Kernel: Default
{
    /// Returns the number of parameters (such as the length scale and the amplitude) of the kernel.
    ///
    /// This value should not change once the model is trained.
    fn nb_parameters(&self) -> usize;

    /// Can the kernel be rescaled (see the `rescale` function)? This value is `false` by default.
    ///
    /// This value should not change once the model is trained.
    fn is_scalable(&self) -> bool
    {
        false // TODO check whether more existing kernel can be made is_scalable
    }

    /// Multiplies the amplitude of the kernel by the `scale` parameter such that a kernel `a*K(x,y)` becomes `scale*a*K(x,y)`.
    ///
    /// When possible, do implement this function as it lets the fit start with the best amplitude.
    ///
    /// *WARNING:* the code will panic if you set `is_scalable` to `true` without providing an implementation of this function.
    fn rescale(&mut self, _scale: f64)
    {
        // TODO Get rid of test and add ScalableKernel trait once specialization lands on stable.
        if self.is_scalable()
        {
            unimplemented!("Please implement the `rescale` function if you set `is_scalable` to true.")
        }
        else
        {
            panic!("You tried to rescale a Kernel that is not Scalable!")
        }
    }

    /// Takes two equal length slices (row vector) and returns a scalar.
    ///
    /// NOTE: By default, the fit does not change the sign of the parameters but the users can set illegal ones (such as negative parameters),
    /// it is the duty of the function implementer to deal with them properly (such as using an absolute value).
    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64;

    /// Takes two equal length slices (row vector) and returns a vector containing the derivative for each parameter, in the same order as `get_parameters`.
    ///
    /// NOTE: By default, the fit does not change the sign of the parameters but the users can set illegal ones (such as negative parameters),
    /// it is the duty of the function implementer to deal with them properly (such as using the absolute value of the parameter and multiplying its gradient by its original sign).
    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>;

    /// Optional, a constant that is part of all the covariances: `kernel = constant + kernel_without_constant`.
    ///
    /// It improves the precision of the models with a large length scale, for which all the covariances are almost equal to the amplitude.
    /// It is only useful if `kernel_without_constant` is precise when it is close to zero, for example by using `exp_m1`.
    ///
    /// By default, the constant is zero.
    fn constant(&self) -> f64
    {
        0.
    }

    /// Optional, computes the kernel minus its [`Kernel::constant`].
    fn kernel_without_constant<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                     x1: &SRowVector<S1>,
                                                                                     x2: &SRowVector<S2>)
                                                                                     -> f64
    {
        self.kernel(x1, x2)
    }

    /// Optional, derivative of [`Kernel::constant`] for each parameter.
    fn constant_gradient(&self) -> Vec<f64>
    {
        vec![0.; self.nb_parameters()]
    }

    /// Optional, derivative of [`Kernel::kernel_without_constant`] for each parameter.
    fn gradient_without_constant<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                       x1: &SRowVector<S1>,
                                                                                       x2: &SRowVector<S2>)
                                                                                       -> Vec<f64>
    {
        self.gradient(x1, x2)
    }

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
    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            _training_inputs: &SMatrix<SM>,
                                                                            _training_outputs: &SVector<SV>)
    {
    }
}

//---------------------------------------------------------------------------------------
// FIT

/// Provides a rough estimate for the bandwidth.
///
/// Uses half of the mean distance between points: a fit that starts with a bandwidth that is too large can mistake the signal for noise.
/// Returns `None` if all the points are identical, up to rounding errors.
fn fit_bandwidth_mean<S: Storage<f64, Dyn, Dyn>>(training_inputs: &SMatrix<S>) -> Option<f64>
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
fn fit_amplitude_var<S: Storage<f64, Dyn, U1>>(training_outputs: &SVector<S>) -> Option<f64>
{
    Some(output_variance(training_outputs)).filter(|&v| v > 0.)
}

/// Limits a squared distance, as an infinity would give a NaN once multiplied by a similarity of zero.
fn limit_distance_squared(distance_squared: f64) -> f64
{
    // Keeps the NaN produced by illegal inputs, `min` would remove them.
    if distance_squared > 1e200 { 1e200 } else { distance_squared }
}

/// Computes the squared distance between two row vectors.
fn distance_squared<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(x1: &SRowVector<S1>,
                                                                          x2: &SRowVector<S2>)
                                                                          -> f64
{
    let distance_squared = if x1.len() < 8
    {
        // Faster for short vectors as it does not allocate.
        x1.iter().zip(x2.iter()).map(|(a, b)| (a - b) * (a - b)).sum()
    }
    else
    {
        (x1 - x2).norm_squared()
    };
    limit_distance_squared(distance_squared)
}

/// Computes `(1 + x + x²/3) * exp(-x) - 1` without rounding errors when x is small.
fn matern2_minus_one(x: f64) -> f64
{
    if x > 0.5
    {
        return (1. + x + x * x / 3.) * (-x).exp() - 1.;
    }
    // formula: sum((-x)^k / k! * (1 - k + k*(k-1)/3))
    let mut term = 1.;
    let mut sum = 0.;
    for k in 1..16
    {
        let k = k as f64;
        term *= -x / k;
        sum += term * (1. - k + k * (k - 1.) / 3.);
    }
    sum
}

/// Mean of the squared outputs, a guess of the amplitude for the kernels that also model the mean of the data.
/// Returns `None` if all the outputs are zero.
fn fit_amplitude_square<S: Storage<f64, Dyn, U1>>(training_outputs: &SVector<S>) -> Option<f64>
{
    Some(training_outputs.norm_squared() / training_outputs.nrows() as f64).filter(|&v| v > 0.)
}

/// Mean of the squared norm of the inputs.
/// Returns `None` if all the inputs are zero.
fn fit_input_square<S: Storage<f64, Dyn, Dyn>>(training_inputs: &SMatrix<S>) -> Option<f64>
{
    Some(training_inputs.norm_squared() / training_inputs.nrows() as f64).filter(|&v| v > 0.)
}

/// Provides a rough estimate for the bandwidth of each input dimension.
///
/// They are such that the typical scaled distance between two points is close to two.
fn fit_bandwidth_per_dimension<S: Storage<f64, Dyn, Dyn>>(training_inputs: &SMatrix<S>) -> Vec<f64>
{
    let nb_dimensions = training_inputs.ncols() as f64;
    training_inputs.column_iter()
                   .map(|column| {
                       // The mean squared difference between two values is two times the variance.
                       if is_constant(&column) { 1. } else { (nb_dimensions * column.variance() / 2.).sqrt() }
                   })
                   .collect()
}

/// Computes the squared distance between two row vectors after a division by the length scale of each dimension.
fn scaled_distance_squared<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(x1: &SRowVector<S1>,
                                                                                 x2: &SRowVector<S2>,
                                                                                 ls: &[f64])
                                                                                 -> f64
{
    assert!(ls.len() <= x1.len(), "There are more length scales than input dimensions.");
    let distance_squared = x1.iter()
                             .zip(x2.iter())
                             .zip(ls.iter().copied().chain(std::iter::repeat(1.)))
                             .map(|((a, b), l)| ((a - b) / l).powi(2))
                             .sum();
    limit_distance_squared(distance_squared)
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

    fn is_scalable(&self) -> bool
    {
        self.k1.is_scalable() && self.k2.is_scalable()
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.k1.kernel(x1, x2) + self.k2.kernel(x1, x2)
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let mut g1 = self.k1.gradient(x1, x2);
        let mut g2 = self.k2.gradient(x1, x2);
        g1.append(&mut g2);
        g1
    }

    fn rescale(&mut self, scale: f64)
    {
        self.k1.rescale(scale);
        self.k2.rescale(scale);
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        let mut p1 = self.k1.get_parameters();
        let mut p2 = self.k2.get_parameters();
        p1.append(&mut p2);
        p1
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.k1.set_parameters(&parameters[..self.k1.nb_parameters()]);
        self.k2.set_parameters(&parameters[self.k1.nb_parameters()..]);
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        match parameter.checked_sub(self.k1.nb_parameters())
        {
            None => self.k1.can_change_sign(parameter),
            Some(parameter) => self.k2.can_change_sign(parameter)
        }
    }

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

    fn is_scalable(&self) -> bool
    {
        self.k1.is_scalable() || self.k2.is_scalable()
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.k1.kernel(x1, x2) * self.k2.kernel(x1, x2)
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let k1 = self.k1.kernel(x1, x2);
        let k2 = self.k2.kernel(x1, x2);
        let g1 = self.k1.gradient(x1, x2);
        let g2 = self.k2.gradient(x1, x2);
        g1.iter().map(|g1| g1 * k2).chain(g2.iter().map(|g2| g2 * k1)).collect()
    }

    fn rescale(&mut self, scale: f64)
    {
        if self.k1.is_scalable()
        {
            self.k1.rescale(scale);
        }
        else
        {
            self.k2.rescale(scale);
        }
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        let mut p1 = self.k1.get_parameters();
        let mut p2 = self.k2.get_parameters();
        p1.append(&mut p2);
        p1
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.k1.set_parameters(&parameters[..self.k1.nb_parameters()]);
        self.k2.set_parameters(&parameters[self.k1.nb_parameters()..]);
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        match parameter.checked_sub(self.k1.nb_parameters())
        {
            None => self.k1.can_change_sign(parameter),
            Some(parameter) => self.k2.can_change_sign(parameter)
        }
    }

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        // Only one of the kernels should take the amplitude of the outputs.
        let standard_deviation = output_variance(training_outputs).sqrt();
        let normalized_outputs = if standard_deviation > 0.
        {
            training_outputs / standard_deviation
        }
        else
        {
            training_outputs.clone_owned()
        };
        if self.k1.is_scalable()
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

/// Copies some columns of a row, `buffer` is used if it is large enough.
fn select_columns<'a, S: Storage<f64, U1, Dyn>>(row: &SRowVector<S>,
                                                columns: &[usize],
                                                buffer: &'a mut [f64; MAX_STACK_COLUMNS],
                                                allocated: &'a mut Vec<f64>)
                                                -> MatrixView<'a, f64, U1, Dyn>
{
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
        assert!(column < row.len(),
                "OnColumns: there is no column {column}, the inputs have {} columns.",
                row.len());
        *value = row[column];
    }
    MatrixView::from_slice_generic(values, U1, Dyn(nb_columns))
}

impl<K: Kernel> Kernel for OnColumns<K>
{
    fn nb_parameters(&self) -> usize
    {
        self.kernel.nb_parameters()
    }

    fn is_scalable(&self) -> bool
    {
        self.kernel.is_scalable()
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        if self.columns.is_empty()
        {
            return self.kernel.kernel(x1, x2);
        }
        let (mut buffer1, mut buffer2) = ([0.; MAX_STACK_COLUMNS], [0.; MAX_STACK_COLUMNS]);
        let (mut allocated1, mut allocated2) = (Vec::new(), Vec::new());
        let x1 = select_columns(x1, &self.columns, &mut buffer1, &mut allocated1);
        let x2 = select_columns(x2, &self.columns, &mut buffer2, &mut allocated2);
        self.kernel.kernel(&x1, &x2)
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        if self.columns.is_empty()
        {
            return self.kernel.gradient(x1, x2);
        }
        let (mut buffer1, mut buffer2) = ([0.; MAX_STACK_COLUMNS], [0.; MAX_STACK_COLUMNS]);
        let (mut allocated1, mut allocated2) = (Vec::new(), Vec::new());
        let x1 = select_columns(x1, &self.columns, &mut buffer1, &mut allocated1);
        let x2 = select_columns(x2, &self.columns, &mut buffer2, &mut allocated2);
        self.kernel.gradient(&x1, &x2)
    }

    fn rescale(&mut self, scale: f64)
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        if self.columns.is_empty()
        {
            self.kernel.heuristic_fit(training_inputs, training_outputs)
        }
        else
        {
            for &column in &self.columns
            {
                assert!(column < training_inputs.ncols(),
                        "OnColumns: there is no column {column}, the inputs have {} columns.",
                        training_inputs.ncols());
            }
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

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        x1.dot(x2) + self.c.abs()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      _x1: &SRowVector<S1>,
                                                                      _x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let grad_c = self.c.signum();
        vec![grad_c]
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.c]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.c = parameters[0];
    }

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            _training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

impl Kernel for Polynomial
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        (self.alpha.abs() * x1.dot(x2) + self.c.abs()).powf(self.d)
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let x = x1.dot(x2);
        let inner_term = self.alpha.abs() * x + self.c.abs();

        let grad_inner = self.d * inner_term.powf(self.d - 1.);
        let grad_c = self.c.signum() * grad_inner;
        let grad_alpha = self.alpha.signum() * x * grad_inner;

        vec![grad_alpha, grad_c]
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

impl Kernel for SquaredExp
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        // Sanitize parameters.
        let ampl = self.ampl.abs();
        // Computes kernel.
        let distance_squared = distance_squared(x1, x2);
        let x = -distance_squared / (2f64 * self.ls * self.ls);
        ampl * x.exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        // Sanitize parameters.
        let ampl = self.ampl.abs();
        // Compute gradients.
        let distance_squared = distance_squared(x1, x2);
        let exponential = (-distance_squared / (2f64 * self.ls * self.ls)).exp();
        let grad_ls = (distance_squared * ampl * exponential) / self.ls.powi(3);
        let grad_ampl = self.ampl.signum() * exponential;
        vec![grad_ls, grad_ampl]
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self) -> Vec<f64>
    {
        vec![0., self.ampl.signum()]
    }

    fn kernel_without_constant<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                     x1: &SRowVector<S1>,
                                                                                     x2: &SRowVector<S2>)
                                                                                     -> f64
    {
        self.ampl.abs() * (-distance_squared(x1, x2) / (2. * self.ls * self.ls)).exp_m1()
    }

    fn gradient_without_constant<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                       x1: &SRowVector<S1>,
                                                                                       x2: &SRowVector<S2>)
                                                                                       -> Vec<f64>
    {
        let distance_squared = distance_squared(x1, x2);
        let similarity_minus_one = (-distance_squared / (2. * self.ls * self.ls)).exp_m1();
        let grad_ls = distance_squared * self.ampl.abs() * (similarity_minus_one + 1.) / self.ls.powi(3);
        vec![grad_ls, self.ampl.signum() * similarity_minus_one]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        self.ls = fit_bandwidth_mean(training_inputs).unwrap_or(self.ls);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

//-----------------------------------------------

/// The Exponential Kernel.
///
/// k(x,y) = A exp(-||x-y|| / 2l²)
///
/// Where A is the amplitude and l is the length scale.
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

impl Kernel for Exponential
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        // sanitize parameters
        let ampl = self.ampl.abs();
        // compute kernel
        let distance = distance_squared(x1, x2).sqrt();
        let x = -distance / (2f64 * self.ls * self.ls);
        ampl * x.exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        // Sanitize parameters.
        let ampl = self.ampl.abs();
        // Compute gradients.
        let distance = distance_squared(x1, x2).sqrt();
        let exponential = (-distance / (2f64 * self.ls * self.ls)).exp();
        let grad_ls = (distance * ampl * exponential) / self.ls.powi(3);
        let grad_ampl = self.ampl.signum() * exponential;
        vec![grad_ls, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        // Two points at this distance have a similarity of exp(-1), as the kernel divides the distance by 2l².
        self.ls = fit_bandwidth_mean(training_inputs).map_or(self.ls, |distance| (distance / 2.).sqrt());
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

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

impl Kernel for Matern1
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        // sanitize parameters
        let ampl = self.ampl.abs();
        let l = self.ls.abs();
        // compute kernel
        let distance = distance_squared(x1, x2).sqrt();
        let x = (3f64).sqrt() * distance / l;
        ampl * (1f64 + x) * (-x).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        // Sanitize parameters.
        let ampl = self.ampl.abs();
        let l = self.ls.abs();
        // Compute gradient.
        let distance = distance_squared(x1, x2).sqrt();
        let x = 3f64.sqrt() * distance / l;
        let grad_ls = (3. * ampl * distance.powi(2) * (-x).exp()) / (self.ls.powi(3));
        let grad_ampl = self.ampl.signum() * (1. + x) * (-x).exp();
        vec![grad_ls, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        self.ls = fit_bandwidth_mean(training_inputs).unwrap_or(self.ls);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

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

impl Kernel for Matern2
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        // sanitize parameters
        let ampl = self.ampl.abs();
        let l = self.ls.abs();
        // compute kernel
        let distance = distance_squared(x1, x2).sqrt();
        let x = (5f64).sqrt() * distance / l;
        ampl * (1f64 + x + (5f64 * distance * distance) / (3f64 * l * l)) * (-x).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        // Sanitize parameters.
        let ampl = self.ampl.abs();
        let l = self.ls.abs();
        // Compute gradient.
        let distance = distance_squared(x1, x2).sqrt();
        let x = (5f64).sqrt() * distance / l;
        let grad_ls = ampl * x.powi(2) * (1f64 + x) * (-x).exp() / (3f64 * self.ls);
        let grad_ampl =
            self.ampl.signum() * (1f64 + x + (5f64 * distance * distance) / (3f64 * l * l)) * (-x).exp();
        vec![grad_ls, grad_ampl]
    }

    fn constant(&self) -> f64
    {
        self.ampl.abs()
    }

    fn constant_gradient(&self) -> Vec<f64>
    {
        vec![0., self.ampl.signum()]
    }

    fn kernel_without_constant<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                     x1: &SRowVector<S1>,
                                                                                     x2: &SRowVector<S2>)
                                                                                     -> f64
    {
        let x = (5. * distance_squared(x1, x2)).sqrt() / self.ls.abs();
        self.ampl.abs() * matern2_minus_one(x)
    }

    fn gradient_without_constant<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                       x1: &SRowVector<S1>,
                                                                                       x2: &SRowVector<S2>)
                                                                                       -> Vec<f64>
    {
        let x = (5. * distance_squared(x1, x2)).sqrt() / self.ls.abs();
        let grad_ls = self.ampl.abs() * x * x * (1. + x) * (-x).exp() / (3. * self.ls);
        vec![grad_ls, self.ampl.signum() * matern2_minus_one(x)]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        self.ls = fit_bandwidth_mean(training_inputs).unwrap_or(self.ls);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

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

impl Kernel for HyperTan
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        (self.alpha * x1.dot(x2) + self.c).tanh()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let x = x1.dot(x2);
        let grad_c = 1. / (self.alpha * x + self.c).cosh().powi(2);
        let grad_alpha = x * grad_c;

        vec![grad_alpha, grad_c]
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

impl Kernel for InverseMultiquadric
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.ampl.abs() / (1. + distance_squared(x1, x2) / self.ls.powi(2)).sqrt()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let distance_squared = distance_squared(x1, x2);
        let base = 1. / (1. + distance_squared / self.ls.powi(2)).sqrt();
        let grad_ls = self.ampl.abs() * base.powi(3) * distance_squared / self.ls.powi(3);
        let grad_ampl = self.ampl.signum() * base;
        vec![grad_ls, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        self.ls = fit_bandwidth_mean(training_inputs).unwrap_or(self.ls);
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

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

impl Kernel for RationalQuadratic
{
    fn nb_parameters(&self) -> usize
    {
        3
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        // The minimum avoids a division by zero, the kernel is constant if alpha is zero.
        let alpha = self.alpha.abs().max(1e-100);
        let x = distance_squared(x1, x2) / (2. * self.ls.powi(2) * alpha);
        // Equal to (1 + x)^-alpha, without the rounding errors of 1 + x that a large alpha amplifies.
        self.ampl.abs() * (-alpha * x.ln_1p()).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        // Sanitize parameters.
        let alpha = self.alpha.abs();
        // Compute gradient.
        let distance_squared = distance_squared(x1, x2);
        let x = distance_squared / (2. * self.ls.powi(2) * alpha);
        let log_term = x.ln_1p();
        let power = (-alpha * log_term).exp();
        let kernel = self.ampl.abs() * power;
        let grad_alpha = self.alpha.signum() * kernel * (x / (1. + x) - log_term);
        let grad_ls = kernel * distance_squared / ((1. + x) * self.ls.powi(3));
        let grad_ampl = self.ampl.signum() * power;
        vec![grad_alpha, grad_ls, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    _x1: &SRowVector<S1>,
                                                                    _x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.ampl.abs()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      _x1: &SRowVector<S1>,
                                                                      _x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        vec![self.ampl.signum()]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.ampl = parameters[0];
    }

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            _training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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
/// The fit only improves the period locally, start from a value that is within a few percents of the expected one.
/// If you do not know the period, try several starting values and keep the model with the best [likelihood](crate::gaussian_process::GaussianProcess::likelihood).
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

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        let sum: f64 = x1.iter()
                         .zip(x2.iter())
                         .map(|(a, b)| (std::f64::consts::PI * (a - b) / self.period).sin().powi(2))
                         .sum();
        self.ampl.abs() * (-2. * sum / self.ls.powi(2)).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let mut sum = 0.;
        let mut sum_period = 0.;
        for (a, b) in x1.iter().zip(x2.iter())
        {
            let angle = std::f64::consts::PI * (a - b) / self.period;
            let (sin, cos) = angle.sin_cos();
            sum += sin * sin;
            sum_period += angle * sin * cos;
        }
        let exponential = (-2. * sum / self.ls.powi(2)).exp();
        let kernel = self.ampl.abs() * exponential;
        let grad_ls = kernel * 4. * sum / self.ls.powi(3);
        let grad_period = kernel * 4. * sum_period / (self.ls.powi(2) * self.period);
        let grad_ampl = self.ampl.signum() * exponential;
        vec![grad_ls, grad_period, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            _training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

impl Kernel for GaussianArd
{
    fn nb_parameters(&self) -> usize
    {
        self.ls.len() + 1
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.ampl.abs() * (-scaled_distance_squared(x1, x2, &self.ls) / 2.).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let exponential = (-scaled_distance_squared(x1, x2, &self.ls) / 2.).exp();
        let factor = self.ampl.abs() * exponential;
        let grad_ampl = self.ampl.signum() * exponential;
        // d(r²)/d(l_i) = -2 (x_i-y_i)² / l_i³
        x1.iter()
          .zip(x2.iter())
          .zip(&self.ls)
          .map(|((a, b), l)| factor * (a - b) * (a - b) / l.powi(3))
          .chain([grad_ampl])
          .collect()
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

impl Kernel for Matern2Ard
{
    fn nb_parameters(&self) -> usize
    {
        self.ls.len() + 1
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        let x = (5. * scaled_distance_squared(x1, x2, &self.ls)).sqrt();
        self.ampl.abs() * (1. + x + x * x / 3.) * (-x).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let x = (5. * scaled_distance_squared(x1, x2, &self.ls)).sqrt();
        let exponential = (-x).exp();
        let factor = self.ampl.abs() * 5. / 3. * (1. + x) * exponential;
        let grad_ampl = self.ampl.signum() * (1. + x + x * x / 3.) * exponential;
        // d(r²)/d(l_i) = -2 (x_i-y_i)² / l_i³
        x1.iter()
          .zip(x2.iter())
          .zip(&self.ls)
          .map(|((a, b), l)| factor * (a - b) * (a - b) / l.powi(3))
          .chain([grad_ampl])
          .collect()
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

impl Kernel for NeuralNetwork
{
    fn nb_parameters(&self) -> usize
    {
        3
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        let (bias, weight) = (self.bias.abs(), self.weight.abs());
        let product = 2. * (bias + weight * x1.dot(x2));
        let d1 = 1. + 2. * (bias + weight * x1.norm_squared());
        let d2 = 1. + 2. * (bias + weight * x2.norm_squared());
        // Rounding errors can give a sine that is slightly above one.
        let sine = (product / (d1 * d2).sqrt()).clamp(-1., 1.);
        self.ampl.abs() * std::f64::consts::FRAC_2_PI * sine.asin()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let (bias, weight) = (self.bias.abs(), self.weight.abs());
        let (x12, x11, x22) = (x1.dot(x2), x1.norm_squared(), x2.norm_squared());
        let product = 2. * (bias + weight * x12);
        let d1 = 1. + 2. * (bias + weight * x11);
        let d2 = 1. + 2. * (bias + weight * x22);
        let norm = (d1 * d2).sqrt();
        let sine = (product / norm).clamp(-1., 1.);
        // d(asin(sine)) = d(sine) / sqrt(1 - sine²)
        let cosine = (1. - sine * sine).max(f64::EPSILON).sqrt();
        let factor = self.ampl.abs() * std::f64::consts::FRAC_2_PI / (norm * cosine);
        let grad_bias = self.bias.signum() * factor * (2. - product * (1. / d1 + 1. / d2));
        let grad_weight = self.weight.signum() * factor * (2. * x12 - product * (x11 / d1 + x22 / d2));
        let grad_ampl = self.ampl.signum() * std::f64::consts::FRAC_2_PI * sine.asin();
        vec![grad_bias, grad_weight, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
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

/// Counts the dimensions that are different.
fn nb_differences<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(x1: &SRowVector<S1>,
                                                                        x2: &SRowVector<S2>)
                                                                        -> f64
{
    x1.iter().zip(x2.iter()).filter(|(a, b)| a != b).count() as f64
}

impl Kernel for Hamming
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn kernel<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                    x1: &SRowVector<S1>,
                                                                    x2: &SRowVector<S2>)
                                                                    -> f64
    {
        self.ampl.abs() * (-nb_differences(x1, x2) / self.ls.abs()).exp()
    }

    fn gradient<S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                      x1: &SRowVector<S1>,
                                                                      x2: &SRowVector<S2>)
                                                                      -> Vec<f64>
    {
        let nb_differences = nb_differences(x1, x2);
        let exponential = (-nb_differences / self.ls.abs()).exp();
        let grad_ls = self.ls.signum() * self.ampl.abs() * exponential * nb_differences / self.ls.powi(2);
        let grad_ampl = self.ampl.signum() * exponential;
        vec![grad_ls, grad_ampl]
    }

    fn rescale(&mut self, scale: f64)
    {
        self.ampl *= scale;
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

    fn heuristic_fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                            _training_inputs: &SMatrix<SM>,
                                                                            training_outputs: &SVector<SV>)
    {
        self.ampl = fit_amplitude_var(training_outputs).unwrap_or(self.ampl);
    }
}

#[cfg(test)]
mod tests
{
    use super::*;
    use crate::algebra::make_covariance_matrix;
    use nalgebra::{DMatrix, RowDVector};

    /// Compares the gradient of a kernel with central differences.
    fn check_gradient<K: Kernel>(name: &str, mut kernel: K)
    {
        let step = 1e-5;
        let parameters = kernel.get_parameters();
        assert_eq!(parameters.len(), kernel.nb_parameters(), "{name}: wrong number of parameters");

        // The dot products stay positive to keep the polynomial kernel defined.
        let x1 = RowDVector::from_vec(vec![0.5, 1.0]);
        for offset in [0.0, 0.5, 1.0, 2.0]
        {
            let x2 = RowDVector::from_vec(vec![0.5 + offset, 1.0]);
            let gradient = kernel.gradient(&x1, &x2);
            assert_eq!(gradient.len(), parameters.len(), "{name}: wrong gradient size");

            for (p, &grad) in gradient.iter().enumerate()
            {
                let mut shifted = parameters.clone();
                shifted[p] = parameters[p] + step;
                kernel.set_parameters(&shifted);
                let above = kernel.kernel(&x1, &x2);
                shifted[p] = parameters[p] - step;
                kernel.set_parameters(&shifted);
                let below = kernel.kernel(&x1, &x2);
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
        let zero = RowDVector::from_vec(vec![0.0]);
        assert_eq!(Polynomial::new(1.0, 0.0, 1.0).gradient(&zero, &zero), vec![0.0, 1.0]);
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
        let x1 = RowDVector::from_vec(vec![0.5, 1.0]);
        let x2 = RowDVector::from_vec(vec![1.5, -0.3]);
        let gaussian = Gaussian::new(1.3, 0.7).kernel(&x1, &x2);
        assert!((GaussianArd::new(vec![1.3, 1.3], 0.7).kernel(&x1, &x2) - gaussian).abs() < 1e-12);
        let matern = Matern2::new(1.3, 0.7).kernel(&x1, &x2);
        assert!((Matern2Ard::new(vec![1.3, 1.3], 0.7).kernel(&x1, &x2) - matern).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "more length scales")]
    fn ard_kernels_reject_extra_length_scales()
    {
        let x = RowDVector::from_vec(vec![0.5]);
        GaussianArd::new(vec![1.0, 2.0], 1.0).gradient(&x, &x);
    }

    #[test]
    fn inverse_multiquadric_is_a_rational_quadratic()
    {
        let x1 = RowDVector::from_vec(vec![0.5, 1.0]);
        let x2 = RowDVector::from_vec(vec![1.5, -0.3]);
        let expected = RationalQuadratic::new(0.5, 1.3, 0.7).kernel(&x1, &x2);
        assert!((InverseMultiquadric::new(1.3, 0.7).kernel(&x1, &x2) - expected).abs() < 1e-12);
    }

    #[test]
    fn rational_quadratic_accepts_extreme_alphas()
    {
        let x1 = RowDVector::from_vec(vec![0.5, 1.0]);
        let x2 = RowDVector::from_vec(vec![1.5, -0.3]);
        let expected = SquaredExp::new(1.3, 0.7).kernel(&x1, &x2);
        assert!((RationalQuadratic::new(1e12, 1.3, 0.7).kernel(&x1, &x2) - expected).abs() < 1e-10);
        for x in [&x1, &x2]
        {
            assert!((RationalQuadratic::new(0., 1.3, 0.7).kernel(&x1, x) - 0.7).abs() < 1e-12);
        }
    }

    fn check_large_distances<K: Kernel>(name: &str, kernel: K)
    {
        for distance in [1e80, 1e160, 1e300]
        {
            let x1 = RowDVector::from_vec(vec![0.0, 0.0]);
            let x2 = RowDVector::from_vec(vec![distance, 0.0]);
            let value = kernel.kernel(&x1, &x2);
            assert!((0.0..1e-3).contains(&value), "{name}: {value} at distance {distance}");
            let gradient = kernel.gradient(&x1, &x2);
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
        let x1 = RowDVector::from_vec(vec![3.56051165117107]);
        let x2 = RowDVector::from_vec(vec![3.560511654731582]);
        assert!((kernel.kernel(&x1, &x2) - 0.7).abs() < 1e-6);
        assert!(kernel.gradient(&x1, &x2).iter().all(|g| g.is_finite()));
    }

    /// A covariance matrix cannot have a negative eigenvalue.
    fn check_covariance<K: Kernel>(name: &str, kernel: K)
    {
        let inputs = DMatrix::from_fn(25, 2, |i, j| ((i * (7 + 6 * j)) % 25) as f64 / 5. - 2.4);
        let categories = DMatrix::from_fn(25, 2, |i, j| ((i / (1 + 3 * j)) % 3) as f64);
        let all_inputs =
            DMatrix::from_fn(25, 4, |i, j| if j < 2 { inputs[(i, j)] } else { categories[(i, j - 2)] });
        let inputs = if name == "Hamming" { all_inputs } else { inputs };
        let covariance = make_covariance_matrix(&inputs, &inputs, &kernel);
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
        let x1 = RowDVector::from_fn(12, |_, j| j as f64 * 0.1);
        let x2 = RowDVector::from_fn(12, |_, j| (j * j) as f64 * 0.02);
        // With and without an allocation.
        for columns in [vec![3, 1], (1..11).collect::<Vec<_>>()]
        {
            let select = |x: &RowDVector<f64>| RowDVector::from_fn(columns.len(), |_, j| x[columns[j]]);
            let kernel = GaussianArd::new((0..columns.len()).map(|i| 1. + i as f64).collect(), 0.7);
            let on_columns = OnColumns::new(columns.clone(), kernel.clone());
            assert_eq!(on_columns.kernel(&x1, &x2), kernel.kernel(&select(&x1), &select(&x2)));
            assert_eq!(on_columns.gradient(&x1, &x2), kernel.gradient(&select(&x1), &select(&x2)));
        }
        let kernel = Gaussian::new(1.3, 0.7);
        assert_eq!(OnColumns::new(vec![], kernel).kernel(&x1, &x2), kernel.kernel(&x1, &x2));
    }
}
