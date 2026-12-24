//! # Priors
//!
//! When asked to predict a value for an input that is too dissimilar to known inputs, the model returns the prior.
//! It is the *mean function* of the gaussian process.
//!
//! ```rust
//! # use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::prior::{LinearPrior, Prior};
//!
//! # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
//! # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
//! let input_dimension = 1;
//! let gp = GaussianProcess::builder(training_inputs, training_outputs).set_prior(LinearPrior::default(input_dimension))
//!                                                                     .fit_prior()
//!                                                                     .train();
//!
//! // The fitted parameters are public.
//! println!("slope: {}, intercept: {}", gp.prior().weights[0], gp.prior().intercept);
//! ```
//!
//! The process is trained on the residual of the prior, a good prior can thus significantly improve the precision of the model.
//! It can be a constant but also a polynomial or any model of the data.
//!
//! User-defined priors should implement the [`Prior`] trait.

use crate::algebra::{is_constant, SMatrix, SVector};
use nalgebra::DVector;
use nalgebra::{storage::Storage, Dyn, U1};

//---------------------------------------------------------------------------------------
// TRAIT

/// The Prior trait.
///
/// User-defined priors should implement this trait.
pub trait Prior
{
    /// Default value for the prior, given the number of columns of the inputs.
    fn default(input_dimension: usize) -> Self;

    /// Takes a matrix with one input per row and returns one output per input.
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>;

    /// Optional, fits the prior on the training data.
    fn fit<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                          _training_inputs: &SMatrix<SM>,
                                                                          _training_outputs: &SVector<SV>)
    {
    }

    /// Optional, same as `fit` with a weight for each sample.
    /// It is used if the samples have a known noise, the most precise ones then have the largest weights.
    ///
    /// The weights are positive, only their ratios have a meaning.
    /// This function is called several times, as the weights also depend on the errors of the prior.
    ///
    /// The default implementation ignores the weights.
    fn fit_weighted<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                                   training_inputs: &SMatrix<SM>,
                                                                                   training_outputs: &SVector<SV>,
                                                                                   _weights: &[f64])
    {
        self.fit(training_inputs, training_outputs)
    }
}

//---------------------------------------------------------------------------------------
// FIT

/// Fits a prior, takes the noise of the samples into account if it is known.
pub(crate) fn fit_prior<P: Prior, SM: Storage<f64, Dyn, Dyn> + Clone>(prior: &mut P,
                                                                      training_inputs: &SMatrix<SM>,
                                                                      training_outputs: &DVector<f64>,
                                                                      sample_noises: Option<&DVector<f64>>)
{
    prior.fit(training_inputs, training_outputs);
    let Some(sample_noises) = sample_noises.filter(|noises| noises.iter().any(|&noise| noise != noises[0]))
    else
    {
        // All the samples have the same weight.
        return;
    };

    // The error of the prior on a sample is the sum of its noise and of the signal, which is modelled by the kernel.
    // The variance of the signal depends on the prior, and the prior depends on this variance.
    let noise_variances = sample_noises.map(|noise| noise * noise);
    let mut previous_variance = f64::INFINITY;
    for _ in 0..10
    {
        let errors = (training_outputs - prior.prior(training_inputs)).map(|error| error * error);
        let largest_error = errors.max();
        if !(largest_error > 0. && errors.iter().all(|error| error.is_finite()))
        {
            return;
        }
        let variance = signal_variance(&errors, &noise_variances, largest_error);
        if (variance - previous_variance).abs() <= 1e-3 * variance
        {
            return;
        }
        previous_variance = variance;

        let smallest = variance + noise_variances.min();
        let weights = noise_variances.map(|noise_variance| smallest / (variance + noise_variance));
        prior.fit_weighted(training_inputs, training_outputs, weights.as_slice());
    }
}

/// Estimates the variance of the signal such that the squared errors have the expected size:
/// the mean of `error / (variance + noise_variance)` is one.
fn signal_variance(errors: &DVector<f64>, noise_variances: &DVector<f64>, largest_error: f64) -> f64
{
    // The mean decreases with the variance and is at most one for the largest error.
    let (mut low, mut high) = (1e-12 * largest_error, largest_error);
    for _ in 0..50
    {
        let middle = (low * high).sqrt();
        let mean = errors.zip_map(noise_variances, |error, noise| error / (middle + noise)).mean();
        if mean > 1.
        {
            low = middle;
        }
        else
        {
            high = middle;
        }
    }
    high
}

/// Computes a weighted mean.
fn weighted_mean<S: Storage<f64, Dyn, U1>>(values: &SVector<S>, weights: &[f64]) -> f64
{
    let sum: f64 = values.iter().zip(weights).map(|(value, weight)| value * weight).sum();
    sum / weights.iter().sum::<f64>()
}

//---------------------------------------------------------------------------------------
// CLASSICAL PRIOR

/// The Zero prior.
///
/// This prior always returns zero.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct ZeroPrior {}

impl Prior for ZeroPrior
{
    fn default(_input_dimension: usize) -> Self
    {
        Self {}
    }

    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>
    {
        DVector::zeros(input.nrows())
    }
}

//-----------------------------------------------

/// The Constant prior.
///
/// This prior returns a constant.
/// It can be fitted to return the mean of the training data.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct ConstantPrior
{
    /// The value returned for all inputs.
    pub c: f64
}

impl ConstantPrior
{
    /// Constructs a new constant prior.
    pub fn new(c: f64) -> Self
    {
        Self { c }
    }
}

impl Prior for ConstantPrior
{
    fn default(_input_dimension: usize) -> Self
    {
        Self::new(0f64)
    }

    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>
    {
        DVector::from_element(input.nrows(), self.c)
    }

    /// Sets the prior to the mean of the training outputs.
    fn fit<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                  _training_inputs: &SMatrix<SM>,
                                                                  training_outputs: &SVector<SV>)
    {
        self.c = training_outputs.mean();
    }

    /// Sets the prior to the weighted mean of the training outputs.
    fn fit_weighted<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                           _training_inputs: &SMatrix<SM>,
                                                                           training_outputs: &SVector<SV>,
                                                                           weights: &[f64])
    {
        self.c = weighted_mean(training_outputs, weights);
    }
}

//-----------------------------------------------

/// The Linear prior.
///
/// This prior is a linear function of the inputs.
/// It can be fitted on the training data.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct LinearPrior
{
    /// The slope for each input dimension.
    pub weights: DVector<f64>,
    /// The value at the origin.
    pub intercept: f64
}

impl LinearPrior
{
    /// Constructs a new linear prior.
    /// It returns `input * weights + intercept`.
    pub fn new(weights: DVector<f64>, intercept: f64) -> Self
    {
        LinearPrior { weights, intercept }
    }
}

impl Prior for LinearPrior
{
    fn default(input_dimension: usize) -> Self
    {
        Self { weights: DVector::zeros(input_dimension), intercept: 0f64 }
    }

    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>
    {
        let mut result = input * &self.weights;
        result.add_scalar_mut(self.intercept);
        result
    }

    /// Performs a linear fit to set the value of the prior.
    fn fit<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                          training_inputs: &SMatrix<SM>,
                                                                          training_outputs: &SVector<SV>)
    {
        self.fit_weighted(training_inputs, training_outputs, &vec![1.; training_inputs.nrows()])
    }

    /// Performs a weighted linear fit to set the value of the prior.
    fn fit_weighted<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                                   training_inputs: &SMatrix<SM>,
                                                                                   training_outputs: &SVector<SV>,
                                                                                   weights: &[f64])
    {
        // Multiplying the rows by the square roots of the weights gives an ordinary linear fit.
        let weight_roots = DVector::from_iterator(weights.len(), weights.iter().map(|weight| weight.sqrt()));
        // Centers and scales the inputs, otherwise a slope can be lost in the rounding errors of large inputs.
        let mut inputs = training_inputs.clone_owned();
        let means = DVector::from_iterator(inputs.ncols(),
                                           inputs.column_iter()
                                                 .map(|column| weighted_mean(&column, weights)));
        let mut scales = DVector::zeros(inputs.ncols());
        for (i, mut column) in inputs.column_iter_mut().enumerate()
        {
            let is_constant = is_constant(&column);
            column.add_scalar_mut(-means[i]);
            column.component_mul_assign(&weight_roots);
            // A constant column has no influence, only its rounding errors are left.
            scales[i] = if is_constant { 0. } else { 1. / column.norm() };
            column.scale_mut(scales[i]);
        }

        let mean_output = weighted_mean(training_outputs, weights);
        self.weights = DVector::zeros(inputs.ncols());
        if !(mean_output.is_finite() && inputs.iter().all(|x| x.is_finite()))
        {
            // The SVD does not support these values, the model will report an error.
            self.intercept = f64::NAN;
            return;
        }
        if inputs.ncols() > 0
        {
            // Solve linear system using an SVD decomposition.
            let svd = inputs.svd(true, true);
            // Ignores the directions in which the inputs do not vary.
            let epsilon = 1e-12 * svd.singular_values.max();
            let outputs = training_outputs.add_scalar(-mean_output).component_mul(&weight_roots);
            let weights = svd.solve(&outputs, epsilon).expect("Linear prior fit : solve failed.");
            self.weights = weights.component_mul(&scales);
        }
        self.intercept = mean_output - self.weights.dot(&means);

        // TODO This could use a faster QR decomposition, but nalgebra cannot solve non-square systems with it
        //  (https://github.com/dimforge/nalgebra/issues/672).
    }
}
