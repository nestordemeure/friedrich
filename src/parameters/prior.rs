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
use nalgebra::{storage::Storage, Cholesky, DMatrix, DVector, Dyn, U1};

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

    /// Optional, fits the prior with the covariance matrix of the training outputs, given by its Cholesky decomposition.
    /// It is called after `fit` and the fit of the kernel, if the samples have different known noises.
    ///
    /// The covariance contains the kernel and the noise of each sample.
    /// The best prior maximizes the likelihood, it minimizes `transpose(error) * covariance^-1 * error` where `error` is the difference between the outputs and the prior.
    /// This is known as [generalized least squares](https://en.wikipedia.org/wiki/Generalized_least_squares).
    ///
    /// The default implementation does nothing, which keeps the result of `fit`.
    fn fit_with_covariance<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                                          _training_inputs: &SMatrix<SM>,
                                                                                          _training_outputs: &SVector<SV>,
                                                                                          _covariance: &Cholesky<f64, Dyn>)
    {
    }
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
/// It can be fitted to return the mean of the training data, which is weighted if the samples have different known noises.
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

    /// Sets the prior to the mean of the training outputs, weighted by the inverse of their covariance.
    fn fit_with_covariance<SM: Storage<f64, Dyn, Dyn>, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                                  _training_inputs: &SMatrix<SM>,
                                                                                  training_outputs: &SVector<SV>,
                                                                                  covariance: &Cholesky<f64,
                                                                                            Dyn>)
    {
        // formula: transpose(1) * K^-1 * output / transpose(1) * K^-1 * 1
        let weights = covariance.solve(&DVector::from_element(training_outputs.nrows(), 1.));
        self.c = weights.dot(training_outputs) / weights.sum();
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

/// Centers and scales each column, otherwise a slope can be lost in the rounding errors of large inputs.
/// Returns the new columns, the means that were subtracted and the scales by which the columns were multiplied.
fn center_and_scale<S: Storage<f64, Dyn, Dyn>>(inputs: &SMatrix<S>)
                                               -> (DMatrix<f64>, DVector<f64>, DVector<f64>)
{
    let mut inputs = inputs.clone_owned();
    let means = DVector::from_iterator(inputs.ncols(), inputs.column_iter().map(|column| column.mean()));
    let mut scales = DVector::zeros(inputs.ncols());
    for (i, mut column) in inputs.column_iter_mut().enumerate()
    {
        let is_constant = is_constant(&column);
        column.add_scalar_mut(-means[i]);
        // A constant column has no influence, only its rounding errors are left.
        scales[i] = if is_constant { 0. } else { 1. / column.norm() };
        column.scale_mut(scales[i]);
    }
    (inputs, means, scales)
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
        let (inputs, means, scales) = center_and_scale(training_inputs);

        let mean_output = training_outputs.mean();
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
            let outputs = training_outputs.add_scalar(-mean_output);
            let weights = svd.solve(&outputs, epsilon).expect("Linear prior fit : solve failed.");
            self.weights = weights.component_mul(&scales);
        }
        self.intercept = mean_output - self.weights.dot(&means);

        // TODO This could use a faster QR decomposition, but nalgebra cannot solve non-square systems with it
        //  (https://github.com/dimforge/nalgebra/issues/672).
    }
    /// Performs a generalized linear fit to set the value of the prior.
    fn fit_with_covariance<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                                          training_inputs: &SMatrix<SM>,
                                                                                          training_outputs: &SVector<SV>,
                                                                                          covariance: &Cholesky<f64, Dyn>)
    {
        let (inputs, means, scales) = center_and_scale(training_inputs);
        // The first column is the constant term, with the same norm as the others.
        let scale = 1. / (inputs.nrows() as f64).sqrt();
        let inputs = inputs.insert_column(0, scale);

        // The errors are independent, with the same variance, once multiplied by l^-1 where covariance = l * transpose(l)
        let l = covariance.l_dirty();
        let solve = "The covariance matrix is singular.";
        let inputs = l.solve_lower_triangular(&inputs).expect(solve);
        let outputs = l.solve_lower_triangular(training_outputs).expect(solve);
        if !(outputs.iter().all(|y| y.is_finite()) && inputs.iter().all(|x| x.is_finite()))
        {
            // The SVD does not support these values, the model will report an error.
            self.intercept = f64::NAN;
            return;
        }

        // Ignores the directions in which the inputs do not vary.
        let svd = inputs.svd(true, true);
        let epsilon = 1e-12 * svd.singular_values.max();
        let weights = svd.solve(&outputs, epsilon).expect("Linear prior fit : solve failed.");
        self.weights = weights.rows(1, scales.nrows()).component_mul(&scales);
        self.intercept = weights[0] * scale - self.weights.dot(&means);
    }
}
