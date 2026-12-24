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
    #[doc(hidden)]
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

/// The directions in which some inputs vary.
struct Directions
{
    /// One direction per column, they are orthogonal and have a norm of one.
    basis: DMatrix<f64>,
    /// Converts the coefficients of the directions to the weights of the inputs.
    to_weights: DMatrix<f64>,
    /// The mean of each input.
    means: DVector<f64>
}

impl Directions
{
    /// Uses a singular value decomposition: inputs - means = basis * singular values * transpose(v)
    fn new<S: Storage<f64, Dyn, Dyn>>(inputs: &SMatrix<S>) -> Self
    {
        // Centers and scales the inputs, otherwise a slope can be lost in the rounding errors of large inputs.
        let mut values = inputs.clone_owned();
        let (nb_samples, nb_columns) = values.shape();
        let means = DVector::from_iterator(nb_columns, values.column_iter().map(|column| column.mean()));
        let mut scales = DVector::zeros(nb_columns);
        let mut rounding_errors = DVector::zeros(nb_columns);
        for (i, mut column) in values.column_iter_mut().enumerate()
        {
            let is_constant = is_constant(&column);
            let rounding_error = f64::EPSILON * column.amax() * (nb_samples as f64).sqrt();
            column.add_scalar_mut(-means[i]);
            // Removes the rounding error of the mean, otherwise it looks like a direction if the columns are linked.
            let mean_error = column.mean();
            column.add_scalar_mut(-mean_error);
            // A constant column has no influence, only its rounding errors are left.
            scales[i] = if is_constant { 0. } else { 1. / column.norm() };
            column.scale_mut(scales[i]);
            rounding_errors[i] = rounding_error * scales[i];
        }

        let v = orthogonalize_columns(&mut values);
        let singular_values: Vec<_> = values.column_iter().map(|column| column.norm()).collect();
        let largest = singular_values.iter().copied().fold(0., f64::max);
        // Ignores the directions that only contain rounding errors.
        let errors = v.abs().tr_mul(&rounding_errors);
        let mut order: Vec<_> =
            (0..values.ncols()).filter(|&i| singular_values[i] > errors[i].max(1e-12 * largest)).collect();
        // There is one direction less than the number of samples, as the inputs are centered.
        order.sort_by(|&i, &j| singular_values[j].total_cmp(&singular_values[i]));
        order.truncate(nb_samples.saturating_sub(1));

        let basis = DMatrix::from_fn(nb_samples, order.len(), |row, i| {
            values[(row, order[i])] / singular_values[order[i]]
        });
        let to_weights = DMatrix::from_fn(nb_columns, order.len(), |row, i| {
            scales[row] * v[(row, order[i])] / singular_values[order[i]]
        });
        Directions { basis, to_weights, means }
    }
}

/// Multiplies a matrix by a rotation `v` that makes its columns orthogonal, returns `v`.
///
/// This is the [one-sided Jacobi algorithm](https://en.wikipedia.org/wiki/Singular_value_decomposition#One-sided_Jacobi_algorithm).
/// If there are more columns than rows, the result has as many columns as rows.
///
/// We do not use the decomposition of nalgebra, as it can be wrong for small matrices.
fn orthogonalize_columns(matrix: &mut DMatrix<f64>) -> DMatrix<f64>
{
    let nb_columns = matrix.ncols();
    if nb_columns > matrix.nrows()
    {
        // transpose(matrix) = q * r, thus we only need the decomposition of transpose(r), which is smaller.
        let qr = matrix.transpose().qr();
        *matrix = qr.r().transpose();
        return qr.q() * orthogonalize_columns(matrix);
    }
    let mut v = DMatrix::identity(nb_columns, nb_columns);
    // A column that is smaller than this only contains rounding errors, it would never be orthogonal.
    let negligible = (4. * f64::EPSILON).powi(2) * matrix.norm_squared();
    // It usually converges in about ten iterations.
    for _ in 0..50
    {
        let mut is_orthogonal = true;
        for i in 0..nb_columns
        {
            for j in (i + 1)..nb_columns
            {
                let (norm_i, norm_j) = (matrix.column(i).norm_squared(), matrix.column(j).norm_squared());
                let product = matrix.column(i).dot(&matrix.column(j));
                if product.abs() <= f64::EPSILON * (norm_i * norm_j).sqrt()
                   || norm_i.min(norm_j) <= negligible
                {
                    continue;
                }
                is_orthogonal = false;
                let zeta = (norm_j - norm_i) / (2. * product);
                let tangent = zeta.signum() / (zeta.abs() + zeta.hypot(1.));
                let cosine = 1. / tangent.hypot(1.);
                let sine = cosine * tangent;
                for m in [&mut *matrix, &mut v]
                {
                    for row in 0..m.nrows()
                    {
                        let (a, b) = (m[(row, i)], m[(row, j)]);
                        m[(row, i)] = cosine * a - sine * b;
                        m[(row, j)] = sine * a + cosine * b;
                    }
                }
            }
        }
        if is_orthogonal
        {
            break;
        }
    }
    v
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
        let Directions { basis, to_weights, means } = Directions::new(training_inputs);
        let mean_output = training_outputs.mean();
        // The directions are orthogonal, thus their coefficients are independent.
        self.weights = to_weights * basis.tr_mul(&training_outputs.add_scalar(-mean_output));
        self.intercept = mean_output - self.weights.dot(&means);
    }

    /// Performs a generalized linear fit to set the value of the prior.
    fn fit_with_covariance<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                                          training_inputs: &SMatrix<SM>,
                                                                                          training_outputs: &SVector<SV>,
                                                                                          covariance: &Cholesky<f64, Dyn>)
    {
        // The directions must be found before the multiplication by the covariance, which increases the rounding errors.
        let Directions { basis, to_weights, means } = Directions::new(training_inputs);
        // The first column is the constant term.
        let constant = 1. / (basis.nrows() as f64).sqrt();
        let basis = basis.insert_column(0, constant);

        // The errors are independent, with the same variance, once multiplied by l^-1 where covariance = l * transpose(l)
        let l = covariance.l_dirty();
        let singular = "The covariance matrix is singular.";
        let qr = l.solve_lower_triangular(&basis).expect(singular).qr();
        let outputs = l.solve_lower_triangular(training_outputs).expect(singular);
        let Some(coefficients) = qr.r().solve_upper_triangular(&qr.q().tr_mul(&outputs))
        else
        {
            // The inputs are not finite, the model will report an error.
            self.intercept = f64::NAN;
            return;
        };
        self.weights = to_weights * coefficients.rows(1, coefficients.nrows() - 1);
        self.intercept = coefficients[0] * constant - self.weights.dot(&means);
    }
}
