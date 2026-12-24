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
//!                                                                     .fit_kernel()
//!                                                                     .train();
//!
//! // The fitted parameters are public.
//! println!("slope: {}, intercept: {}", gp.prior().weights[0], gp.prior().intercept);
//! ```
//!
//! The process is trained on the residual of the prior, a good prior can thus significantly improve the precision of the model.
//! It can be a constant but also a polynomial or any model of the data.
//!
//! The uncertainty of a fitted prior is included in the predictions, a prior that you set yourself is considered to be certain.
//!
//! # User-defined priors
//!
//! Implement the [`Prior`] trait to define your own prior.
//! For example, this one is a parabola:
//!
//! ```rust
//! use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::prior::Prior;
//! use friedrich::{SMatrix, SVector};
//! use nalgebra::{storage::Storage, DMatrix, DVector, Dyn, U1};
//!
//! /// `a + b*x + c*x²`
//! struct Parabola
//! {
//!     weights: DVector<f64>
//! }
//!
//! impl Prior for Parabola
//! {
//!     fn default(_input_dimension: usize) -> Self
//!     {
//!         Parabola { weights: DVector::zeros(3) }
//!     }
//!
//!     fn prior<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> DVector<f64>
//!     {
//!         self.functions(inputs).unwrap() * &self.weights
//!     }
//!
//!     // The last two methods are optional.
//!
//!     /// Uses the method of least squares.
//!     fn fit<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
//!                                                                           inputs: &SMatrix<SM>,
//!                                                                           outputs: &SVector<SV>)
//!     {
//!         let functions = self.functions(inputs).unwrap();
//!         if let Some(cholesky) = functions.tr_mul(&functions).cholesky()
//!         {
//!             self.weights = cholesky.solve(&functions.tr_mul(outputs));
//!         }
//!     }
//!
//!     /// The columns are `1`, `x` and `x²`.
//!     fn functions<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
//!     {
//!         Some(DMatrix::from_fn(inputs.nrows(), 3, |row, i| inputs[(row, 0)].powi(i as i32)))
//!     }
//! }
//!
//! let training_inputs: Vec<_> = (0..20).map(|i| vec![0.1 * i as f64]).collect();
//! let training_outputs: Vec<_> = training_inputs.iter().map(|x| 1. + x[0] * x[0] + 0.1 * (9. * x[0]).sin()).collect();
//! let gp = GaussianProcess::builder(training_inputs, training_outputs).set_prior(<Parabola as Prior>::default(1))
//!                                                                     .fit_prior()
//!                                                                     .fit_kernel()
//!                                                                     .train();
//!
//! // The model extrapolates with the parabola.
//! let prediction = gp.predict(&vec![4.]);
//! assert!((prediction - 17.).abs() < 1.5);
//! ```

use crate::algebra::{OrthonormalBasis, SMatrix, SVector};
use nalgebra::{storage::Storage, DMatrix, DVector, Dyn, U1};

//---------------------------------------------------------------------------------------
// TRAIT

/// The Prior trait.
///
/// User-defined priors should implement this trait, see the [module](crate::prior) for an example.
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

    /// Optional, implement it if `fit` finds the best weights for a sum of functions (such as `a + b*x + c*x²`).
    /// Returns the value of each function (`1`, `x` and `x²`), one per column, for each input, one per row.
    ///
    /// The model then uses it to improve the fit and to include the uncertainty of the prior in the predictions.
    /// This is known as [universal kriging](https://en.wikipedia.org/wiki/Kriging#Universal).
    ///
    /// If the outputs are exactly such a sum, `fit` must find it, which is the case of a least squares fit.
    fn functions<S: Storage<f64, Dyn, Dyn>>(&self, _inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
    {
        None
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
/// It can be fitted on the training data, which is known as [ordinary kriging](https://en.wikipedia.org/wiki/Kriging#Ordinary_kriging).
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

    /// The only function is `1`.
    fn functions<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
    {
        Some(DMatrix::from_element(inputs.nrows(), 1, 1.))
    }
}

//-----------------------------------------------

/// The Linear prior.
///
/// This prior is a linear function of the inputs.
/// It can be fitted on the training data, which is known as [universal kriging](https://en.wikipedia.org/wiki/Kriging#Universal).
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

    /// Sets the prior to the line that is the closest to the training outputs, with the method of [least squares](https://en.wikipedia.org/wiki/Ordinary_least_squares).
    fn fit<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                          training_inputs: &SMatrix<SM>,
                                                                          training_outputs: &SVector<SV>)
    {
        let functions = training_inputs.clone_owned().insert_column(0, 1.);
        let OrthonormalBasis { vectors, transformation } = OrthonormalBasis::new(&functions);
        let mean = training_outputs.mean();
        // The vectors are orthogonal, thus their coefficients are independent.
        let weights = transformation * vectors.tr_mul(&training_outputs.add_scalar(-mean));
        self.intercept = mean + weights[0];
        self.weights = weights.remove_row(0);
    }

    /// The functions are `1` and each of the inputs.
    fn functions<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
    {
        Some(inputs.clone_owned().insert_column(0, 1.))
    }
}
