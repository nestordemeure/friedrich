//! # Priors
//!
//! When asked to predict a value for an input that is too dissimilar to known inputs, the model returns the prior.
//! It is the *mean function* of the gaussian process.
//!
//! ```rust
//! # use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::prior::LinearPrior;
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
//! Prior | Use it for
//! ---|---
//! [`ConstantPrior`] | Most cases, this is the default. Fit it to use the mean level of the data.
//! [`LinearPrior`] | Data with a trend that continues outside of the training inputs.
//! [`ZeroPrior`] | Outputs that are already centered on zero.
//!
//! The predictions include the uncertainty of a fitted prior, a prior that you set yourself is considered to be certain.
//!
//! ## Your own priors
//!
//! Implement the [`Prior`] trait to define your own prior.
//! If it is a weighted sum of functions, list the functions and the model will find the best weights.
//! For example, this prior is a parabola:
//!
//! ```rust
//! use friedrich::gaussian_process::GaussianProcess;
//! use friedrich::prior::Prior;
//! use friedrich::SMatrix;
//! use nalgebra::{storage::Storage, DMatrix, DVector, Dyn};
//!
//! /// `a + b*x + c*x²`
//! struct Parabola
//! {
//!     weights: DVector<f64>
//! }
//!
//! impl Prior for Parabola
//! {
//!     fn prior<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> DVector<f64>
//!     {
//!         self.functions(inputs).unwrap() * &self.weights
//!     }
//!
//!     /// The columns are `1`, `x` and `x²`.
//!     fn functions<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
//!     {
//!         Some(DMatrix::from_fn(inputs.nrows(), 3, |row, i| inputs[(row, 0)].powi(i as i32)))
//!     }
//!
//!     fn set_weights(&mut self, weights: &DVector<f64>)
//!     {
//!         self.weights.copy_from(weights);
//!     }
//! }
//!
//! let training_inputs: Vec<_> = (0..20).map(|i| vec![0.1 * i as f64]).collect();
//! let training_outputs: Vec<_> = training_inputs.iter().map(|x| 1. + x[0] * x[0]).collect();
//! let gp = GaussianProcess::builder(training_inputs, training_outputs).set_prior(Parabola { weights: DVector::zeros(3) })
//!                                                                     .fit_prior()
//!                                                                     .fit_kernel()
//!                                                                     .train();
//!
//! // The model extrapolates with the parabola.
//! let prediction = gp.predict(&vec![4.]);
//! assert!((prediction - 17.).abs() < 0.1);
//! ```

use crate::algebra::{OrthonormalBasis, SMatrix, SVector};
use nalgebra::{storage::Storage, DMatrix, DVector, Dyn, U1};

//---------------------------------------------------------------------------------------
// TRAIT

/// The value that a model predicts far from its training data.
///
/// User-defined priors should implement this trait, see the [module](crate::prior) for an example.
pub trait Prior
{
    /// Takes a matrix with one input per row and returns one output per input.
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>;

    /// Optional, for a prior that is a weighted sum of functions (such as `a + b*x + c*x²`).
    /// Returns the value of each function (`1`, `x` and `x²`), one per column, for each input, one per row.
    ///
    /// The model can then fit the weights and include their uncertainty in the predictions.
    /// This is known as [universal kriging](https://en.wikipedia.org/wiki/Kriging#Universal).
    ///
    /// If you implement it, also implement [`Prior::set_weights`]. The prior must be equal to `functions * weights`: if it also has a fixed part, subtract that part from the outputs before the training. The fit panics if they are different.
    fn functions<S: Storage<f64, Dyn, Dyn>>(&self, _inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
    {
        None
    }

    /// Sets the weight of each of the [functions](Prior::functions).
    fn set_weights(&mut self, _weights: &DVector<f64>)
    {
        unimplemented!("A prior that implements `functions` should also implement `set_weights`.")
    }

    /// Fits the prior on the training data.
    ///
    /// By default, it finds the weights of the [functions](Prior::functions) with the method of [least squares](https://en.wikipedia.org/wiki/Ordinary_least_squares), or does nothing if there are none.
    /// Only implement it for a prior that is not a weighted sum of functions, its uncertainty is then not included in the predictions.
    fn fit<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                          training_inputs: &SMatrix<SM>,
                                                                          training_outputs: &SVector<SV>)
    {
        if let Some(functions) = self.functions(training_inputs)
        {
            let OrthonormalBasis { vectors, transformation } = OrthonormalBasis::new(&functions);
            // The vectors are orthogonal, thus their coefficients are independent.
            self.set_weights(&(transformation * vectors.tr_mul(training_outputs)));
        }
    }
}

//---------------------------------------------------------------------------------------
// CLASSICAL PRIOR

/// The Zero prior.
///
/// This prior always returns zero.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct ZeroPrior {}

impl Prior for ZeroPrior
{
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
#[derive(Clone, Debug, Default)]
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
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>
    {
        DVector::from_element(input.nrows(), self.c)
    }

    /// The only function is `1`.
    fn functions<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
    {
        Some(DMatrix::from_element(inputs.nrows(), 1, 1.))
    }

    fn set_weights(&mut self, weights: &DVector<f64>)
    {
        self.c = weights[0];
    }
}

//-----------------------------------------------

/// The Linear prior.
///
/// This prior is a linear function of the inputs.
/// It can be fitted on the training data, which is known as [universal kriging](https://en.wikipedia.org/wiki/Kriging#Universal).
///
/// If some inputs are linked in the training data (such as two inputs whose sum is constant), nothing is known about the inputs that break the link and the uncertainty does not reflect it.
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
    /// Constructs a linear prior that is zero until it is fitted, given the number of columns of the inputs.
    pub fn default(input_dimension: usize) -> Self
    {
        Self { weights: DVector::zeros(input_dimension), intercept: 0f64 }
    }

    /// Constructs a new linear prior.
    /// It returns `input * weights + intercept`.
    pub fn new(weights: DVector<f64>, intercept: f64) -> Self
    {
        LinearPrior { weights, intercept }
    }
}

impl Prior for LinearPrior
{
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &SMatrix<S>) -> DVector<f64>
    {
        let mut result = input * &self.weights;
        result.add_scalar_mut(self.intercept);
        result
    }

    /// The functions are `1` and each of the inputs.
    fn functions<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> Option<DMatrix<f64>>
    {
        Some(inputs.clone_owned().insert_column(0, 1.))
    }

    fn set_weights(&mut self, weights: &DVector<f64>)
    {
        self.intercept = weights[0];
        self.weights = weights.rows(1, weights.nrows() - 1).into_owned();
    }
}
