use crate::algebra::make_cholesky;
use crate::conversion::Input;
use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};
use rand_distr::StandardNormal;
use std::marker::PhantomData;

/// A multivariate normal distribution.
///
/// This type is meant to be produced by the [`GaussianProcess::sample_at`](super::GaussianProcess::sample_at) method
/// and is used to sample the process at a given point or set of points:
///
/// ```rust
/// # use friedrich::gaussian_process::GaussianProcess;
/// // Trains a model.
/// let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
/// let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
/// let gp = GaussianProcess::default(training_inputs, training_outputs);
///
/// // Computes the distribution at some new coordinates.
/// let new_inputs = vec![vec![1.], vec![2.]];
/// let sampler = gp.sample_at(&new_inputs);
///
/// // Samples from the distribution.
/// let mut rng = rand::rng();
/// println!("samples a vector : {:?}", sampler.sample(&mut rng));
/// ```
///
/// Note that the output type is a function of the input of `sample_at`, the method can be used on a vector of vectors as well as a single row:
///
/// ```rust
/// # use friedrich::gaussian_process::GaussianProcess;
/// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
/// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
/// # let gp = GaussianProcess::default(training_inputs, training_outputs);
/// // Computes the distribution at some new coordinate.
/// let new_input = vec![1.];
/// let sampler = gp.sample_at(&new_input);
///
/// // Samples from the distribution.
/// let mut rng = rand::rng();
/// println!("samples a value : {}", sampler.sample(&mut rng));
/// ```
#[derive(Clone, Debug)]
pub struct MultivariateNormal<T: Input>
{
    mean: DVector<f64>,
    /// Matrix whose product with its transpose is the covariance.
    covariance_root: DMatrix<f64>,
    input_type: PhantomData<T>
}

impl<T: Input> MultivariateNormal<T>
{
    /// Constructs a new multivariate normal distribution with the given parameters.
    ///
    /// Panics if the covariance is not a covariance matrix or contains values that are not finite.
    pub fn new(mean: DVector<f64>, covariance: DMatrix<f64>) -> Self
    {
        let variances = covariance.diagonal();
        // The Cholesky decomposition does not support a matrix full of zeros, which is its own decomposition.
        let is_certain = covariance.iter().all(|&c| c == 0.);
        let covariance_root = if is_certain
        {
            covariance
        }
        else
        {
            make_cholesky(covariance, &variances).expect("MultivariateNormal: Cholesky decomposition failed!")
                                                 .unpack()
        };
        MultivariateNormal { mean, covariance_root, input_type: PhantomData }
    }

    /// Same as `new` for a covariance that is the difference of larger values, its rounding errors can be large.
    /// `variances` gives the scale of those values.
    pub(super) fn with_variances(mean: DVector<f64>,
                                 covariance: DMatrix<f64>,
                                 variances: &DVector<f64>)
                                 -> Self
    {
        assert!(covariance.iter().all(|c| c.is_finite()),
                "MultivariateNormal: the covariance is not finite!");
        // A jitter that is small for `variances` can still be large for the covariance.
        let is_jitter_negligible = |root: &DMatrix<f64>| {
            root.row_iter()
                .zip(covariance.diagonal().iter())
                .all(|(row, variance)| row.norm_squared() <= 1.01 * variance)
        };
        let cholesky_root = make_cholesky(covariance.clone(), variances).ok().map(|c| c.unpack());
        let covariance_root =
            cholesky_root.filter(is_jitter_negligible).unwrap_or_else(|| {
                                                          // Slower, ignores the negative eigenvalues, which come from the rounding errors.
                                                          let eigen = covariance.symmetric_eigen();
                                                          let deviations =
                                                              eigen.eigenvalues
                                                                   .map(|value| value.max(0.).sqrt());
                                                          eigen.eigenvectors
                                                          * DMatrix::from_diagonal(&deviations)
                                                      });
        MultivariateNormal { mean, covariance_root, input_type: PhantomData }
    }

    /// Returns the mean of the distribution.
    pub fn mean(&self) -> T::OutVector
    {
        T::from_dvector(&self.mean)
    }

    /// Samples from the distribution using the given random number generator.
    pub fn sample<RNG: Rng>(&self, rng: &mut RNG) -> T::OutVector
    {
        let normal = DVector::from_fn(self.mean.nrows(), |_, _| rng.sample(StandardNormal));
        let sample = &self.mean + &self.covariance_root * normal;
        T::from_dvector(&sample)
    }
}
