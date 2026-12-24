//! Validation of the models that are loaded from a file.

use super::GaussianProcess;
use crate::algebra::serialization::{deserialize_cholesky, deserialize_last_flag, deserialize_sample_noises};
use crate::algebra::{EMatrix, EVector};
use crate::parameters::{kernel::Kernel, prior::Prior};
use nalgebra::{Cholesky, DVector, Dyn};

/// The fields of a `GaussianProcess`, as they are stored in a file.
#[derive(serde::Deserialize)]
pub struct SavedGaussianProcess<KernelType, PriorType>
{
    prior: PriorType,
    kernel: KernelType,
    noise: f64,
    #[serde(alias = "cholesky_epsilon", default, deserialize_with = "deserialize_sample_noises")]
    sample_noises: Option<DVector<f64>>,
    training_inputs: EMatrix,
    training_outputs: EVector,
    #[serde(deserialize_with = "deserialize_cholesky")]
    covmat_cholesky: Cholesky<f64, Dyn>,
    #[serde(default, deserialize_with = "deserialize_last_flag")]
    is_prior_fitted: bool
}

impl<KernelType: Kernel, PriorType: Prior> TryFrom<SavedGaussianProcess<KernelType, PriorType>>
    for GaussianProcess<KernelType, PriorType>
{
    type Error = &'static str;

    fn try_from(saved: SavedGaussianProcess<KernelType, PriorType>) -> Result<Self, Self::Error>
    {
        if !(saved.training_inputs.is_valid() && saved.training_outputs.is_valid())
        {
            return Err("the training data is incomplete");
        }
        let training_outputs = saved.training_outputs.as_vector();
        let nb_samples = training_outputs.nrows();
        let cholesky = saved.covmat_cholesky.l_dirty();
        if saved.training_inputs.as_matrix().nrows() != nb_samples
           || cholesky.shape() != (nb_samples, nb_samples)
        {
            return Err("the training data and the covariance matrix have different sizes");
        }
        if !cholesky.diagonal().iter().all(|&d| d.is_finite() && d > 0.)
        {
            return Err("the covariance matrix is not valid");
        }

        if saved.sample_noises.as_ref().is_some_and(|noises| noises.nrows() != nb_samples)
        {
            return Err("the training data and the noise of the samples have different sizes");
        }

        let mut gp = GaussianProcess { prior: saved.prior,
                                       kernel: saved.kernel,
                                       noise: saved.noise,
                                       sample_noises: saved.sample_noises,
                                       training_inputs: saved.training_inputs,
                                       training_outputs: saved.training_outputs,
                                       covmat_cholesky: saved.covmat_cholesky,
                                       weights: DVector::zeros(0),
                                       reference_covariances: DVector::zeros(0),
                                       is_prior_fitted: saved.is_prior_fitted,
                                       fitted_prior: None };
        // A jitter on the first sample is not compatible with `Reduction`.
        let variance = gp.reduction().standard_deviation().powi(2);
        let first_pivot = gp.covmat_cholesky.l_dirty()[(0, 0)].powi(2);
        if gp.reduction().nb_steps() > 0 && (first_pivot - variance).abs() > 1e-14 * variance
        {
            gp.covmat_cholesky = gp.make_cholesky().map_err(|_| "the covariance matrix is not valid")?;
        }
        // Computes the values that are not in the file.
        gp.update_weights();
        let basis = gp.prior_basis().map_err(|_| "the functions of the prior are not finite")?;
        gp.fitted_prior = basis.map(|basis| gp.make_fitted_prior(&basis));
        Ok(gp)
    }
}
