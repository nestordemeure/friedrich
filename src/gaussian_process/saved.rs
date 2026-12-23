//! Validation of the models that are loaded from a file.

use super::GaussianProcess;
use crate::algebra::serialization::{deserialize_cholesky, UnusedOption};
use crate::algebra::{EMatrix, EVector};
use crate::parameters::{kernel::Kernel, prior::Prior};
use nalgebra::{Cholesky, Dyn};

/// The fields of a `GaussianProcess`, as they are stored in a file.
#[derive(serde::Deserialize)]
pub struct SavedGaussianProcess<KernelType, PriorType>
{
    prior: PriorType,
    kernel: KernelType,
    noise: f64,
    #[serde(rename = "cholesky_epsilon", default)]
    unused_option: UnusedOption,
    training_inputs: EMatrix,
    training_outputs: EVector,
    #[serde(deserialize_with = "deserialize_cholesky")]
    covmat_cholesky: Cholesky<f64, Dyn>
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

        let weights = saved.covmat_cholesky.solve(&training_outputs);
        Ok(GaussianProcess { prior: saved.prior,
                             kernel: saved.kernel,
                             noise: saved.noise,
                             unused_option: saved.unused_option,
                             training_inputs: saved.training_inputs,
                             training_outputs: saved.training_outputs,
                             covmat_cholesky: saved.covmat_cholesky,
                             weights })
    }
}
