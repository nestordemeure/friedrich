//! Parameter optimization.
//!
//! The fit of the parameters is done by gradient descent (using the ADAM algorithm) on the gradient of the marginal log-likelihood
//! (which let us use all the data without bothering with cross-validation).
//!
//! If the kernel can be rescaled, we use ideas from [Fast methods for training Gaussian processes on large datasets](https://arxiv.org/pdf/1604.01250.pdf)
//! to rescale the kernel at each step with the optimal magnitude which has the effect of fitting the noise without computing its gradient.
//!
//! Otherwise we fit the noise in log-scale as its magnitude matters more than its precise value.

use chrono::{Duration, Utc};
use nalgebra::{DMatrix, DVector};

use super::GaussianProcess;
use crate::algebra::CholeskyError;
use crate::parameters::{kernel::Kernel, prior::Prior};

impl<KernelType: Kernel, PriorType: Prior> GaussianProcess<KernelType, PriorType>
{
    /// Computes the gradient of the marginal likelihood for each kernel parameter.
    ///
    /// `scale` is the optimal scale of the covariance matrix, 1 if it is not rescaled.
    fn gradient_marginal_likelihood(&self,
                                    cov_inv: &DMatrix<f64>,
                                    alpha: &DVector<f64>,
                                    scale: f64)
                                    -> Vec<f64>
    {
        // formula: 1/2 ( transpose(alpha) * dp * alpha / scale - trace(K^-1 * dp) )
        // K = cov(train,train)
        // alpha = K^-1 * output
        // dp = gradient(K, parameter)
        //
        // This is the sum of the coefficients of 1/2 ( alpha * transpose(alpha) / scale - K^-1 ) * dp
        let mut results = vec![0.; self.kernel.nb_parameters()];
        let inputs = self.training_inputs.as_matrix();
        for (col, x) in inputs.row_iter().enumerate()
        {
            for (row, y) in inputs.row_iter().enumerate().skip(col)
            {
                let mut weight = alpha[row] * alpha[col] / scale - cov_inv[(row, col)];
                if row == col
                {
                    // The other coefficients are present two times, as the matrix is symmetric.
                    weight /= 2.;
                }
                for (result, gradient) in results.iter_mut().zip(self.kernel.gradient(&x, &y))
                {
                    *result += weight * gradient;
                }
            }
        }
        results
    }

    /// Fit parameters using a gradient descent algorithm.
    ///
    /// Runs for a maximum of `max_iter` iterations (100 is a good default value).
    /// Stops prematurely if all the components of the gradient go below `convergence_fraction` time the value of their respectively parameter (0.05 is a good default value).
    /// Stops prematurely if the runtime exceeds `max_time`.
    ///
    /// If the kernel is scalable, the kernel and the noise are rescaled at each step using the optimal magnitude.
    /// Otherwise, the `noise` parameter is fitted in log-scale as its magnitude matters more than its precise value.
    ///
    /// The model ends with the parameters that had the best likelihood, even after an error.
    pub(super) fn optimize_parameters(&mut self,
                                      max_iter: usize,
                                      convergence_fraction: f64,
                                      max_time: Duration)
                                      -> Result<(), CholeskyError>
    {
        // use the ADAM gradient descent algorithm
        // see [optimizing-gradient-descent](https://ruder.io/optimizing-gradient-descent/)
        // for a good point on current gradient descent algorithms

        // Constant parameters.
        let beta1 = 0.9;
        let beta2 = 0.999;
        let epsilon = 1e-8;
        let learning_rate = 0.1;

        // A known noise must not be rescaled.
        let is_scalable = self.kernel.is_scalable() && self.sample_noises.is_none();
        let noise_index = self.kernel.nb_parameters();
        let mut parameters: Vec<_> = self.kernel
                                         .get_parameters()
                                         .iter()
                                         .map(|&p| if p == 0. { epsilon } else { p }) // Insures no parameter is 0 (which would block the algorithm).
                                         .collect();
        if !is_scalable
        {
            parameters.push(self.noise.ln()); // Adds noise in log-space.
        }
        let mut mean_grad = vec![0.; parameters.len()];
        let mut var_grad = vec![0.; parameters.len()];

        // The descent is not monotonic, thus we keep the best model.
        let mut best_likelihood = self.likelihood();
        let mut best_parameters = self.kernel.get_parameters();
        let mut best_noise = self.noise;
        let mut best_cholesky = self.covmat_cholesky.clone();
        let mut result = Ok(());

        let time_start = Utc::now();
        for i in 1..=max_iter
        {
            let cov_inv = self.covmat_cholesky.inverse();
            let training_outputs = self.training_outputs.as_vector();
            let alpha = &cov_inv * training_outputs;

            // Optimal scale for the kernel and noise : transpose(output) * K^-1 * output / n
            // See [Fast methods for training Gaussian processes on large datasets](https://arxiv.org/pdf/1604.01250.pdf)
            let scale = if is_scalable { training_outputs.dot(&alpha) / (alpha.nrows() as f64) } else { 1. };
            if scale <= 0.
            {
                // The prior fits the data perfectly.
                break;
            }

            let mut gradients = self.gradient_marginal_likelihood(&cov_inv, &alpha, scale);
            if !is_scalable
            {
                // gradient(K, log(noise)) = 2*noise²*Id
                gradients.push(self.noise * self.noise * (alpha.norm_squared() - cov_inv.trace()));
            }

            let mut had_significant_progress = false;
            for p in 0..parameters.len()
            {
                mean_grad[p] = beta1 * mean_grad[p] + (1. - beta1) * gradients[p];
                var_grad[p] = beta2 * var_grad[p] + (1. - beta2) * gradients[p].powi(2);
                let bias_corrected_mean = mean_grad[p] / (1. - beta1.powi(i as i32));
                let bias_corrected_variance = var_grad[p] / (1. - beta2.powi(i as i32));
                let delta = learning_rate * bias_corrected_mean / (bias_corrected_variance.sqrt() + epsilon);
                had_significant_progress |= delta.abs() > convergence_fraction;
                // Steps are relative to the magnitude of the parameter.
                // The noise is in log-space, where a constant step is already relative.
                let magnitude = if p == noise_index { 1. } else { parameters[p].abs() };
                parameters[p] += delta * magnitude;
            }

            // Sets parameters.
            self.kernel.set_parameters(&parameters[..noise_index]);
            if is_scalable
            {
                self.kernel.rescale(scale);
                self.noise *= scale.sqrt(); // The scale applies to the variance, the noise is a standard deviation.
                parameters = self.kernel.get_parameters(); // Get parameters back as they have been rescaled.
            }
            else
            {
                self.noise = parameters[noise_index].exp(); // Gets out of log-space.
            }

            // Fits model.
            result = self.retrain();
            if result.is_err()
            {
                break;
            }
            let likelihood = self.likelihood();
            if likelihood > best_likelihood
            {
                best_likelihood = likelihood;
                best_parameters = self.kernel.get_parameters();
                best_noise = self.noise;
                best_cholesky.clone_from(&self.covmat_cholesky);
            }

            if (!had_significant_progress) || (Utc::now().signed_duration_since(time_start) > max_time)
            {
                break;
            };
        }

        self.kernel.set_parameters(&best_parameters);
        self.noise = best_noise;
        self.covmat_cholesky = best_cholesky;
        result
    }
}
