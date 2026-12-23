//! Parameter optimization.
//!
//! The fit maximizes the marginal log-likelihood of the parameters (which lets us use all the data without bothering with cross-validation).
//!
//! We use a second order method: the curvature of the likelihood gives the size and the direction of each step.
//! The exact curvature requires the second derivatives of the kernel.
//! Instead, we use the *average information* which only requires its gradient, see [Average Information REML](https://doi.org/10.2307/2533274).
//!
//! The parameters are fitted in log-scale as their magnitude matters more than their precise value.
//! The exceptions are the parameters that are zero or that can change sign.

use chrono::{Duration, Utc};
use nalgebra::{DMatrix, DVector};

use super::GaussianProcess;
use crate::algebra::{inverse_cholesky, output_variance, CholeskyError};
use crate::parameters::{kernel::Kernel, prior::Prior};

/// Computes the step that maximizes a quadratic approximation of the likelihood, reduced by a damping.
/// Returns an error if a value is not finite.
fn damped_step(gradient: &DVector<f64>,
               curvature: &DMatrix<f64>,
               damping: f64)
               -> Result<DVector<f64>, CholeskyError>
{
    let damped_curvature =
        curvature + DMatrix::from_diagonal_element(gradient.len(), gradient.len(), damping);
    let step = damped_curvature.cholesky().ok_or(CholeskyError)?.solve(gradient);
    if step.iter().all(|s| s.is_finite()) { Ok(step) } else { Err(CholeskyError) }
}

impl<KernelType: Kernel, PriorType: Prior> GaussianProcess<KernelType, PriorType>
{
    /// Can the fit change the sign of a parameter? The last one is the noise.
    fn can_change_sign(&self, index: usize) -> bool
    {
        index < self.kernel.nb_parameters() && self.kernel.can_change_sign(index)
    }

    /// Is the parameter fitted in a linear scale?
    fn is_linear(&self, index: usize, parameter: f64) -> bool
    {
        parameter == 0. || self.can_change_sign(index)
    }

    /// Computes the gradient of the marginal log-likelihood and its curvature, for a step on each parameter.
    ///
    /// The last parameter is the noise.
    /// Also returns the derivative of each parameter for its step.
    fn likelihood_derivatives(&self, parameters: &[f64]) -> (DVector<f64>, DMatrix<f64>, Vec<f64>)
    {
        // formulas:
        // gradient(i) = 1/2 ( transpose(alpha) * dp_i * alpha - trace(K^-1 * dp_i) )
        // curvature(i,j) = 1/2 transpose(dp_i * alpha) * K^-1 * (dp_j * alpha)
        // K = cov(train,train)
        // alpha = K^-1 * output
        // dp_i = gradient(K, step on parameter i)
        let cov_inv = inverse_cholesky(&self.covmat_cholesky);
        let alpha = self.covmat_cholesky.solve(&self.training_outputs.as_vector());
        // Derivative of each parameter for its step.
        let mut scales: Vec<_> =
            parameters.iter()
                      .enumerate()
                      .map(|(p, &parameter)| if self.is_linear(p, parameter) { 1. } else { parameter })
                      .collect();

        // We only store dp_i * alpha and trace(K^-1 * dp_i), as the dp_i matrices would use a lot of memory.
        let mut products = DMatrix::<f64>::zeros(alpha.nrows(), parameters.len());
        let mut traces = DVector::<f64>::zeros(parameters.len());
        let inputs = self.training_inputs.as_matrix();
        for (col, x) in inputs.row_iter().enumerate()
        {
            for (row, y) in inputs.row_iter().enumerate().skip(col)
            {
                for (p, gradient) in self.kernel.gradient(&x, &y).into_iter().enumerate()
                {
                    let gradient = gradient * scales[p];
                    products[(row, p)] += gradient * alpha[col];
                    traces[p] += gradient * cov_inv[(row, col)];
                    if row != col
                    {
                        // This coefficient is present two times, as the matrix is symmetric.
                        products[(col, p)] += gradient * alpha[row];
                        traces[p] += gradient * cov_inv[(row, col)];
                    }
                }
            }
        }

        // gradient(K, log(noise)) = 2*noise²*Id
        let noise_index = self.kernel.nb_parameters();
        let noise_gradient = 2. * self.noise * self.noise;
        products.set_column(noise_index, &(&alpha * noise_gradient));
        traces[noise_index] = cov_inv.trace() * noise_gradient;

        let mut gradient = (products.tr_mul(&alpha) - traces) / 2.;
        for (p, &parameter) in parameters.iter().enumerate()
        {
            // Zero is the lower bound of most parameters, thus it can only increase.
            if parameter == 0. && gradient[p] < 0. && !self.can_change_sign(p)
            {
                gradient[p] = 0.;
                products.column_mut(p).fill(0.);
            }
        }

        let mut curvature = products.tr_mul(&self.covmat_cholesky.solve(&products)) / 2.;

        // The curvature gives the scale of the parameters that are not in log-scale.
        for (p, &parameter) in parameters.iter().enumerate()
        {
            if self.is_linear(p, parameter) && curvature[(p, p)].is_normal()
            {
                let scale = curvature[(p, p)].sqrt().recip().max(parameter.abs());
                scales[p] = scale;
                gradient[p] *= scale;
                curvature.row_mut(p).scale_mut(scale);
                curvature.column_mut(p).scale_mut(scale);
            }
        }
        (gradient, curvature, scales)
    }

    /// Returns the parameters of the kernel followed by the noise.
    fn get_all_parameters(&self) -> Vec<f64>
    {
        let mut parameters = self.kernel.get_parameters();
        parameters.push(self.noise);
        parameters
    }

    /// Returns false if the outputs show that the kernel is not a valid covariance for the current parameters.
    /// The likelihood can then be high while the predictions are wrong.
    fn is_covariance_valid(&self) -> bool
    {
        // The eigenvalues of a valid covariance matrix are at least equal to the variance of the noise,
        // thus noise² * norm(K^-1 * output)² <= transpose(output) * K^-1 * output
        let minimum_noise = self.sample_noises.as_ref().map_or(0., |noises| noises.min());
        let noise_variance = self.noise.powi(2) + minimum_noise.powi(2);
        let outputs = self.training_outputs.as_vector();
        let alpha = self.covmat_cholesky.solve(&outputs);
        // Both sides are equal for some valid kernels, the margin is for the rounding errors.
        noise_variance * alpha.norm_squared() <= 1.5 * outputs.dot(&alpha)
    }

    /// Switches to new parameters, the last one is the noise, if they improve the likelihood.
    /// Returns the new likelihood or `None`, the model is then unchanged.
    fn try_improve(&mut self, new_parameters: &[f64], likelihood: f64) -> Option<f64>
    {
        let previous_parameters = self.get_all_parameters();
        let previous_cholesky = self.covmat_cholesky.clone();
        let was_valid = self.is_covariance_valid();
        let noise_index = self.kernel.nb_parameters();

        self.kernel.set_parameters(&new_parameters[..noise_index]);
        self.noise = new_parameters[noise_index];
        let is_usable = self.retrain().is_ok() && (!was_valid || self.is_covariance_valid());
        let new_likelihood = is_usable.then(|| self.likelihood()).filter(|&l| l > likelihood);
        if new_likelihood.is_none()
        {
            self.kernel.set_parameters(&previous_parameters[..noise_index]);
            self.noise = previous_parameters[noise_index];
            self.covmat_cholesky = previous_cholesky;
        }
        new_likelihood
    }

    /// Multiplies the covariance matrix by the scale that has the best likelihood, if the kernel can be rescaled.
    /// Returns the new likelihood.
    ///
    /// See [Fast methods for training Gaussian processes on large datasets](https://arxiv.org/pdf/1604.01250.pdf).
    fn rescale_covariance(&mut self, likelihood: f64) -> f64
    {
        // A known noise must not be rescaled.
        if !self.kernel.is_scalable() || self.sample_noises.is_some()
        {
            return likelihood;
        }
        // formula: transpose(output) * K^-1 * output / n
        let outputs = self.training_outputs.as_vector();
        let scale = self.solve_l(&outputs).norm_squared() / (outputs.nrows() as f64);
        if !scale.is_normal()
        {
            return likelihood;
        }

        let previous_parameters = self.kernel.get_parameters();
        self.kernel.rescale(scale);
        let mut new_parameters = self.get_all_parameters();
        self.kernel.set_parameters(&previous_parameters);
        // The scale applies to the variance, the noise is a standard deviation.
        *new_parameters.last_mut().expect("The noise is a parameter.") *= scale.sqrt();
        self.try_improve(&new_parameters, likelihood).unwrap_or(likelihood)
    }

    /// Fits the parameters of the kernel and the noise.
    ///
    /// Runs for a maximum of `max_iter` iterations, each one tests new parameters.
    /// Stops prematurely if a step is expected to improve the log-likelihood by less than `tolerance`, if no step improves it, or if the runtime exceeds `max_time`.
    ///
    /// A noise of zero is not modified.
    ///
    /// The likelihood never decreases.
    pub(super) fn optimize_parameters(&mut self,
                                      max_iter: usize,
                                      tolerance: f64,
                                      max_time: Duration)
                                      -> Result<(), CholeskyError>
    {
        // There is nothing to learn if the prior fits the data perfectly, up to rounding errors.
        let prior_size = self.prior.prior(&self.training_inputs.as_matrix()).amax();
        if max_iter == 0 || self.training_outputs.as_vector().amax() <= 1e-14 * prior_size
        {
            return Ok(());
        }
        let time_start = Utc::now();

        // The sign of a negative zero has no meaning.
        let start: Vec<_> = self.kernel.get_parameters().iter().map(|p| p + 0.).collect();
        self.kernel.set_parameters(&start);

        let mut likelihood = self.likelihood();
        let largest_variance =
            self.covmat_cholesky.l().row_iter().map(|row| row.norm_squared()).fold(0., f64::max);
        let default_noise = 0.1 * output_variance(&self.training_outputs.as_vector()).sqrt();
        if self.noise > 0. && default_noise > 0. && self.noise * self.noise < 1e-10 * largest_variance
        {
            // The steps cannot escape from a noise that is so small that rounding errors dominate.
            let mut new_parameters = self.get_all_parameters();
            let noise_index = new_parameters.len() - 1;
            new_parameters[noise_index] = default_noise;
            likelihood = self.try_improve(&new_parameters, likelihood).unwrap_or(likelihood);
        }
        likelihood = self.rescale_covariance(likelihood);
        let mut parameters = self.get_all_parameters();
        let (mut gradient, mut curvature, mut scales) = self.likelihood_derivatives(&parameters);

        // Maximum change of a parameter, reduced after a failure and increased after a success.
        let mut max_step = 0.1;

        for _ in 0..max_iter
        {
            // The damping insures that the matrix can be inverted and that the step is finite.
            let mut damping = 1e-8 * (curvature.diagonal().max() + gradient.amax()) + f64::MIN_POSITIVE;
            let mut step = damped_step(&gradient, &curvature, damping)?;
            if gradient.dot(&step) / 2. < tolerance || Utc::now().signed_duration_since(time_start) > max_time
            {
                break;
            }
            // More damping reduces the step, starting with the directions in which the likelihood is almost linear.
            while step.amax() > max_step
            {
                damping *= 2.;
                step = damped_step(&gradient, &curvature, damping)?;
            }
            if step.amax() < 1e-9
            {
                // Only the rounding errors change.
                break;
            }

            // Tests the new parameters.
            let new_parameters: Vec<_> = parameters.iter()
                                                   .zip(step.iter())
                                                   .enumerate()
                                                   .map(|(p, (&parameter, &step))| {
                                                       if self.is_linear(p, parameter)
                                                       {
                                                           parameter + scales[p] * step
                                                       }
                                                       else
                                                       {
                                                           parameter * step.exp()
                                                       }
                                                   })
                                                   .collect();
            if let Some(new_likelihood) = self.try_improve(&new_parameters, likelihood)
            {
                likelihood = new_likelihood;
                parameters = new_parameters;
                (gradient, curvature, scales) = self.likelihood_derivatives(&parameters);
                max_step = (max_step * 3.).min(1.);
            }
            else
            {
                max_step = step.amax() / 3.;
            }
        }
        Ok(())
    }
}
