//! Parameter optimization.
//!
//! The fit maximizes the [marginal log-likelihood](https://en.wikipedia.org/wiki/Marginal_likelihood) of the parameters (which lets us use all the data without bothering with cross-validation).
//!
//! If the prior is also fitted, we use the [restricted likelihood](https://en.wikipedia.org/wiki/Restricted_maximum_likelihood), which does not depend on the weights of the prior.
//! Otherwise the prior would hide a part of the variations of the outputs, and the kernel would underestimate them.
//!
//! We use a second order [trust region](https://en.wikipedia.org/wiki/Trust_region) method: the curvature of the likelihood gives the size and the direction of each step.
//! The exact curvature requires the second derivatives of the kernel.
//! Instead, we use the *average information* which only requires its gradient, see [Average Information REML](https://doi.org/10.2307/2533274).
//!
//! The parameters are fitted in log-scale as their magnitude matters more than their precise value.
//! The exceptions are the parameters that are zero or that can change sign.

use chrono::Utc;
use nalgebra::{DMatrix, DVector, DVectorView};
use std::time::Duration;

use super::fitted_prior::FittedPrior;
use super::{noise_variance, GaussianProcess};
use crate::algebra::{inverse_cholesky, output_variance, CholeskyError, OrthonormalBasis};
use crate::parameters::{kernel::Kernel, prior::Prior};

/// Smallest variance of the noise that the fit can use, as a fraction of the largest variance of the kernel.
/// The constant of the kernel does not count if it is removed from the covariance matrix.
///
/// The rounding errors of the covariance are proportional to the variance of the kernel, they must stay small compared to the noise.
/// Without this minimum, the likelihood can increase forever: with a large length scale and a huge amplitude, a smooth kernel becomes a polynomial.
const MINIMUM_NOISE_RATIO: f64 = 1e-12;

/// Same as `MINIMUM_NOISE_RATIO`, as a fraction of the constant of the kernel.
const MINIMUM_CONSTANT_RATIO: f64 = 1e-22;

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

    /// Computes the value maximized by the fit: the likelihood, restricted if the prior has a basis.
    fn fit_likelihood(&self, basis: Option<&OrthonormalBasis>) -> f64
    {
        // formula: likelihood + 1/2 ( transpose(output) * u * transpose(u) * output - log|transpose(basis) * K^-1 * basis| + size(basis)*log(2*pi) )
        // u * transpose(u) = K^-1 * basis * (transpose(basis) * K^-1 * basis)^-1 * transpose(basis) * K^-1
        let mut result = self.likelihood();
        if let Some(basis) = basis
        {
            let FittedPrior { q, r, .. } = self.make_fitted_prior(basis);
            let explained = q.tr_mul(&self.solve_l(&self.training_outputs.as_vector())).norm_squared();
            let complexity = 2. * r.diagonal().iter().map(|d| d.abs().ln()).sum::<f64>();
            let normalization = (q.ncols() as f64) * (2. * std::f64::consts::PI).ln();
            result += (explained - complexity + normalization) / 2.;
        }
        result
    }

    /// Computes the gradient of the marginal log-likelihood and its curvature, for a step on each parameter.
    ///
    /// The last parameter is the noise.
    /// Also returns the derivative of each parameter for its step.
    fn likelihood_derivatives(&self,
                              parameters: &[f64],
                              basis: Option<&OrthonormalBasis>)
                              -> (DVector<f64>, DMatrix<f64>, Vec<f64>)
    {
        // formulas:
        // gradient(i) = 1/2 ( transpose(alpha) * dp_i * alpha - trace(K^-1 * dp_i) )
        // curvature(i,j) = 1/2 transpose(dp_i * alpha) * K^-1 * (dp_j * alpha)
        // K = cov(train,train)
        // alpha = K^-1 * output
        // dp_i = gradient(K, step on parameter i)
        // The restricted likelihood has the same formulas, with K^-1 - u * transpose(u) instead of K^-1.
        let mut cov_inv = inverse_cholesky(&self.covmat_cholesky);
        let mut alpha = self.covmat_cholesky.solve(&self.training_outputs.as_vector());
        let q = basis.map(|basis| self.make_fitted_prior(basis).q);
        if let Some(q) = &q
        {
            let l = self.covmat_cholesky.l_dirty();
            let u = l.tr_solve_lower_triangular(q).expect("The covariance matrix is singular.");
            cov_inv.gemm(-1., &u, &u.transpose(), 1.);
            alpha -= &u * u.tr_mul(&self.training_outputs.as_vector());
        }

        // The constant of the kernel is handled separately, its sums would have large rounding errors.
        // formula, with 1 a vector full of ones: transpose(1) * alpha = transpose(l^-1 * 1) * (l^-1 * output)
        let mut whitened_ones = self.solve_l(&DVector::from_element(alpha.nrows(), 1.));
        if let Some(q) = &q
        {
            whitened_ones -= q * q.tr_mul(&whitened_ones);
        }
        let sum_alpha = whitened_ones.dot(&self.solve_l(&self.training_outputs.as_vector()));
        let sum_inverse = whitened_ones.norm_squared();

        // Derivative of each parameter for its step.
        let mut scales: Vec<_> =
            parameters.iter()
                      .enumerate()
                      .map(|(p, &parameter)| if self.is_linear(p, parameter) { 1. } else { parameter })
                      .collect();

        // We only store dp_i * alpha and trace(K^-1 * dp_i), as the dp_i matrices would use a lot of memory.
        let mut products = DMatrix::<f64>::zeros(alpha.nrows(), parameters.len());
        let mut traces = DVector::<f64>::zeros(parameters.len());
        let inputs = self.training_inputs.as_inputs();
        let (nb_inputs, nb_kernel_parameters) = (inputs.nrows(), self.kernel.nb_parameters());
        let mut gradients = vec![0.; nb_inputs * nb_kernel_parameters];
        for col in 0..nb_inputs
        {
            // The matrices are symmetric, we only compute their lower triangular part.
            let nb_rows = nb_inputs - col;
            let gradients = &mut gradients[..nb_rows * nb_kernel_parameters];
            self.kernel.gradient_batch(inputs.row(col), &inputs.skip(col), gradients);
            let cov_inv_below = cov_inv.view((col + 1, col), (nb_rows - 1, 1));
            let alpha_below = alpha.rows(col + 1, nb_rows - 1);
            for (p, gradients) in gradients.chunks_exact(nb_rows).enumerate()
            {
                let below = DVectorView::from_slice(&gradients[1..], nb_rows - 1);
                let diagonal = gradients[0];
                products[(col, p)] += scales[p] * (diagonal * alpha[col] + below.dot(&alpha_below));
                products.column_mut(p)
                        .rows_mut(col + 1, nb_rows - 1)
                        .axpy(scales[p] * alpha[col], &below, 1.);
                // The coefficients that are not on the diagonal are present two times.
                traces[p] += scales[p] * (diagonal * cov_inv[(col, col)] + 2. * below.dot(&cov_inv_below));
            }
        }
        let mut constant_gradient = vec![0.; nb_kernel_parameters];
        self.kernel.constant_gradient(&mut constant_gradient);
        for (p, gradient) in constant_gradient.into_iter().enumerate()
        {
            products.column_mut(p).add_scalar_mut(gradient * scales[p] * sum_alpha);
            traces[p] += gradient * scales[p] * sum_inverse;
        }

        // gradient(K, log(noise)) = 2*noise²*Id
        let noise_index = self.kernel.nb_parameters();
        let noise_gradient = 2. * self.noise * self.noise;
        products.set_column(noise_index, &(&alpha * noise_gradient));
        traces[noise_index] = cov_inv.trace() * noise_gradient;

        // At its minimum, the noise follows the variance of the kernel.
        let is_noise_minimal = self.noise > 0. && self.noise <= 1.0001 * self.minimum_noise();
        if is_noise_minimal && products.column(noise_index).dot(&alpha) < traces[noise_index]
        {
            // gradient(K, p) = dp + gradient(minimum noise², p) * Id
            for (p, gradient) in self.minimum_noise_gradient().into_iter().enumerate()
            {
                let gradient = gradient * scales[p];
                products.column_mut(p).axpy(gradient, &alpha, 1.);
                traces[p] += gradient * cov_inv.trace();
            }
            products.column_mut(noise_index).fill(0.);
            traces[noise_index] = 0.;
            // The next noise is then the minimum for the new kernel, its square must not be zero.
            scales[noise_index] = 1e-100;
        }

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

        // The product of a matrix and its transpose is never negative, even with rounding errors.
        let mut whitened_products = self.solve_l(&products);
        if let Some(q) = &q
        {
            whitened_products -= q * q.tr_mul(&whitened_products);
        }
        let mut curvature = whitened_products.tr_mul(&whitened_products) / 2.;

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

    /// Returns the largest variance that is used in the covariance matrix, and its gradient if it is requested.
    ///
    /// If the constant of the kernel is removed, this is what is left of it plus the largest of:
    /// - the variances without the constant,
    /// - half of the variances of the difference with the first sample.
    fn largest_variance(&self, with_gradient: bool) -> (f64, Vec<f64>)
    {
        let inputs = self.training_inputs.as_inputs();
        let own_variance = |i: usize| self.kernel.kernel(inputs.row(i), inputs.row(i));
        let has_reduction = self.reduction().nb_steps() > 0;
        // What is left of the constant once the first sample is known: all of it if this sample is very noisy.
        let reference_noise = noise_variance(self.noise, &self.sample_noises, 0);
        let fraction_left =
            if has_reduction { reference_noise / (self.kernel.constant() + reference_noise) } else { 1. };
        let constant = fraction_left * self.kernel.constant();
        let mut covariances = vec![0.; inputs.nrows()];
        if has_reduction
        {
            self.kernel.kernel_batch(inputs.row(0), &inputs, &mut covariances);
        }
        let reference_variance = own_variance(0);
        let candidates =
            covariances.into_iter().enumerate().flat_map(|(i, covariance)| {
                                                   let variance = own_variance(i);
                                                   let difference =
                                                       (variance + reference_variance) / 2. - covariance;
                                                   [((constant + variance).abs(), i, false),
                                                    (if has_reduction { constant + difference } else { 0. },
                                                     i,
                                                     true)]
                                               });
        let (largest, i, is_difference) = candidates.max_by(|a, b| a.0.total_cmp(&b.0))
                                                    .expect("The training requires at least one sample.");
        if !with_gradient
        {
            return (largest, vec![]);
        }

        let gradient = |i: usize, j: usize| {
            let mut gradient = DVector::zeros(self.kernel.nb_parameters());
            self.kernel.gradient(inputs.row(i), inputs.row(j), gradient.as_mut_slice());
            gradient
        };
        let mut constant_gradient = DVector::zeros(self.kernel.nb_parameters());
        self.kernel.constant_gradient(constant_gradient.as_mut_slice());
        constant_gradient *= fraction_left * fraction_left;
        if is_difference
        {
            let result = (gradient(i, i) + gradient(0, 0)) / 2. - gradient(0, i) + constant_gradient;
            return (largest, result.as_slice().to_vec());
        }
        let mut result = gradient(i, i) + constant_gradient;
        result *= (constant + own_variance(i)).signum();
        (largest, result.as_slice().to_vec())
    }

    /// Returns the smallest noise that the fit can use with the current kernel.
    pub(super) fn minimum_noise(&self) -> f64
    {
        let (variance, _) = self.largest_variance(false);
        (MINIMUM_NOISE_RATIO * variance).max(MINIMUM_CONSTANT_RATIO * self.kernel.constant()).sqrt()
    }

    /// Returns the gradient of the square of `minimum_noise`.
    fn minimum_noise_gradient(&self) -> Vec<f64>
    {
        let (variance, gradient) = self.largest_variance(true);
        if MINIMUM_CONSTANT_RATIO * self.kernel.constant() > MINIMUM_NOISE_RATIO * variance
        {
            let mut constant_gradient = vec![0.; self.kernel.nb_parameters()];
            self.kernel.constant_gradient(&mut constant_gradient);
            return constant_gradient.into_iter().map(|g| MINIMUM_CONSTANT_RATIO * g).collect();
        }
        gradient.into_iter().map(|g| MINIMUM_NOISE_RATIO * g).collect()
    }

    /// Switches to new parameters, the last one is the noise, if they improve the likelihood.
    /// The noise is raised if it is too small.
    /// Returns the new likelihood or `None`, the model is then unchanged.
    fn try_improve(&mut self,
                   new_parameters: &[f64],
                   basis: Option<&OrthonormalBasis>,
                   likelihood: f64)
                   -> Option<f64>
    {
        let previous_parameters = self.get_all_parameters();
        let previous_cholesky = self.covmat_cholesky.clone();
        let previous_minimum = self.minimum_noise();
        let was_valid = self.is_covariance_valid();
        let noise_index = self.kernel.nb_parameters();

        self.kernel.set_parameters(&new_parameters[..noise_index]);
        self.noise = new_parameters[noise_index];
        let minimum = self.minimum_noise();
        if self.noise > 0.
        {
            self.noise = self.noise.max(minimum);
        }
        // The noises given by the user cannot be raised, a kernel with a variance that is too large for them is rejected.
        // This does not apply to noises that are so small that it would reject a kernel that only covers the outputs.
        let sample_noise = self.sample_noises.as_ref().map_or(0., |noises| noises.max());
        let output_deviation = output_variance(&self.training_outputs.as_vector()).sqrt();
        let is_limited = self.noise == 0. && sample_noise > 1e-5 * output_deviation;
        let is_too_large = is_limited && minimum > sample_noise.max(previous_minimum);
        let is_trained = self.make_cholesky().map(|cholesky| self.covmat_cholesky = cholesky).is_ok();
        let is_usable = is_trained && !is_too_large && (!was_valid || self.is_covariance_valid());
        let new_likelihood = is_usable.then(|| self.fit_likelihood(basis)).filter(|&l| l > likelihood);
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
    fn rescale_covariance(&mut self, basis: Option<&OrthonormalBasis>, likelihood: f64) -> f64
    {
        // A known noise must not be rescaled.
        if self.sample_noises.is_some()
        {
            return likelihood;
        }
        // formula: transpose(output) * K^-1 * output / n
        // The restricted likelihood ignores the directions of the basis.
        let mut outputs = self.solve_l(&self.training_outputs.as_vector());
        let mut nb_directions = outputs.nrows();
        if let Some(basis) = basis
        {
            let q = self.make_fitted_prior(basis).q;
            outputs -= &q * q.tr_mul(&outputs);
            nb_directions -= q.ncols();
        }
        let scale = outputs.norm_squared() / (nb_directions as f64);
        if !scale.is_normal()
        {
            return likelihood;
        }

        let previous_parameters = self.kernel.get_parameters();
        if !self.kernel.rescale(scale)
        {
            return likelihood;
        }
        let mut new_parameters = self.get_all_parameters();
        self.kernel.set_parameters(&previous_parameters);
        // The scale applies to the variance, the noise is a standard deviation.
        *new_parameters.last_mut().expect("The noise is a parameter.") *= scale.sqrt();
        self.try_improve(&new_parameters, basis, likelihood).unwrap_or(likelihood)
    }

    /// Same as `optimize_parameters`, but starts again from other parameters of the kernel if the result considers that the outputs are mostly noise.
    /// Keeps the parameters with the best likelihood.
    ///
    /// A fit that starts with a length scale that is too large can mistake a signal that varies quickly for noise.
    pub(super) fn optimize_from_several_starts(&mut self,
                                               other_starts: &[Vec<f64>],
                                               max_iter: usize,
                                               tolerance: f64,
                                               max_time: Duration)
                                               -> Result<(), CholeskyError>
    {
        let time_start = Utc::now();
        let first_noise = self.noise;
        self.optimize_parameters(max_iter, tolerance, max_time)?;

        let basis = self.prior_basis()?;
        let variance = output_variance(&self.training_outputs.as_vector());
        for start in other_starts
        {
            let duration = (Utc::now() - time_start).to_std().unwrap_or_default();
            let is_mostly_noise = variance > 0. && self.noise * self.noise > 0.5 * variance;
            if !is_mostly_noise || duration >= max_time
            {
                break;
            }
            let likelihood = self.fit_likelihood(basis.as_ref());
            let previous_parameters = self.kernel.get_parameters();
            let previous_noise = std::mem::replace(&mut self.noise, first_noise);
            let previous_cholesky = self.covmat_cholesky.clone();
            self.kernel.set_parameters(start);
            let result =
                self.make_cholesky().and_then(|cholesky| {
                                        self.covmat_cholesky = cholesky;
                                        self.optimize_parameters(max_iter, tolerance, max_time - duration)
                                    });
            let is_better = result.is_ok() && self.fit_likelihood(basis.as_ref()) > likelihood;
            if !is_better
            {
                self.kernel.set_parameters(&previous_parameters);
                self.noise = previous_noise;
                self.covmat_cholesky = previous_cholesky;
            }
        }
        Ok(())
    }

    /// Fits the parameters of the kernel and the noise.
    ///
    /// Runs for a maximum of `max_iter` iterations, each one tests new parameters.
    /// Stops prematurely if a step is expected to improve the log-likelihood by less than `tolerance`, if no step improves it, or if the runtime exceeds `max_time`.
    ///
    /// A noise of zero is not modified.
    ///
    /// The likelihood never decreases, unless the initial noise is so small that rounding errors dominate.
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
        // The clock of the standard library does not support WebAssembly.
        let time_start = Utc::now();
        let is_too_long = || (Utc::now() - time_start).to_std().is_ok_and(|duration| duration > max_time);

        // The sign of a negative zero has no meaning.
        let start: Vec<_> = self.kernel.get_parameters().iter().map(|p| p + 0.).collect();
        self.kernel.set_parameters(&start);

        let previous_noise = self.noise;
        if self.noise > 0. && self.noise < self.minimum_noise()
        {
            self.noise = self.minimum_noise();
            match self.make_cholesky()
            {
                Ok(cholesky) => self.covmat_cholesky = cholesky,
                Err(error) =>
                {
                    self.noise = previous_noise;
                    return Err(error);
                }
            }
        }

        let basis = self.prior_basis()?;
        let basis = basis.as_ref();
        let mut likelihood = self.fit_likelihood(basis);
        let default_noise = 0.1 * output_variance(&self.training_outputs.as_vector()).sqrt();
        if self.noise > 0. && default_noise > 0. && self.noise < 10. * self.minimum_noise()
        {
            // The steps cannot escape from a noise that is so small that rounding errors dominate.
            let mut new_parameters = self.get_all_parameters();
            let noise_index = new_parameters.len() - 1;
            new_parameters[noise_index] = default_noise;
            likelihood = self.try_improve(&new_parameters, basis, likelihood).unwrap_or(likelihood);
        }
        likelihood = self.rescale_covariance(basis, likelihood);
        let mut parameters = self.get_all_parameters();
        let (mut gradient, mut curvature, mut scales) = self.likelihood_derivatives(&parameters, basis);

        // Maximum change of a parameter, reduced after a failure and increased after a success.
        let mut max_step = 0.1;

        for _ in 0..max_iter
        {
            // The damping ensures that the matrix can be inverted and that the step is finite.
            let mut damping = 1e-8 * (curvature.diagonal().max() + gradient.amax()) + f64::MIN_POSITIVE;
            let mut step = damped_step(&gradient, &curvature, damping)?;
            if gradient.dot(&step) / 2. < tolerance || is_too_long()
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
                                                           scales[p] * step.exp()
                                                       }
                                                   })
                                                   .collect();
            if let Some(new_likelihood) = self.try_improve(&new_parameters, basis, likelihood)
            {
                likelihood = new_likelihood;
                parameters = self.get_all_parameters();
                (gradient, curvature, scales) = self.likelihood_derivatives(&parameters, basis);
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

#[cfg(test)]
mod tests
{
    use super::*;
    use crate::parameters::kernel::SquaredExp;
    use crate::parameters::prior::LinearPrior;

    #[test]
    fn gradient_matches_finite_differences()
    {
        let inputs: Vec<_> = (0..25).map(|i| vec![(i as f64 * 0.7).sin(), (i as f64 * 1.3).cos()]).collect();
        let outputs: Vec<_> = inputs.iter().map(|x| 1. + 2. * x[0] + (3. * x[1]).sin()).collect();
        let sample_noises: Vec<_> = (0..25).map(|i| if i % 2 == 0 { 0.1 } else { 0.6 }).collect();
        for is_prior_fitted in [false, true]
        {
            let mut gp =
                GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(SquaredExp::new(0.8,
                                                                                                     1.3))
                                                                         .set_noise(0.3)
                                                                         .set_sample_noises(&sample_noises)
                                                                         .set_prior(LinearPrior::default(2))
                                                                         .train();
            gp.is_prior_fitted = is_prior_fitted;
            let basis = gp.prior_basis().unwrap();
            assert_eq!(basis.is_some(), is_prior_fitted);
            let parameters = gp.get_all_parameters();
            let (gradient, _, _) = gp.likelihood_derivatives(&parameters, basis.as_ref());
            for p in 0..parameters.len()
            {
                let mut likelihood_after = |step: f64| {
                    let mut new_parameters = parameters.clone();
                    new_parameters[p] *= step.exp();
                    gp.kernel.set_parameters(&new_parameters[..2]);
                    gp.noise = new_parameters[2];
                    gp.covmat_cholesky = gp.make_cholesky().unwrap();
                    gp.fit_likelihood(basis.as_ref())
                };
                let expected = (likelihood_after(1e-4) - likelihood_after(-1e-4)) / 2e-4;
                assert!((gradient[p] - expected).abs() < 1e-5 * (1. + expected.abs()),
                        "parameter {p}: {} instead of {expected}",
                        gradient[p]);
            }
        }
    }

    #[test]
    fn rescaled_covariance_has_the_best_scale()
    {
        let inputs: Vec<_> = (0..12).map(|i| vec![(i as f64 * 0.7).sin(), (i as f64 * 1.3).cos()]).collect();
        let outputs: Vec<_> = inputs.iter().map(|x| 1. + 20. * x[0] + 5. * (3. * x[1]).sin()).collect();
        for is_prior_fitted in [false, true]
        {
            let mut gp =
                GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(SquaredExp::new(0.8,
                                                                                                     1.))
                                                                         .set_noise(0.3)
                                                                         .set_prior(LinearPrior::default(2))
                                                                         .train();
            gp.is_prior_fitted = is_prior_fitted;
            let basis = gp.prior_basis().unwrap();
            let start = gp.fit_likelihood(basis.as_ref());
            let best = gp.rescale_covariance(basis.as_ref(), start);
            assert!(best > start);
            let (kernel, noise) = (gp.kernel, gp.noise);
            for scale in [0.98, 1.02]
            {
                gp.kernel = SquaredExp::new(kernel.ls, kernel.ampl * scale);
                gp.noise = noise * f64::sqrt(scale);
                gp.covmat_cholesky = gp.make_cholesky().unwrap();
                assert!(gp.fit_likelihood(basis.as_ref()) < best, "fitted {is_prior_fitted}, scale {scale}");
            }
        }
    }

    #[test]
    fn minimum_noise_changes_smoothly_with_the_kernel()
    {
        use crate::parameters::kernel::{Constant, KernelArith, Linear};
        // The constant is removed from the covariance only if it is large enough.
        let inputs: Vec<_> = (0..9).map(|i| vec![i as f64 / 4. - 1.]).collect();
        let outputs = vec![1.; 9];
        let mut previous: Option<f64> = None;
        for i in 0..200
        {
            let kernel = KernelArith(Constant::new(1e-3 * 1.1f64.powi(i))) + KernelArith(Linear::new(0.));
            let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(kernel)
                                                                              .set_noise(0.1)
                                                                              .train();
            let minimum = gp.minimum_noise();
            let ratio = previous.map_or(1., |previous| minimum / previous);
            assert!((0.5..2.).contains(&ratio), "minimum noise multiplied by {ratio} at step {i}");
            previous = Some(minimum);
        }
    }
}
