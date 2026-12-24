use super::{check_sample_noises, CholeskyError, GaussianProcess};
use crate::algebra::output_variance;
use crate::conversion::Input;
use crate::parameters::kernel::{Gaussian, Kernel};
use crate::parameters::prior::{ConstantPrior, Prior};
use std::time::Duration;
use nalgebra::{DMatrix, DVector};

/// Builder to set the parameters of a gaussian process.
///
/// This type is meant to be produced by the [`GaussianProcess::builder`] method and is used to select the various parameters of the gaussian process:
///
/// ```rust
/// # use friedrich::gaussian_process::GaussianProcess;
/// # use friedrich::prior::*;
/// # use friedrich::kernel::*;
/// // Training data.
/// let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
/// let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
///
/// // Model parameters.
/// let input_dimension = 1;
/// let output_noise = 0.1;
/// let exponential_kernel = Exponential::default();
/// let linear_prior = LinearPrior::default(input_dimension);
///
/// // Defines and trains a model.
/// let gp = GaussianProcess::builder(training_inputs, training_outputs)
///     .set_noise(output_noise)
///     .set_kernel(exponential_kernel)
///     .fit_kernel()
///     .set_prior(linear_prior)
///     .fit_prior()
///     .train();
/// ```
#[derive(Clone, Debug)]
pub struct GaussianProcessBuilder<KernelType: Kernel, PriorType: Prior>
{
    /// Value to which the process will regress in the absence of information.
    prior: PriorType,
    /// Kernel used to fit the process on the data.
    kernel: KernelType,
    /// Standard deviation of the noise of the outputs, if it was given by the user.
    noise: Option<f64>,
    /// Known standard deviation of the noise of each sample.
    sample_noises: Option<DVector<f64>>,
    /// Type of fit to be applied.
    should_fit_kernel: bool,
    should_fit_prior: bool,
    /// Fit parameters.
    max_iter: usize,
    tolerance: f64,
    max_time: Duration,
    /// Data used for the training.
    training_inputs: DMatrix<f64>,
    training_outputs: DVector<f64>
}

impl GaussianProcessBuilder<Gaussian, ConstantPrior>
{
    /// Builds a new gaussian process with default parameters.
    ///
    /// The defaults are:
    /// - constant prior (0 unless fitted)
    /// - a gaussian kernel
    /// - a noise of 10% of the standard deviation of the outputs, measured once the prior is removed, or zero if the noise of each sample is given
    /// - no parameter is fitted
    /// - a fit runs for a maximum of 100 iterations or one hour, and stops if the next iteration should improve the log-likelihood by less than 0.01
    pub fn new<T: Input>(training_inputs: T, training_outputs: T::InVector) -> Self
    {
        let training_inputs = T::into_dmatrix(training_inputs);
        let training_outputs = T::into_dvector(training_outputs);
        // makes builder
        let prior = ConstantPrior::default();
        let kernel = Gaussian::default();
        let should_fit_kernel = false;
        let should_fit_prior = false;
        let max_iter = 100;
        let tolerance = 0.01;
        let max_time = Duration::from_secs(3600);
        GaussianProcessBuilder { prior,
                                 kernel,
                                 noise: None,
                                 sample_noises: None,
                                 should_fit_kernel,
                                 should_fit_prior,
                                 max_iter,
                                 tolerance,
                                 max_time,
                                 training_inputs,
                                 training_outputs }
    }
}

impl<KernelType: Kernel, PriorType: Prior> GaussianProcessBuilder<KernelType, PriorType>
{
    //----------------------------------------------------------------------------------------------
    // SETTERS

    /// Sets the prior of the gaussian process.
    /// See the [`prior`](crate::prior) module for more information.
    pub fn set_prior<NewPriorType: Prior>(self,
                                          prior: NewPriorType)
                                          -> GaussianProcessBuilder<KernelType, NewPriorType>
    {
        GaussianProcessBuilder { prior,
                                 kernel: self.kernel,
                                 noise: self.noise,
                                 sample_noises: self.sample_noises,
                                 should_fit_kernel: self.should_fit_kernel,
                                 should_fit_prior: self.should_fit_prior,
                                 max_iter: self.max_iter,
                                 tolerance: self.tolerance,
                                 max_time: self.max_time,
                                 training_inputs: self.training_inputs,
                                 training_outputs: self.training_outputs }
    }

    /// Sets the noise of the gaussian process: the standard deviation of the errors in the training outputs, in the same unit as the outputs.
    ///
    /// [`GaussianProcessBuilder::fit_kernel`] uses it as a starting point and modifies it.
    /// If you know the noise and want to keep it, use [`GaussianProcessBuilder::set_sample_noises`].
    /// With fewer than about 10 samples, the fitted noise and the predicted uncertainty are often too small: give the noise if you know it.
    ///
    /// A noise of zero means that the outputs are exact, the fit does not modify it.
    /// The rounding errors can then be larger than the predicted uncertainty, thus prefer a small noise even for exact outputs.
    pub fn set_noise(self, noise: f64) -> Self
    {
        assert!(noise >= 0.,
                "The noise parameter should be non-negative but we tried to set it to {}",
                noise);
        GaussianProcessBuilder { noise: Some(noise), ..self }
    }

    /// Sets the known noise of each sample, as a standard deviation.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    ///
    /// // The last two measurements are less precise.
    /// let gp = GaussianProcess::builder(training_inputs, training_outputs)
    ///     .set_sample_noises(&[0.1, 0.1, 0.5, 0.5])
    ///     .fit_kernel()
    ///     .train();
    /// ```
    ///
    /// These values are not modified by the fit.
    /// The precise samples have more influence on the predictions and on the fit.
    ///
    /// Avoid a noise that is computed from the measured value of its own sample, such as 10% of the output:
    /// the outputs that are too low by chance then look more precise, which biases the model towards low values.
    ///
    /// By default, there is no other noise. Use [`GaussianProcessBuilder::set_noise`] to add one that is common to all samples and can be fitted.
    pub fn set_sample_noises(self, sample_noises: &[f64]) -> Self
    {
        let sample_noises = check_sample_noises(sample_noises, self.training_outputs.nrows());
        GaussianProcessBuilder { sample_noises: Some(sample_noises), ..self }
    }

    /// Sets the kernel of the gaussian process.
    /// See the [`kernel`](crate::kernel) module for more information.
    pub fn set_kernel<NewKernelType: Kernel>(self,
                                             kernel: NewKernelType)
                                             -> GaussianProcessBuilder<NewKernelType, PriorType>
    {
        GaussianProcessBuilder { prior: self.prior,
                                 kernel,
                                 noise: self.noise,
                                 sample_noises: self.sample_noises,
                                 should_fit_kernel: self.should_fit_kernel,
                                 should_fit_prior: self.should_fit_prior,
                                 max_iter: self.max_iter,
                                 tolerance: self.tolerance,
                                 max_time: self.max_time,
                                 training_inputs: self.training_inputs,
                                 training_outputs: self.training_outputs }
    }

    /// Sets the stopping criteria of the fit of the noise and kernel parameters.
    ///
    /// The fit runs for a maximum of `max_iter` iterations and stops prematurely if the next one should improve the log-likelihood by less than `tolerance`
    /// or if it runs for more than `max_time`, which is checked between iterations.
    /// If the fit starts again with other parameters, `max_iter` applies to each start and `max_time` to all of them.
    /// A smaller `tolerance` gives more precise parameters.
    pub fn set_fit_parameters(self, max_iter: usize, tolerance: f64, max_time: Duration) -> Self
    {
        GaussianProcessBuilder { max_iter, tolerance, max_time, ..self }
    }

    /// Asks for the noise and the parameters of the kernel to be fitted on the training data.
    /// The fitting will be done when the `train` method is called.
    ///
    /// Most kernels first replace their length scale and amplitude by an estimate based on the data.
    /// If the fit concludes that the outputs are mostly noise, it starts again with shorter length scales, in case the signal varies quickly, and keeps the most likely result.
    /// To start from your own values, train the model without this method then call [`GaussianProcess::fit_parameters`].
    pub fn fit_kernel(self) -> Self
    {
        GaussianProcessBuilder { should_fit_kernel: true, ..self }
    }

    /// Asks for the prior to be fitted on the training data.
    /// The fitting will be done when the `train` method is called.
    ///
    /// The uncertainty of the fitted prior is included in the predictions.
    /// The fit relies on the kernel, thus use [`GaussianProcessBuilder::fit_kernel`] too unless you know its parameters.
    pub fn fit_prior(self) -> Self
    {
        GaussianProcessBuilder { should_fit_prior: true, ..self }
    }

    //----------------------------------------------------------------------------------------------
    // TRAIN

    /// Trains the gaussian process.
    /// Fits the parameters if requested.
    ///
    /// Panics if the model cannot be trained, see [`CholeskyError`] and [`GaussianProcessBuilder::try_train`].
    pub fn train(self) -> GaussianProcess<KernelType, PriorType>
    {
        self.try_train().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcessBuilder::train`] but returns an error if the model cannot be trained.
    ///
    /// Panics if there are no samples, or if the number of outputs is different from the number of inputs.
    pub fn try_train(mut self) -> Result<GaussianProcess<KernelType, PriorType>, CholeskyError>
    {
        assert_eq!(self.training_inputs.nrows(),
                   self.training_outputs.nrows(),
                   "There should be one output per input.");
        // prepare kernel and noise values using heuristics
        // TODO how to detect if values have been entered by the user meaning that he does not want an heuristic ?
        if self.should_fit_prior
        {
            self.prior.fit(&self.training_inputs, &self.training_outputs);
        }
        // The kernel and the noise model what is left by the prior, unless it only contains rounding errors.
        let residuals = &self.training_outputs - self.prior.prior(&self.training_inputs);
        let is_negligible = residuals.amax() <= 1e-14 * self.training_outputs.amax();
        let outputs = if is_negligible { &self.training_outputs } else { &residuals };
        let mut shorter_starts = vec![];
        if self.should_fit_kernel
        {
            // The length scales are proportional to the inputs.
            for scale in [1. / 4., 1. / 16.]
            {
                self.kernel.heuristic_fit(&(&self.training_inputs * scale), outputs);
                shorter_starts.push(self.kernel.get_parameters());
            }
            self.kernel.heuristic_fit(&self.training_inputs, outputs);
        }

        // Uses 10% of the standard deviation of the outputs if we know nothing on the noise.
        let default_noise = match self.sample_noises
        {
            Some(_) => 0.,
            None =>
            {
                let variance = output_variance(outputs);
                // Identical outputs give no information, uses the amplitude of the kernel to keep a noise that can be fitted.
                let first_input = self.training_inputs.row_iter().next();
                let variance_of = |x: &[f64]| self.kernel.constant() + self.kernel.kernel(x, x);
                let amplitude = || first_input.map_or(0., |x| variance_of(x.transpose().as_slice()).abs());
                0.1 * if variance == 0. { amplitude() } else { variance }.sqrt()
            }
        };
        let noise = self.noise.unwrap_or(default_noise);

        // Builds a gp.
        let mut gp = GaussianProcess::with_sample_noises(self.prior,
                                                         self.kernel,
                                                         noise,
                                                         self.sample_noises,
                                                         self.training_inputs,
                                                         self.training_outputs)?;

        gp.is_prior_fitted = self.should_fit_prior;
        if self.should_fit_kernel
        {
            gp.optimize_from_several_starts(&shorter_starts, self.max_iter, self.tolerance, self.max_time)?;
        }
        gp.update_predictions()?;
        Ok(gp)
    }
}
