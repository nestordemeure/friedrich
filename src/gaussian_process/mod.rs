//! # Gaussian process
//!
//! ```rust
//! # use friedrich::gaussian_process::GaussianProcess;
//! # use std::time::Duration;
//! // Trains a gaussian process on a dataset of one-dimensional vectors.
//! let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
//! let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
//! let mut gp = GaussianProcess::default(training_inputs, training_outputs);
//!
//! // Predicts the mean and variance of a single point.
//! let input = vec![1.];
//! let (mean, var) = gp.predict_mean_variance(&input);
//! println!("prediction: {} ± {}", mean, var.sqrt());
//!
//! // Makes several predictions.
//! let inputs = vec![vec![1.0], vec![2.0], vec![3.0]];
//! let outputs = gp.predict(&inputs);
//! println!("predictions: {:?}", outputs);
//!
//! // Updates the model.
//! let additional_inputs = vec![vec![0.], vec![1.], vec![2.], vec![5.]];
//! let additional_outputs = vec![2.0, 3.0, -1.0, -2.0];
//! let fit_prior = true;
//! let fit_kernel = true;
//! let max_iter = 100;
//! let tolerance = 0.01;
//! let max_time = Duration::from_secs(3600);
//! gp.add_samples(&additional_inputs, &additional_outputs);
//! gp.fit_parameters(fit_prior, fit_kernel, max_iter, tolerance, max_time);
//!
//! // Samples from the distribution.
//! let new_inputs = vec![vec![1.0], vec![2.0]];
//! let sampler = gp.sample_at(&new_inputs);
//! let mut rng = rand::rng();
//! for i in 1..=5 {
//!   println!("sample {} : {:?}", i, sampler.sample(&mut rng));
//! }
//! ```
//!
//! Use the [`GaussianProcess::builder`] method to choose the kernel, the prior and the noise.
//!
//! *Training* a model prepares the predictions for the given parameters. *Fitting* it also searches for the parameters that are the most adapted to the data.
//! [`GaussianProcess::default`] fits all the parameters, the builder only fits the ones that you ask for.
//!
//! ## If the predictions are bad
//!
//! - The prediction is almost the same everywhere and the noise is large: the model did not find the signal. Try other starting values, or another kernel.
//! - The inputs have different units: use a kernel with one length scale per input, such as [`GaussianArd`](crate::kernel::GaussianArd).
//! - The model must predict outside of the range of the training data: use a prior that follows the trend, such as [`LinearPrior`](crate::prior::LinearPrior).
//! - You hesitate between several kernels: compare their [likelihood](GaussianProcess::likelihood).

use accurate::dot::{traits::DotAccumulator, Dot2};
use crate::algebra::{add_rows_cholesky_cov_matrix, subtract_product, compensated_dot, make_cholesky_cov_matrix,
                 EMatrix, EVector, Reduction};
pub use crate::algebra::CholeskyError;
use crate::conversion::Input;
use crate::parameters::{kernel, kernel::Kernel, prior, prior::Prior};
use std::fmt::Debug;
use std::time::Duration;
use nalgebra::{allocator::Allocator, storage::Storage, Cholesky, DMatrix, DVector, DefaultAllocator, Dim, Dyn,
           Matrix, OMatrix};

mod multivariate_normal;
pub use multivariate_normal::MultivariateNormal;

mod builder;
pub use builder::GaussianProcessBuilder;

mod optimizer;

mod fitted_prior;
use fitted_prior::FittedPrior;

#[cfg(feature = "friedrich_serde")]
mod saved;

/// A gaussian process that can be used to make predictions based on its training data.
#[cfg_attr(
           feature = "friedrich_serde",
           doc = r#"
Use [serde](https://serde.rs/) to save and load a model, for example with [serde_json](https://crates.io/crates/serde_json):

```rust
use friedrich::gaussian_process::GaussianProcess;
use friedrich::kernel::Gaussian;
use friedrich::prior::ConstantPrior;

# let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
# let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
let gp = GaussianProcess::default(training_inputs, training_outputs);
let json = serde_json::to_string(&gp).unwrap();

// The type contains the kernel and the prior of the model.
let loaded: GaussianProcess<Gaussian, ConstantPrior> = serde_json::from_str(&json).unwrap();
assert_eq!(loaded.predict(&vec![1.0]), gp.predict(&vec![1.0]));
```

Your own kernels and priors must implement `Serialize` and `Deserialize`, a derive is enough.
"#
)]
#[derive(Clone)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
#[cfg_attr(feature = "friedrich_serde",
           serde(try_from = "saved::SavedGaussianProcess<KernelType, PriorType>",
                 bound(deserialize = "KernelType: serde::Deserialize<'de>, PriorType: serde::Deserialize<'de>")))]
pub struct GaussianProcess<KernelType: Kernel, PriorType: Prior>
{
    /// Value to which the process will regress in the absence of information.
    prior: PriorType,
    /// Kernel used to fit the process on the data.
    kernel: KernelType,
    /// Standard deviation of the noise of the outputs, as provided by the user or deduced by the optimizer.
    noise: f64,
    /// Known standard deviation of the noise of each sample, added to `noise`.
    #[cfg_attr(feature = "friedrich_serde",
               serde(serialize_with = "crate::algebra::serialization::serialize_sample_noises"))]
    sample_noises: Option<DVector<f64>>,
    /// Data used for the training.
    training_inputs: EMatrix,
    training_outputs: EVector,
    /// Cholesky decomposition of the covariance matrix trained on the current data points.
    covmat_cholesky: Cholesky<f64, Dyn>,
    /// Product of the inverse of the covariance matrix and of the outputs, stored to speed up the predictions.
    #[cfg_attr(feature = "friedrich_serde", serde(skip_serializing))]
    weights: DVector<f64>,
    /// Covariance between the first training sample and all of them, stored to speed up the predictions.
    /// It is empty if there is no `Reduction`.
    #[cfg_attr(feature = "friedrich_serde", serde(skip_serializing))]
    reference_covariances: DVector<f64>,
    /// Was the prior fitted on the training data? Its uncertainty is then part of the predictions.
    is_prior_fitted: bool,
    /// Used to compute the uncertainty of the prior, stored to speed up the predictions. `None` if the prior is certain.
    #[cfg_attr(feature = "friedrich_serde", serde(skip_serializing))]
    fitted_prior: Option<FittedPrior>
}

/// Displays the parameters and the size of the training data, but not the data.
impl<KernelType: Kernel + Debug, PriorType: Prior + Debug> Debug for GaussianProcess<KernelType, PriorType>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result
    {
        let inputs = self.training_inputs.as_matrix();
        f.debug_struct("GaussianProcess")
         .field("prior", &self.prior)
         .field("kernel", &self.kernel)
         .field("noise", &self.noise)
         .field("has_sample_noises", &self.sample_noises.is_some())
         .field("nb_samples", &inputs.nrows())
         .field("input_dimension", &inputs.ncols())
         .finish_non_exhaustive()
    }
}

/// Computes the variance of the noise of a sample.
fn noise_variance(noise: f64, sample_noises: &Option<DVector<f64>>, index: usize) -> f64
{
    noise * noise + sample_noises.as_ref().map_or(0., |noises| noises[index] * noises[index])
}

/// Converts the noises given by the user.
fn check_sample_noises(sample_noises: &[f64], nb_samples: usize) -> DVector<f64>
{
    assert_eq!(sample_noises.len(), nb_samples, "There should be one noise per sample.");
    assert!(sample_noises.iter().all(|&noise| noise >= 0.),
            "The noise of the samples should be non-negative.");
    DVector::from_column_slice(sample_noises)
}

/// Returns an error if an output is not finite, as all the predictions would then be NaN.
fn check_outputs(outputs: &DVector<f64>) -> Result<(), CholeskyError>
{
    if outputs.iter().all(|output| output.is_finite()) { Ok(()) } else { Err(CholeskyError) }
}

impl GaussianProcess<kernel::Gaussian, prior::ConstantPrior>
{
    /// Returns a gaussian process with a Gaussian kernel and a constant prior, both fitted to the data.
    ///
    /// If the inputs have different units or scales, use [`GaussianProcess::builder`] with a kernel such as [`GaussianArd`](kernel::GaussianArd), which has one length scale per input.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// // Training data.
    /// let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    ///
    /// // Defines and trains a model.
    /// let gp = GaussianProcess::default(training_inputs, training_outputs);
    /// ```
    pub fn default<T: Input>(training_inputs: T, training_outputs: T::InVector) -> Self
    {
        GaussianProcessBuilder::new(training_inputs, training_outputs).fit_kernel().fit_prior().train()
    }

    /// Returns a builder to define specific parameters of the gaussian process.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # use friedrich::prior::*;
    /// # use friedrich::kernel::*;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// // Model parameters.
    /// let input_dimension = 1;
    /// let output_noise = 0.1;
    /// let exponential_kernel = Exponential::default();
    /// let linear_prior = LinearPrior::default(input_dimension);
    ///
    /// // Defines and trains a model.
    /// let gp = GaussianProcess::builder(training_inputs, training_outputs).set_noise(output_noise)
    ///                                                                     .set_kernel(exponential_kernel)
    ///                                                                     .fit_kernel()
    ///                                                                     .set_prior(linear_prior)
    ///                                                                     .fit_prior()
    ///                                                                     .train();
    /// ```
    pub fn builder<T: Input>(training_inputs: T,
                             training_outputs: T::InVector)
                             -> GaussianProcessBuilder<kernel::Gaussian, prior::ConstantPrior>
    {
        GaussianProcessBuilder::new(training_inputs, training_outputs)
    }
}

impl<KernelType: Kernel, PriorType: Prior> GaussianProcess<KernelType, PriorType>
{
    /// Raw method to create a new gaussian process with the given parameters / data.
    /// We recommend that you use either [`GaussianProcess::default`] or [`GaussianProcess::builder`] to simplify the definition process.
    ///
    /// Panics if the model cannot be trained, see [`CholeskyError`] and [`GaussianProcess::try_new`].
    pub fn new<T: Input>(prior: PriorType,
                         kernel: KernelType,
                         noise: f64,
                         training_inputs: T,
                         training_outputs: T::InVector)
                         -> Self
    {
        Self::try_new(prior, kernel, noise, training_inputs, training_outputs)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcess::new`] but returns an error if the model cannot be trained.
    ///
    /// Panics if the arguments are not valid, such as a negative noise or a number of outputs that is different from the number of inputs.
    pub fn try_new<T: Input>(prior: PriorType,
                             kernel: KernelType,
                             noise: f64,
                             training_inputs: T,
                             training_outputs: T::InVector)
                             -> Result<Self, CholeskyError>
    {
        let mut gp = Self::with_sample_noises(prior,
                                              kernel,
                                              noise,
                                              None,
                                              T::into_dmatrix(training_inputs),
                                              T::into_dvector(training_outputs))?;
        gp.update_weights();
        Ok(gp)
    }

    /// Creates a new gaussian process, `sample_noises` is the known noise of each sample.
    /// The weights must be computed before the first prediction.
    fn with_sample_noises(prior: PriorType,
                          kernel: KernelType,
                          noise: f64,
                          sample_noises: Option<DVector<f64>>,
                          training_inputs: DMatrix<f64>,
                          training_outputs: DVector<f64>)
                          -> Result<Self, CholeskyError>
    {
        assert_ne!(training_inputs.nrows(), 0, "The training requires at least one sample.");
        assert_eq!(training_inputs.nrows(),
                   training_outputs.nrows(),
                   "There should be one output per input.");
        let training_outputs = training_outputs - prior.prior(&training_inputs);
        check_outputs(&training_outputs)?;
        assert!(noise >= 0.,
                "The noise parameter should be non-negative but we tried to set it to {}",
                noise);
        // converts training data into extendable matrix
        let training_inputs = EMatrix::new(training_inputs);
        let training_outputs = EVector::new(training_outputs);
        // computes cholesky decomposition
        let covmat_cholesky = make_cholesky_cov_matrix(training_inputs.as_inputs(), &kernel, |i| {
            noise_variance(noise, &sample_noises, i)
        })?;
        Ok(GaussianProcess { prior,
                             kernel,
                             noise,
                             sample_noises,
                             training_inputs,
                             training_outputs,
                             covmat_cholesky,
                             weights: DVector::zeros(0),
                             reference_covariances: DVector::zeros(0),
                             is_prior_fitted: false,
                             fitted_prior: None })
    }

    //----------------------------------------------------------------------------------------------
    // PARAMETERS

    /// Returns the prior, the value to which the process regresses in the absence of information.
    pub fn prior(&self) -> &PriorType
    {
        &self.prior
    }

    /// Returns the kernel.
    pub fn kernel(&self) -> &KernelType
    {
        &self.kernel
    }

    /// Returns the noise, the standard deviation of the noise of the outputs.
    pub fn noise(&self) -> f64
    {
        self.noise
    }

    /// Returns the known noise of each sample, if it was given.
    pub fn sample_noises(&self) -> Option<&[f64]>
    {
        self.sample_noises.as_ref().map(|noises| noises.as_slice())
    }

    /// Sets the parameters and retrains the model, without fitting them.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # use friedrich::kernel::Gaussian;
    /// # use friedrich::prior::ConstantPrior;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// # let mut gp = GaussianProcess::default(training_inputs, training_outputs);
    /// let prior = ConstantPrior::new(1.0);
    /// let kernel = Gaussian::new(2.0, 3.0);
    /// let noise = 0.1;
    /// gp.set_parameters(prior, kernel, noise);
    /// ```
    ///
    /// The prior is then considered to be certain. Use [`GaussianProcess::set_kernel`] to keep a fitted prior and its uncertainty.
    ///
    /// Panics if the model cannot be trained, see [`CholeskyError`] and [`GaussianProcess::try_set_parameters`].
    pub fn set_parameters(&mut self, prior: PriorType, kernel: KernelType, noise: f64)
    {
        self.try_set_parameters(prior, kernel, noise).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcess::set_parameters`] but returns an error if the model cannot be trained.
    ///
    /// After an error, the model is unchanged.
    pub fn try_set_parameters(&mut self,
                              prior: PriorType,
                              kernel: KernelType,
                              noise: f64)
                              -> Result<(), CholeskyError>
    {
        assert!(noise >= 0.,
                "The noise parameter should be non-negative but we tried to set it to {}",
                noise);
        // The model is trained on the residual of the prior.
        let inputs = self.training_inputs.as_matrix();
        let previous_outputs = self.training_outputs.as_vector().into_owned();
        let training_outputs = &previous_outputs + self.prior.prior(&inputs) - prior.prior(&inputs);
        check_outputs(&training_outputs)?;

        self.training_outputs.assign(&training_outputs);
        let previous_prior = std::mem::replace(&mut self.prior, prior);
        let was_prior_fitted = std::mem::replace(&mut self.is_prior_fitted, false);
        let result = self.try_set_kernel(kernel, noise);
        if result.is_err()
        {
            self.training_outputs.assign(&previous_outputs);
            self.prior = previous_prior;
            self.is_prior_fitted = was_prior_fitted;
        }
        result
    }

    /// Changes the kernel and the noise and retrains the model, without fitting them.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # use friedrich::kernel::Gaussian;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// # let mut gp = GaussianProcess::default(training_inputs, training_outputs);
    /// // Changes the length scale, keeps the amplitude and the noise.
    /// gp.set_kernel(Gaussian::new(2.0, gp.kernel().ampl), gp.noise());
    /// ```
    ///
    /// If the prior was fitted, its weights are updated.
    ///
    /// Panics if the model cannot be trained, see [`CholeskyError`] and [`GaussianProcess::try_set_kernel`].
    pub fn set_kernel(&mut self, kernel: KernelType, noise: f64)
    {
        self.try_set_kernel(kernel, noise).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcess::set_kernel`] but returns an error if the model cannot be trained.
    ///
    /// After an error, the model is unchanged.
    pub fn try_set_kernel(&mut self, kernel: KernelType, noise: f64) -> Result<(), CholeskyError>
    {
        assert!(noise >= 0.,
                "The noise parameter should be non-negative but we tried to set it to {}",
                noise);
        let previous_kernel = std::mem::replace(&mut self.kernel, kernel);
        let previous_noise = std::mem::replace(&mut self.noise, noise);
        let result = self.make_cholesky().and_then(|cholesky| self.set_cholesky(cholesky));
        if result.is_err()
        {
            self.kernel = previous_kernel;
            self.noise = previous_noise;
        }
        result
    }

    //----------------------------------------------------------------------------------------------
    // SAMPLES

    /// Adds new samples to the model.
    ///
    /// Updates the model (which is faster than retraining it from scratch) but does not refit the kernel and the noise.
    /// If the prior was fitted, its weights are updated.
    ///
    /// The new samples only have the noise that is common to all samples, see [`GaussianProcess::noise`].
    /// It is zero by default for a model built with [`GaussianProcessBuilder::set_sample_noises`], the new samples are then considered exact.
    /// Use [`GaussianProcess::add_noisy_samples`] if you know their noise.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// # let mut gp = GaussianProcess::default(training_inputs, training_outputs);
    /// // Adds a single sample.
    /// gp.add_samples(&vec![2.5], &0.5);
    ///
    /// // Adds several samples.
    /// gp.add_samples(&vec![vec![0.], vec![5.]], &vec![2.0, -2.0]);
    /// ```
    ///
    /// Panics if the model cannot be trained, see [`CholeskyError`] and [`GaussianProcess::try_add_samples`].
    pub fn add_samples<T: Input>(&mut self, inputs: &T, outputs: &T::InVector)
    {
        self.try_add_samples(inputs, outputs).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcess::add_samples`] but returns an error if the model cannot be trained.
    ///
    /// Panics if the arguments are not valid, such as a negative noise or a number of outputs that is different from the number of inputs.
    ///
    /// After an error, the model is unchanged.
    pub fn try_add_samples<T: Input>(&mut self,
                                     inputs: &T,
                                     outputs: &T::InVector)
                                     -> Result<(), CholeskyError>
    {
        self.add_samples_with_sample_noises(self.convert_inputs(inputs), T::to_dvector(outputs), None)
    }

    /// Adds new samples with a known noise to the model.
    ///
    /// `sample_noises` contains the standard deviation of the noise of each new sample, see [`GaussianProcessBuilder::set_sample_noises`].
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// # let mut gp = GaussianProcess::default(training_inputs, training_outputs);
    /// // The second measurement is less precise.
    /// gp.add_noisy_samples(&vec![vec![0.], vec![5.]], &vec![2.0, -2.0], &[0.1, 0.5]);
    /// ```
    ///
    /// Panics if the model cannot be trained, see [`CholeskyError`] and [`GaussianProcess::try_add_noisy_samples`].
    pub fn add_noisy_samples<T: Input>(&mut self, inputs: &T, outputs: &T::InVector, sample_noises: &[f64])
    {
        self.try_add_noisy_samples(inputs, outputs, sample_noises).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcess::add_noisy_samples`] but returns an error if the model cannot be trained.
    ///
    /// Panics if the arguments are not valid, such as a negative noise or a number of outputs that is different from the number of inputs.
    ///
    /// After an error, the model is unchanged.
    pub fn try_add_noisy_samples<T: Input>(&mut self,
                                           inputs: &T,
                                           outputs: &T::InVector,
                                           sample_noises: &[f64])
                                           -> Result<(), CholeskyError>
    {
        let inputs = self.convert_inputs(inputs);
        let sample_noises = check_sample_noises(sample_noises, inputs.nrows());
        self.add_samples_with_sample_noises(inputs, T::to_dvector(outputs), Some(sample_noises))
    }

    /// Adds new samples, their noise is optional.
    fn add_samples_with_sample_noises(&mut self,
                                      inputs: DMatrix<f64>,
                                      outputs: DVector<f64>,
                                      new_noises: Option<DVector<f64>>)
                                      -> Result<(), CholeskyError>
    {
        assert_eq!(inputs.nrows(), outputs.nrows(), "There should be one output per input.");
        if inputs.nrows() == 0
        {
            return Ok(());
        }
        let outputs = outputs - self.prior.prior(&inputs);
        check_outputs(&outputs)?;
        // grows the training matrix
        let nb_old_inputs = self.training_inputs.as_matrix().nrows();
        self.training_inputs.add_rows(&inputs);
        self.training_outputs.add_rows(&outputs);
        // samples without a known noise have a value of zero
        let previous_noises = self.sample_noises.clone();
        if previous_noises.is_some() || new_noises.is_some()
        {
            let noises = previous_noises.clone().unwrap_or_else(|| DVector::zeros(nb_old_inputs));
            let mut noises = noises.resize_vertically(nb_old_inputs + inputs.nrows(), 0.);
            if let Some(new_noises) = new_noises
            {
                noises.rows_mut(nb_old_inputs, inputs.nrows()).copy_from(&new_noises);
            }
            self.sample_noises = Some(noises);
        }
        // add new rows to cholesky matrix
        let cholesky = add_rows_cholesky_cov_matrix(&self.covmat_cholesky,
                                                    self.training_inputs.as_inputs(),
                                                    &self.kernel,
                                                    |i| noise_variance(self.noise, &self.sample_noises, i));
        let result = cholesky.map_or_else(|| self.make_cholesky(), Ok)
                             .and_then(|cholesky| self.set_cholesky(cholesky));
        if result.is_err()
        {
            self.training_inputs.truncate(nb_old_inputs);
            self.training_outputs.truncate(nb_old_inputs);
            self.sample_noises = previous_noises;
        }
        result
    }

    //----------------------------------------------------------------------------------------------
    // LIKELIHOOD

    /// Computes the log of the [marginal likelihood](https://en.wikipedia.org/wiki/Marginal_likelihood) of the current model given the training data.
    ///
    /// This quantity can be used for model selection.
    /// Given two models trained on the same data, the one with the highest score is the most likely to have produced the data.
    /// It considers that the prior is certain, thus it favours the fitted priors that have many weights.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// use friedrich::kernel::{Gaussian, Matern2};
    ///
    /// # let inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// let smooth = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(Gaussian::default())
    ///                                                                       .fit_kernel()
    ///                                                                       .train();
    /// let rough = GaussianProcess::builder(inputs, outputs).set_kernel(Matern2::default()).fit_kernel().train();
    /// if rough.likelihood() > smooth.likelihood()
    /// {
    ///     println!("The Matérn kernel is a better model of the data.");
    /// }
    /// ```
    pub fn likelihood(&self) -> f64
    {
        // formula : -1/2 (transpose(output)*cov(train,train)^-1*output + log|cov(train,train)| + size(train)*log(2*pi))

        // How well do we fit the training data?
        // transpose(ol)*ol = transpose(output)*cov(train,train)^-1*output
        let ol = self.solve_l(&self.training_outputs.as_vector());
        let data_fit: f64 = ol.norm_squared();

        // penalizes complex models
        // log|cov(train,train)| = 2 * sum(log(diagonal(l)))
        let complexity_penalty: f64 =
            2. * self.covmat_cholesky.l_dirty().diagonal().iter().map(|d| d.ln()).sum::<f64>();

        // normalizes the density of the gaussian distribution
        let n = self.training_inputs.as_matrix().nrows();
        let normalization_constant = (n as f64) * (2. * std::f64::consts::PI).ln();

        -(data_fit + complexity_penalty + normalization_constant) / 2.
    }

    //----------------------------------------------------------------------------------------------
    // PREDICT

    /// Computes `l^-1 * rhs` where `l` is the Cholesky decomposition of the training covariance.
    fn solve_l<C: Dim, S: Storage<f64, Dyn, C>>(&self, rhs: &Matrix<f64, Dyn, C, S>) -> OMatrix<f64, Dyn, C>
        where DefaultAllocator: Allocator<Dyn, C>
    {
        self.covmat_cholesky
            .l_dirty()
            .solve_lower_triangular(rhs)
            .expect("The covariance matrix is singular.")
    }

    /// Returns the first step of the decomposition of the training covariance.
    fn reduction(&self) -> Reduction<'_, KernelType>
    {
        Reduction::new(&self.kernel,
                       self.training_inputs.as_inputs(),
                       noise_variance(self.noise, &self.sample_noises, 0))
    }

    /// Same as `reduction`, but uses the values stored for the predictions.
    fn stored_reduction(&self) -> Reduction<'_, KernelType>
    {
        Reduction::with_nb_steps(&self.kernel,
                                 self.training_inputs.as_inputs(),
                                 noise_variance(self.noise, &self.sample_noises, 0),
                                 usize::from(!self.reference_covariances.is_empty()))
    }

    /// Computes the covariance between the training samples and some inputs, see `Reduction::covariance`.
    fn covariance_with_training(&self, inputs: &DMatrix<f64>) -> DMatrix<f64>
    {
        let inputs = EMatrix::new(inputs.clone());
        self.stored_reduction()
            .covariance(self.training_inputs.as_inputs(), &self.reference_covariances, inputs.as_inputs())
    }

    /// Computes `l^-1 * cov(train,input)` from the output of `covariance_with_training`.
    fn solve_covariance(&self, mut covariance: DMatrix<f64>) -> DMatrix<f64>
    {
        assert!(self.stored_reduction().solve(self.covmat_cholesky.l_dirty(), &mut covariance),
                "The covariance matrix is singular.");
        covariance
    }

    /// Computes `cov(input,input) - cov(input,train) * cov(train,train)^-1 * cov(train,input)`, without the uncertainty of the prior.
    /// Also returns the size of the values from which the product was subtracted.
    fn covariance_from_kl(&self, inputs: &DMatrix<f64>, kl: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>)
    {
        let reduction = self.stored_reduction();
        let inputs = EMatrix::new(inputs.clone());
        let (mut covariance, _) = reduction.symmetric(inputs.as_inputs());
        covariance.fill_upper_triangle_with_lower_triangle();
        let scales = reduction.scales(inputs.as_inputs(), &covariance);
        let start = reduction.nb_steps();
        subtract_product(&mut covariance, &kl.rows(start, kl.nrows() - start).into_owned());
        (covariance, scales)
    }

    /// Converts inputs and checks their number of columns.
    fn convert_inputs<T: Input>(&self, inputs: &T) -> DMatrix<f64>
    {
        let nb_columns = self.training_inputs.as_matrix().ncols();
        let inputs = T::to_dmatrix(inputs);
        if inputs.nrows() == 0
        {
            // The number of columns is unknown for some of the empty types.
            return DMatrix::zeros(0, nb_columns);
        }
        assert_eq!(inputs.ncols(),
                   nb_columns,
                   "The inputs should have as many columns as the training inputs.");
        inputs
    }

    /// Makes a prediction (the mean of the gaussian process) for each row of the input.
    ///
    /// Panics if the inputs do not have as many columns as the training inputs.
    pub fn predict<T: Input>(&self, inputs: &T) -> T::OutVector
    {
        // formula : prior + cov(input,train)*cov(train,train)^-1 * output

        let inputs = self.convert_inputs(inputs);

        let cov_train_inputs = self.covariance_with_training(&inputs);

        T::from_dvector(&self.mean_from_covariance(&inputs, &cov_train_inputs))
    }

    /// Predicts the variance of the gaussian process for each row of the input.
    ///
    /// Its square root is a standard deviation, in the same unit as the outputs: the function is within two standard deviations of the prediction with a probability of about 95%, if the model is adapted to the data.
    ///
    /// It includes the uncertainty of the prior, if the prior was fitted.
    /// It does not include the noise, add it to get the uncertainty of a new measurement:
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// # let gp = GaussianProcess::default(training_inputs, training_outputs);
    /// let (mean, variance) = gp.predict_mean_variance(&vec![2.5]);
    ///
    /// // The function is in this interval with a probability of about 95%.
    /// let deviation = variance.sqrt();
    /// println!("function: between {} and {}", mean - 2. * deviation, mean + 2. * deviation);
    ///
    /// // A new measurement also has the noise of the outputs.
    /// let deviation = (variance + gp.noise().powi(2)).sqrt();
    /// println!("measurement: between {} and {}", mean - 2. * deviation, mean + 2. * deviation);
    /// ```
    ///
    /// Panics if the inputs do not have as many columns as the training inputs.
    pub fn predict_variance<T: Input>(&self, inputs: &T) -> T::OutVector
    {
        // formula, diagonal of : cov(input,input) - cov(input,train)*cov(train,train)^-1*cov(train,input)

        let inputs = self.convert_inputs(inputs);

        // compute the covariances
        let cov_train_inputs = self.covariance_with_training(&inputs);

        // solve linear system
        let kl = self.solve_covariance(cov_train_inputs.clone());

        T::from_dvector(&self.variances_from_kl(&inputs, &kl))
    }

    /// Computes the diagonal of `cov(input,input) - transpose(kl) * kl`, which is never negative, and adds the uncertainty of the prior.
    fn variances_from_kl(&self, inputs: &DMatrix<f64>, kl: &DMatrix<f64>) -> DVector<f64>
    {
        let reduction = self.stored_reduction();
        let start = reduction.nb_steps();
        let own_variances = reduction.variances(EMatrix::new(inputs.clone()).as_inputs());
        let rest = kl.rows(start, kl.nrows() - start);
        let variances = own_variances.iter()
                                     .zip(rest.column_iter())
                                     .map(|(&variance, col)| -compensated_dot(-variance, &col, &col))
                                     // Rounding errors can give a negative value, a NaN is kept.
                                     .map(|variance| if variance <= 0. { 0. } else { variance });
        let mut variances = DVector::from_iterator(inputs.nrows(), variances);
        if let Some(deviations) = self.prior_deviations(inputs, kl)
        {
            for (variance, deviation) in variances.iter_mut().zip(deviations.column_iter())
            {
                *variance += deviation.norm_squared();
            }
        }
        variances
    }

    /// Computes the mean `prior + cov(input,train) * weights`.
    fn mean_from_covariance(&self, inputs: &DMatrix<f64>, cov_train_inputs: &DMatrix<f64>) -> DVector<f64>
    {
        let mut mean = self.prior.prior(inputs);
        for (mean, covariances) in mean.iter_mut().zip(cov_train_inputs.column_iter())
        {
            *mean = compensated_dot(*mean, &covariances, &self.weights);
        }
        mean
    }

    /// Predicts both the mean and the variance of the gaussian process for each row of the input.
    ///
    /// Faster than calling `predict` and `predict_variance` separately.
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// let gp = GaussianProcess::default(training_inputs, training_outputs);
    /// let input = vec![1.];
    /// let (mean, var) = gp.predict_mean_variance(&input);
    /// println!("prediction: {} ± {}", mean, var.sqrt());
    /// ```
    ///
    /// Panics if the inputs do not have as many columns as the training inputs.
    pub fn predict_mean_variance<T: Input>(&self, inputs: &T) -> (T::OutVector, T::OutVector)
    {
        let inputs = self.convert_inputs(inputs);

        let cov_train_inputs = self.covariance_with_training(&inputs);
        let kl = self.solve_covariance(cov_train_inputs.clone());

        let mean = T::from_dvector(&self.mean_from_covariance(&inputs, &cov_train_inputs));
        let variance = T::from_dvector(&self.variances_from_kl(&inputs, &kl));
        (mean, variance)
    }

    /// Predicts the covariance matrix of the gaussian process for the rows of the input.
    ///
    /// Its diagonal is the output of [`GaussianProcess::predict_variance`], up to rounding errors.
    /// It does not include the noise either.
    ///
    /// Panics if the inputs do not have as many columns as the training inputs.
    pub fn predict_covariance<T: Input>(&self, inputs: &T) -> DMatrix<f64>
    {
        // formula : cov(input,input) - cov(input,train)*cov(train,train)^-1*cov(train,input)

        let inputs = self.convert_inputs(inputs);

        // compute the covariances
        let cov_train_inputs = self.covariance_with_training(&inputs);

        // solve linear system
        let kl = self.solve_covariance(cov_train_inputs.clone());

        // cov_inputs_inputs - (kl.transpose() * kl)
        let (mut cov_inputs_inputs, _) = self.covariance_from_kl(&inputs, &kl);
        if let Some(deviations) = self.prior_deviations(&inputs, &kl)
        {
            cov_inputs_inputs.gemm_tr(1f64, &deviations, &deviations, 1f64);
        }
        cov_inputs_inputs
    }

    /// Produces a multivariate gaussian that can be used to sample at the input points.
    ///
    /// The sampling requires a random number generator compatible with the [rand](https://crates.io/crates/rand) crate:
    ///
    /// ```rust
    /// # use friedrich::gaussian_process::GaussianProcess;
    /// # let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
    /// # let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
    /// # let gp = GaussianProcess::default(training_inputs, training_outputs);
    /// // Computes the distribution at some new coordinates.
    /// let new_inputs = vec![vec![1.], vec![2.]];
    /// let sampler = gp.sample_at(&new_inputs);
    ///
    /// // Samples from the distribution.
    /// let mut rng = rand::rng();
    /// println!("samples a vector : {:?}", sampler.sample(&mut rng));
    /// ```
    ///
    /// The samples do not include the noise, see [`GaussianProcess::predict_variance`].
    ///
    /// Panics if the inputs do not have as many columns as the training inputs.
    pub fn sample_at<T: Input>(&self, inputs: &T) -> MultivariateNormal<T>
    {
        let inputs = self.convert_inputs(inputs);

        let cov_train_inputs = self.covariance_with_training(&inputs);
        let kl = self.solve_covariance(cov_train_inputs.clone());

        // cov_inputs_inputs - (kl.transpose() * kl)
        let (mut cov, mut variances) = self.covariance_from_kl(&inputs, &kl);
        if let Some(deviations) = self.prior_deviations(&inputs, &kl)
        {
            cov.gemm_tr(1f64, &deviations, &deviations, 1f64);
            variances += DVector::from_iterator(deviations.ncols(),
                                                deviations.column_iter().map(|d| d.norm_squared()));
        }

        let mean = self.mean_from_covariance(&inputs, &cov_train_inputs);
        MultivariateNormal::with_variances(mean, cov, &variances)
    }

    //----------------------------------------------------------------------------------------------
    // FIT

    /// Fits the requested parameters and retrains the model.
    ///
    /// The noise and the kernel parameters are fitted by maximizing the [likelihood](GaussianProcess::likelihood),
    /// or the [restricted likelihood](https://en.wikipedia.org/wiki/Restricted_maximum_likelihood) if the prior is fitted, which takes its uncertainty into account.
    ///
    /// Once a prior is fitted, its weights follow the kernel and the samples, even if `fit_prior` is false.
    /// Use [`GaussianProcess::set_parameters`] to set them to a fixed value.
    ///
    /// The fit runs for a maximum of `max_iter` iterations and stops prematurely if the next one should improve the log-likelihood by less than `tolerance`
    /// or if it runs for more than `max_time`, which is checked between iterations.
    /// It also stops if it cannot find better parameters.
    ///
    /// The fit does not modify a noise of zero, and does not change the sign of a parameter (a zero can only increase) unless [`Kernel::can_change_sign`] allows it.
    /// Any other noise stays above a tiny minimum, at most about a millionth of the standard deviation of the kernel, to limit the rounding errors.
    ///
    /// Subtract the mean of inputs that are far from zero, such as timestamps, if you use [`Linear`](crate::kernel::Linear), [`Polynomial`](crate::kernel::Polynomial) or [`NeuralNetwork`](crate::kernel::NeuralNetwork): the fit can otherwise fail or treat the signal as noise.
    /// The kernels that only depend on the difference between the inputs, such as [`Gaussian`](crate::kernel::Gaussian), do not need it.
    ///
    /// The fit finds a local optimum, which depends on the initial parameters.
    ///
    /// Good default values for `max_iter`, `tolerance` and `max_time` are `100`, `0.01` and `Duration::from_secs(3600)` (one hour).
    ///
    /// Note that, if the `noise` parameter ends up unnaturally large after the fit, it is a good sign that the kernel is not adapted to the data or that its initial length scale is too large.
    ///
    /// Panics if a value that is not finite blocks the fit, see [`GaussianProcess::try_fit_parameters`].
    pub fn fit_parameters(&mut self,
                          fit_prior: bool,
                          fit_kernel: bool,
                          max_iter: usize,
                          tolerance: f64,
                          max_time: Duration)
    {
        self.try_fit_parameters(fit_prior, fit_kernel, max_iter, tolerance, max_time)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Same as [`GaussianProcess::fit_parameters`] but returns an error if a value that is not finite blocks the fit.
    ///
    /// After an error, the model keeps the best parameters that were found and stays usable, unless the fit of a custom prior gave values that are not finite.
    pub fn try_fit_parameters(&mut self,
                              fit_prior: bool,
                              fit_kernel: bool,
                              max_iter: usize,
                              tolerance: f64,
                              max_time: Duration)
                              -> Result<(), CholeskyError>
    {
        if fit_prior
        {
            // Finds the errors before the model is modified.
            self.prior_functions()?;
            self.is_prior_fitted = true;
            // Gets the original data back in order to update the prior.
            let training_outputs =
                self.training_outputs.as_vector() + self.prior.prior(&self.training_inputs.as_matrix());
            self.prior.fit(&self.training_inputs.as_matrix(), &training_outputs);
            let training_outputs = training_outputs - self.prior.prior(&self.training_inputs.as_matrix());
            check_outputs(&training_outputs)?;
            self.training_outputs.assign(&training_outputs);
            // NOTE: Adding and subtracting each time we fit a prior might be numerically unwise.
        }

        // Fit kernel and retrains model from scratch.
        let result =
            if fit_kernel { self.optimize_parameters(max_iter, tolerance, max_time) } else { Ok(()) };
        // The model must stay usable after an error.
        self.update_predictions()?;
        result
    }

    /// Updates the weights of a fitted prior and the values stored to speed up the predictions.
    /// To be called when the samples or the Cholesky decomposition change.
    ///
    /// The model is unchanged after an error.
    fn update_predictions(&mut self) -> Result<(), CholeskyError>
    {
        let fitted_prior = self.prior_basis()?.map(|basis| self.make_fitted_prior(&basis));
        if let Some(fitted_prior) = &fitted_prior
        {
            self.fit_prior_weights(fitted_prior)?;
        }
        self.fitted_prior = fitted_prior;
        self.update_weights();
        Ok(())
    }

    /// Updates the values that depend on the Cholesky decomposition and on the outputs.
    fn update_weights(&mut self)
    {
        self.weights = self.make_weights();
        let reduction = self.reduction();
        self.reference_covariances = if reduction.nb_steps() > 0
        {
            reduction.reference_covariances(self.training_inputs.as_inputs())
        }
        else
        {
            DVector::zeros(0)
        };
    }

    /// Computes `cov(train,train)^-1 * output`.
    /// If a step of the decomposition is already done, the first weight is the first value of `l^-1 * output` instead.
    ///
    /// The rounding errors of the decomposition are corrected with one step of [iterative refinement](https://en.wikipedia.org/wiki/Iterative_refinement).
    fn make_weights(&self) -> DVector<f64>
    {
        let reduction = self.reduction();
        let start = reduction.nb_steps();
        let outputs = self.training_outputs.as_vector();
        let size = outputs.nrows() - start;
        let l = self.covmat_cholesky.l_dirty();
        let l_rest = l.view((start, start), (size, size));
        let solve = |rhs: &DVector<f64>| {
            let whitened = l_rest.solve_lower_triangular(rhs).expect("The covariance matrix is singular.");
            l_rest.tr_solve_lower_triangular(&whitened).expect("The covariance matrix is singular.")
        };
        let mut outputs_rest = outputs.rows(start, size).into_owned();
        let mut weights = DVector::zeros(outputs.nrows());
        if start > 0
        {
            weights[0] = outputs[0] / l[(0, 0)];
            outputs_rest.axpy(-weights[0], &l.view((1, 0), (size, 1)).column(0), 1.);
        }
        let mut weights_rest = solve(&outputs_rest);

        // The rounding errors are negligible if the covariance matrix is far from singular.
        let smallest_pivot = l_rest.diagonal().iter().copied().fold(f64::INFINITY, f64::min);
        if smallest_pivot <= 100. * self.minimum_noise()
        {
            // formula: residuals = output - cov(train,train) * weights
            let (covariance, _) = reduction.symmetric(self.training_inputs.as_inputs().skip(start));
            let mut residuals: Vec<Dot2<f64>> =
                outputs_rest.iter().map(|&output| Dot2::from(output)).collect();
            for col in 0..size
            {
                for row in col..size
                {
                    residuals[row] = residuals[row] + (-covariance[(row, col)], weights_rest[col]);
                    if row != col
                    {
                        // This coefficient is present two times, as the matrix is symmetric.
                        residuals[col] = residuals[col] + (-covariance[(row, col)], weights_rest[row]);
                    }
                }
                // The sum of the noise and the variance would be rounded.
                let noise = noise_variance(self.noise, &self.sample_noises, start + col);
                residuals[col] = residuals[col] + (-noise, weights_rest[col]);
            }
            let residuals = DVector::from_iterator(size, residuals.into_iter().map(|r| r.dot()));

            // The correction is large if a jitter was added to the covariance matrix, it would then cancel the jitter.
            let correction = solve(&residuals);
            if correction.norm() < 0.1 * weights_rest.norm()
            {
                weights_rest += correction;
            }
        }
        weights.rows_mut(start, size).copy_from(&weights_rest);
        weights
    }

    /// Changes the Cholesky decomposition and updates the predictions.
    /// The model is unchanged after an error.
    fn set_cholesky(&mut self, cholesky: Cholesky<f64, Dyn>) -> Result<(), CholeskyError>
    {
        let previous_cholesky = std::mem::replace(&mut self.covmat_cholesky, cholesky);
        let result = self.update_predictions();
        if result.is_err()
        {
            self.covmat_cholesky = previous_cholesky;
        }
        result
    }

    /// Computes the Cholesky decomposition from the current parameters.
    fn make_cholesky(&self) -> Result<Cholesky<f64, Dyn>, CholeskyError>
    {
        make_cholesky_cov_matrix(self.training_inputs.as_inputs(), &self.kernel, |i| {
            noise_variance(self.noise, &self.sample_noises, i)
        })
    }
}
