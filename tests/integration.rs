use friedrich::gaussian_process::GaussianProcess;
use friedrich::kernel::{Gaussian, Kernel};
use nalgebra::{Dyn, U1, storage::Storage};

/// Helper: build a simple 1-D GP with known training data.
fn make_gp() -> GaussianProcess<friedrich::kernel::Gaussian, friedrich::prior::ConstantPrior>
{
    let inputs = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
    let outputs = vec![0.0, 1.0, 0.0, -1.0, 0.0];
    GaussianProcess::default(inputs, outputs)
}

#[test]
fn interpolation_and_low_variance_at_training_points()
{
    let gp = make_gp();

    let inputs = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
    let expected = [0.0, 1.0, 0.0, -1.0, 0.0];

    let means: Vec<f64> = gp.predict(&inputs);
    let vars: Vec<f64> = gp.predict_variance(&inputs);

    for (i, (mean, exp)) in means.iter().zip(expected.iter()).enumerate()
    {
        assert!((mean - exp).abs() < 0.2, "mean at training point {i}: expected ≈ {exp}, got {mean}");
    }
    for (i, v) in vars.iter().enumerate()
    {
        assert!(*v < 0.5, "variance at training point {i} should be small, got {v}");
    }
}

#[test]
fn uncertainty_grows_away_from_data()
{
    let gp = make_gp();

    // Near a training point
    let near = vec![2.01];
    let var_near: f64 = gp.predict_variance(&near);

    // Far from any training point
    let far = vec![10.0];
    let var_far: f64 = gp.predict_variance(&far);

    assert!(var_far > var_near,
            "variance far from data ({var_far}) should exceed variance near data ({var_near})");
}

#[test]
fn predict_mean_variance_matches_separate_calls()
{
    let gp = make_gp();

    let inputs = vec![vec![0.5], vec![1.5], vec![5.0]];

    let means: Vec<f64> = gp.predict(&inputs);
    let vars: Vec<f64> = gp.predict_variance(&inputs);
    let (means2, vars2): (Vec<f64>, Vec<f64>) = gp.predict_mean_variance(&inputs);

    for i in 0..inputs.len()
    {
        assert!((means[i] - means2[i]).abs() < 1e-10, "mean mismatch at {i}: {} vs {}", means[i], means2[i]);
        assert!((vars[i] - vars2[i]).abs() < 1e-10, "variance mismatch at {i}: {} vs {}", vars[i], vars2[i]);
    }
}

#[test]
fn covariance_matrix_properties()
{
    let gp = make_gp();

    let inputs = vec![vec![0.5], vec![1.5], vec![2.5], vec![3.5]];
    let cov = gp.predict_covariance(&inputs);
    let vars: Vec<f64> = gp.predict_variance(&inputs);

    let n = inputs.len();
    assert_eq!(cov.nrows(), n);
    assert_eq!(cov.ncols(), n);

    // Symmetry
    for i in 0..n
    {
        for j in 0..n
        {
            assert!((cov[(i, j)] - cov[(j, i)]).abs() < 1e-10,
                    "covariance not symmetric at ({i},{j}): {} vs {}",
                    cov[(i, j)],
                    cov[(j, i)]);
        }
    }

    // Diagonal matches predict_variance
    for i in 0..n
    {
        assert!((cov[(i, i)] - vars[i]).abs() < 1e-10,
                "diagonal {i} mismatch: cov={} var={}",
                cov[(i, i)],
                vars[i]);
    }
}

#[test]
fn adding_samples_moves_prediction()
{
    let mut gp = make_gp();

    let test_point = vec![5.0];
    let mean_before: f64 = gp.predict(&test_point);

    let new_input = vec![vec![5.0]];
    let new_output = vec![10.0];
    gp.add_samples(&new_input, &new_output);

    let mean_after: f64 = gp.predict(&test_point);

    // After observing y=10 at x=5, the prediction there should shift toward 10.
    assert!((mean_after - 10.0).abs() < (mean_before - 10.0).abs(),
            "prediction should move toward new observation: before={mean_before}, after={mean_after}");
}

#[test]
fn matern2_fit_recovers_sine()
{
    let inputs: Vec<Vec<f64>> = (0..40).map(|i| vec![i as f64 * 0.25]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| x[0].sin()).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(friedrich::kernel::Matern2::new(1.0, 1.0))
                                                      .set_noise(0.1)
                                                      .fit_kernel()
                                                      .train();

    let prediction: f64 = gp.predict(&vec![1.1]);
    let expected = 1.1f64.sin();
    assert!((prediction - expected).abs() < 0.05, "expected ≈ {expected}, got {prediction}");
    assert!(gp.kernel().ls < 100.0, "the length scale diverged: {}", gp.kernel().ls);
}

/// Helper: a sine with a small perturbation.
fn noisy_sine() -> (Vec<Vec<f64>>, Vec<f64>)
{
    let inputs: Vec<Vec<f64>> = (0..40).map(|i| vec![i as f64 * 0.25]).collect();
    let outputs = inputs.iter()
                        .enumerate()
                        .map(|(i, x)| x[0].sin() + 0.1 * ((i * 37 % 41) as f64 / 20.0 - 1.0))
                        .collect();
    (inputs, outputs)
}

#[test]
fn likelihood_matches_multivariate_normal_density()
{
    // With a zero mean, K = [[1.25, e], [e, 1.25]] where e = exp(-1/2).
    let gp = GaussianProcess::builder(vec![vec![0.0], vec![1.0]], vec![1.0, -0.5])
        .set_kernel(friedrich::kernel::Gaussian::new(1.0, 1.0))
        .set_noise(0.5)
        .train();

    let (d, e) = (1.25f64, (-0.5f64).exp());
    let determinant = d * d - e * e;
    let data_fit = (d * (1.0 + 0.25) - 2.0 * e * (1.0 * -0.5)) / determinant;
    let expected = -0.5 * (data_fit + determinant.ln() + 2.0 * (2.0 * std::f64::consts::PI).ln());
    assert!((gp.likelihood() - expected).abs() < 1e-10, "expected {expected}, got {}", gp.likelihood());
}

#[test]
fn fit_improves_likelihood_of_non_scalable_kernel()
{
    for noise in [0.1, 1.0]
    {
        let (inputs, outputs) = noisy_sine();
        let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(TestKernel::default())
                                                              .set_noise(noise)
                                                              .train();

        let before = gp.likelihood();
        gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
        assert!(gp.likelihood() > before, "noise {noise}: from {before} to {}", gp.likelihood());
        assert!(gp.noise() > 0.02 && gp.noise() < 0.2, "noise {noise} was fitted to {}", gp.noise());
    }
}

#[test]
fn one_step_fit_uses_optimal_scale()
{
    // The kernel is constant and stays constant, so one step only changes the scale.
    let (inputs, outputs) = noisy_sine();
    let build = |ampl: f64, noise: f64| {
        let kernel = friedrich::kernel::Gaussian::new(1e6, ampl);
        GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(kernel).set_noise(noise).train()
    };
    let mut gp = build(1.0, 3.0);
    gp.fit_parameters(false, true, 1, 0.0, std::time::Duration::from_secs(60));

    // The amplitude step is 10% at most, thus rescaling again must not help much.
    for factor in [0.5f64, 2.0]
    {
        let rescaled = build(gp.kernel().ampl * factor, gp.noise() * factor.sqrt());
        assert!(gp.likelihood() > rescaled.likelihood(), "a factor of {factor} improves the likelihood");
    }
}

#[test]
fn fit_does_not_depend_on_parameter_sign()
{
    let fit = |ls: f64| {
        let (inputs, outputs) = noisy_sine();
        let kernel = friedrich::kernel::Gaussian::new(ls, 1.0);
        let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(kernel).set_noise(0.1).train();
        gp.fit_parameters(false, true, 50, 0.001, std::time::Duration::from_secs(60));
        gp.kernel().ls
    };
    let (positive, negative) = (fit(0.5), fit(-0.5));
    assert!((positive + negative).abs() < 1e-9, "{positive} and {negative} should be opposite");
}

#[test]
fn identical_inputs_without_noise_are_averaged()
{
    // The covariance matrix is singular.
    let gp = GaussianProcess::builder(vec![vec![1.0], vec![1.0]], vec![0.0, 1.0]).set_noise(0.0).train();
    let prediction: f64 = gp.predict(&vec![1.0]);
    assert!((prediction - 0.5).abs() < 1e-3, "got {prediction}");
}

#[test]
fn try_train_reports_failed_decomposition()
{
    let build = |x: f64| GaussianProcess::builder(vec![vec![0.0], vec![x]], vec![0.0, 1.0]).try_train();
    assert!(build(f64::NAN).is_err());
    assert!(build(1.0).is_ok());
}

/// A gaussian kernel that cannot be rescaled and is not defined above a maximum length scale.
struct TestKernel
{
    gaussian: Gaussian,
    max_ls: f64
}

impl Default for TestKernel
{
    fn default() -> Self
    {
        TestKernel { gaussian: Gaussian::default(), max_ls: f64::INFINITY }
    }
}

impl Kernel for TestKernel
{
    fn nb_parameters(&self) -> usize
    {
        self.gaussian.nb_parameters()
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        if self.gaussian.ls > self.max_ls
        {
            f64::NAN
        }
        else
        {
            self.gaussian.constant() + self.gaussian.kernel(x, y)
        }
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        self.gaussian.gradient(x, y, gradient);
        // The derivative of the constant.
        gradient[1] += self.gaussian.ampl.signum();
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        self.gaussian.get_parameters()
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.gaussian.set_parameters(parameters)
    }
}

#[test]
fn fit_avoids_the_parameters_that_cannot_be_trained()
{
    // The best length scale is above the limit of the kernel.
    let (inputs, outputs) = noisy_sine();
    let kernel = TestKernel { gaussian: Gaussian::new(0.5, 1.0), max_ls: 1.0 };
    let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(kernel).set_noise(0.1).train();

    gp.fit_parameters(false, true, 1000, 0.0, std::time::Duration::from_secs(60));

    assert!(gp.kernel().gaussian.ls > 0.5 && gp.kernel().gaussian.ls <= 1.0,
            "got {}",
            gp.kernel().gaussian.ls);
    let prediction: f64 = gp.predict(&vec![1.05]);
    assert!((prediction - 1.05f64.sin()).abs() < 0.2, "got {prediction}");
}

/// Adds samples one at a time and refits after each of them.
fn check_repeated_fits(new_input: impl Fn(usize) -> f64)
{
    let f = |x: f64| (1.3 * x).sin();
    let inputs: Vec<Vec<f64>> = (0..5).map(|i| vec![i as f64 * 0.8]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| f(x[0])).collect();
    let mut gp = GaussianProcess::builder(inputs, outputs).train();

    for i in 0..20
    {
        let x = new_input(i);
        gp.add_samples(&vec![vec![x]], &vec![f(x)]);
        let (mean, variance): (f64, f64) = gp.predict_mean_variance(&vec![1.7]);
        assert!(mean.is_finite() && variance.is_finite(), "add_samples {i}: {mean} {variance}");

        gp.fit_parameters(true, true, 100, 0.05, std::time::Duration::from_secs(60));
        let (mean, variance): (f64, f64) = gp.predict_mean_variance(&vec![1.7]);
        assert!(mean.is_finite() && variance.is_finite(), "fit_parameters {i}: {mean} {variance}");
    }

    let prediction: f64 = gp.predict(&vec![1.7]);
    assert!((prediction - f(1.7)).abs() < 0.05, "expected ≈ {}, got {prediction}", f(1.7));
}

/// See <https://github.com/nestordemeure/friedrich/issues/52>.
#[test]
fn repeated_fits_stay_finite()
{
    check_repeated_fits(|i| (i as f64 * 0.618).fract() * 4.0);
}

/// See <https://github.com/nestordemeure/friedrich/issues/52>.
#[test]
fn repeated_fits_stay_finite_with_identical_inputs()
{
    check_repeated_fits(|_| 1.0);
}

#[test]
fn sample_at_supports_singular_covariances()
{
    let close_points: Vec<Vec<f64>> = (0..50).map(|i| vec![i as f64 * 0.05]).collect();
    for noise in [0.1, 1e-3, 1e-9]
    {
        let inputs: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64 * 0.7]).collect();
        let outputs: Vec<f64> = inputs.iter().map(|x| x[0].sin()).collect();
        let gp = GaussianProcess::builder(inputs, outputs).set_noise(noise).train();

        for points in [vec![vec![0.7]], vec![vec![1.0], vec![1.0]], close_points.clone()]
        {
            let means: Vec<f64> = gp.predict(&points);
            let variances: Vec<f64> = gp.predict_variance(&points);
            let sample = gp.sample_at(&points).sample(&mut rand::rng());
            for i in 0..points.len()
            {
                let limit = 8.0 * variances[i].max(0.0).sqrt() + 1e-4;
                assert!((sample[i] - means[i]).abs() < limit, "{} is too far from {}", sample[i], means[i]);
            }
        }
    }
}

#[test]
fn default_supports_degenerate_data()
{
    let check = |inputs: &[f64], outputs: &[f64], expected: f64| {
        let gp = GaussianProcess::default(inputs.iter().map(|&x: &f64| vec![x]).collect::<Vec<_>>(),
                                          outputs.to_vec());
        let prediction: f64 = gp.predict(&vec![1.0]);
        assert!((prediction - expected).abs() < 1e-3, "{inputs:?} {outputs:?}: got {prediction}");
    };
    check(&[1.0], &[2.0], 2.0);
    check(&[1.0, 2.0, 3.0], &[2.0, 2.0, 2.0], 2.0);
    check(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], 0.0);
    check(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0], 2.0);
}

#[test]
fn jitter_does_not_hide_small_points()
{
    // The variance of the kernel goes from 1 to 1e12.
    let f = |x: f64| 1.0 + x - 0.5 * x.powi(2) + 0.01 * x.powi(3);
    let inputs: Vec<Vec<f64>> = (0..40).map(|i| vec![10f64.powf(-2.0 + i as f64 * 0.1)]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| f(x[0])).collect();
    let kernel = friedrich::kernel::Polynomial::new(1.0, 1.0, 3.0);
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(kernel).set_noise(0.0).train();

    let (mean, variance): (f64, f64) = gp.predict_mean_variance(&vec![0.05]);
    assert!((mean - f(0.05)).abs() < 1e-6, "got {mean}, expected {}", f(0.05));
    assert!(variance < 1e-6, "got a variance of {variance}");
}

#[test]
#[should_panic(expected = "same length")]
fn rows_of_different_lengths_are_rejected()
{
    GaussianProcess::default(vec![vec![1.0], vec![2.0, 3.0]], vec![0.0, 1.0]);
}

#[test]
fn linear_and_polynomial_fits_find_the_offset()
{
    use friedrich::kernel::{Linear, Polynomial};
    let predict = |scale_x: f64, scale_y: f64, degree: Option<f64>| -> f64 {
        let inputs: Vec<Vec<f64>> = (0..20).map(|i| vec![scale_x * i as f64 / 10.0]).collect();
        let outputs: Vec<f64> = inputs.iter().map(|x| scale_y * (5.0 - 2.0 * x[0] / scale_x)).collect();
        let builder = GaussianProcess::builder(inputs, outputs).fit_kernel();
        let point = vec![scale_x * 0.55];
        let prediction: f64 = match degree
        {
            None => builder.set_kernel(Linear::default()).train().predict(&point),
            Some(d) =>
            {
                let gp = builder.set_kernel(Polynomial::new(1.0, 0.0, d)).train();
                assert_eq!(gp.kernel().d, d);
                gp.predict(&point)
            }
        };
        prediction / scale_y
    };

    let expected = 5.0 - 2.0 * 0.55;
    let linear = predict(1.0, 1.0, None);
    assert!((linear - expected).abs() < 0.1, "Linear: got {linear}");
    for (scale_x, scale_y) in [(1.0, 1.0), (100.0, 0.01), (0.01, 100.0)]
    {
        for degree in [1.0, 2.0]
        {
            let polynomial = predict(scale_x, scale_y, Some(degree));
            assert!((polynomial - expected).abs() < 0.1, "Polynomial {degree}: got {polynomial}");
        }
    }
}

#[test]
fn ard_fit_finds_the_useful_dimension()
{
    let inputs: Vec<Vec<f64>> =
        (0..50).map(|i| vec![i as f64 * 0.12, 100.0 * ((i * 17 % 50) as f64 / 50.0)]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| x[0].sin()).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(friedrich::kernel::GaussianArd::default())
                                                      .fit_kernel()
                                                      .train();
    // Relative to the range of each dimension.
    let (useful, useless) = (gp.kernel().ls[0] / 6.0, gp.kernel().ls[1] / 100.0);
    assert!(useless > 5.0 * useful, "useful {useful}, useless {useless}");
}

#[test]
fn periodic_kernel_extrapolates()
{
    let inputs: Vec<Vec<f64>> = (0..40).map(|i| vec![i as f64 * 0.1]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| (std::f64::consts::PI * x[0]).sin()).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(friedrich::kernel::Periodic::new(1.0,
                                                                                                   2.1, 1.0))
                                                      .fit_kernel()
                                                      .train();
    let prediction: f64 = gp.predict(&vec![8.5]);
    assert!((prediction - 1.0).abs() < 0.1, "got {prediction} with a period of {}", gp.kernel().period);
}

#[test]
fn fits_do_not_depend_on_the_scale_of_the_data()
{
    use friedrich::kernel::{KernelArith, Matern2, RationalQuadratic};
    let error = |scale_x: f64, scale_y: f64, use_product: bool| -> f64 {
        let (inputs, outputs) = noisy_sine();
        let inputs: Vec<Vec<f64>> = inputs.iter().map(|x| vec![scale_x * x[0]]).collect();
        let outputs: Vec<f64> = outputs.iter().map(|y| scale_y * y).collect();
        let builder = GaussianProcess::builder(inputs, outputs).fit_kernel().fit_prior();
        let point = vec![scale_x * 1.1];
        let prediction: f64 = if use_product
        {
            let kernel = KernelArith(Gaussian::default()) * KernelArith(Matern2::default());
            builder.set_kernel(kernel).train().predict(&point)
        }
        else
        {
            builder.set_kernel(RationalQuadratic::default()).train().predict(&point)
        };
        (prediction / scale_y - 1.1f64.sin()).abs()
    };
    for (scale_x, scale_y) in [(1.0, 1.0), (1000.0, 0.01), (0.001, 100.0)]
    {
        for use_product in [true, false]
        {
            let error = error(scale_x, scale_y, use_product);
            assert!(error < 0.1, "scales {scale_x} {scale_y}, product {use_product}: error {error}");
        }
    }
}

#[test]
fn each_column_can_have_its_own_kernel()
{
    use friedrich::kernel::{GaussianArd, Hamming, KernelArith, OnColumns, Periodic};
    // Periodic in the first column, with an offset that depends on the category in the second.
    let f = |x: f64, category: usize| (std::f64::consts::PI * x).sin() + [0.0, 3.0, 1.0][category];
    let inputs: Vec<Vec<f64>> = (0..45).map(|i| vec![(i * 17 % 45) as f64 * 0.1, (i % 3) as f64]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| f(x[0], x[1] as usize)).collect();

    let time = OnColumns::new(vec![0], Periodic::new(1.0, 2.0, 1.0));
    let category = OnColumns::new(vec![1], Hamming::default());
    let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(KernelArith(time)
                                                                                  + KernelArith(category))
                                                                      .fit_kernel()
                                                                      .fit_prior()
                                                                      .train();
    for category in 0..3
    {
        let prediction: f64 = gp.predict(&vec![2.25, category as f64]);
        let expected = f(2.25, category);
        assert!((prediction - expected).abs() < 0.05,
                "category {category}: got {prediction}, not {expected}");
    }

    // The length scales match the number of selected columns.
    let ard = OnColumns::new(vec![0], GaussianArd::default());
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(ard).fit_kernel().train();
    assert_eq!(gp.kernel().kernel.ls.len(), 1);
}

#[test]
fn a_fit_never_reduces_the_likelihood()
{
    use friedrich::kernel::Periodic;
    // The likelihood changes quickly with the period, large steps go past the best one.
    let inputs: Vec<Vec<f64>> = (0..45).map(|i| vec![(i * 17 % 45) as f64 * 0.1]).collect();
    let outputs: Vec<f64> = inputs.iter().map(|x| (std::f64::consts::PI * x[0]).sin()).collect();
    for (max_iter, tolerance) in [(3, 0.05), (30, 0.0), (300, 0.0)]
    {
        let mut gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(Periodic::new(1.0,
                                                                                                        2.0,
                                                                                                        1.0))
                                                                              .set_noise(0.1)
                                                                              .train();
        let before = gp.likelihood();
        gp.fit_parameters(false, true, max_iter, tolerance, std::time::Duration::from_secs(60));
        assert!(gp.likelihood() >= before, "{max_iter} steps: from {before} to {}", gp.likelihood());
    }
}

#[test]
fn model_is_unchanged_after_failed_addition()
{
    let kernel = friedrich::kernel::Polynomial::new(1.0, 1.0, 2.0);
    let mut gp = GaussianProcess::builder(vec![vec![1.0], vec![2.0]], vec![1.0, 0.0]).set_kernel(kernel)
                                                                                     .set_noise(0.1)
                                                                                     .train();
    let point = vec![1.5];
    let expected: (f64, f64) = gp.predict_mean_variance(&point);

    // The covariance is not finite.
    assert!(gp.try_add_samples(&vec![1e200], &1.0).is_err());
    assert_eq!(gp.predict_mean_variance(&point), expected);

    // The model can still grow.
    assert!(gp.try_add_samples(&vec![1.5], &3.0).is_ok());
    assert!((gp.predict(&point) - 3.0).abs() < (expected.0 - 3.0).abs());
}

#[test]
fn predictions_follow_every_update()
{
    // Compares with a model that is trained from scratch.
    let check =
        |gp: &GaussianProcess<Gaussian, friedrich::prior::ConstantPrior>, inputs: &[f64], outputs: &[f64]| {
            let inputs: Vec<Vec<f64>> = inputs.iter().map(|&x: &f64| vec![x]).collect();
            let expected = GaussianProcess::builder(inputs, outputs.to_vec()).set_kernel(*gp.kernel())
                                                                             .set_noise(gp.noise())
                                                                             .set_prior(gp.prior().clone())
                                                                             .train();
            let points = vec![vec![0.3], vec![2.2], vec![9.0]];
            let (means, expected_means) = (gp.predict(&points), expected.predict(&points));
            for (mean, expected) in means.iter().zip(&expected_means)
            {
                assert!((mean - expected).abs() < 1e-9, "got {means:?}, expected {expected_means:?}");
            }
        };
    let (mut inputs, mut outputs) = (vec![0.0, 1.0, 2.0], vec![3.0, 4.0, 2.0]);
    let mut gp =
        GaussianProcess::builder(vec![vec![0.0], vec![1.0], vec![2.0]], outputs.clone()).set_noise(0.1)
                                                                                        .train();
    check(&gp, &inputs, &outputs);
    for (fit_prior, fit_kernel) in [(true, false), (false, true), (true, true)]
    {
        let (x, y) = (inputs.len() as f64, 1.0);
        gp.add_samples(&vec![x], &y);
        inputs.push(x);
        outputs.push(y);
        check(&gp, &inputs, &outputs);
        gp.fit_parameters(fit_prior, fit_kernel, 10, 0.05, std::time::Duration::from_secs(60));
        check(&gp, &inputs, &outputs);
    }
}

#[test]
fn set_parameters_is_equivalent_to_a_new_model()
{
    use friedrich::prior::ConstantPrior;
    let (inputs, outputs) = noisy_sine();
    let point = vec![1.1];
    let mut gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).fit_kernel().fit_prior().train();
    gp.set_parameters(ConstantPrior::new(2.0), Gaussian::new(3.0, 0.5), 0.4);

    let new = GaussianProcess::new(ConstantPrior::new(2.0), Gaussian::new(3.0, 0.5), 0.4, inputs, outputs);
    let (mean, variance): (f64, f64) = gp.predict_mean_variance(&point);
    let (expected_mean, expected_variance): (f64, f64) = new.predict_mean_variance(&point);
    assert!((mean - expected_mean).abs() < 1e-9, "mean {mean}, expected {expected_mean}");
    assert!((variance - expected_variance).abs() < 1e-9, "variance {variance}, expected {expected_variance}");
    assert!((gp.likelihood() - new.likelihood()).abs() < 1e-9);

    // The model is unchanged after an error.
    assert!(gp.try_set_parameters(ConstantPrior::default(), Gaussian::new(f64::NAN, 1.0), 0.1).is_err());
    assert_eq!(gp.predict_mean_variance(&point), (mean, variance));
    assert_eq!((gp.kernel().ls, gp.noise()), (3.0, 0.4));
}

#[test]
fn constant_sample_noises_are_equivalent_to_the_noise()
{
    let (inputs, outputs) = noisy_sine();
    let points = vec![vec![1.1], vec![20.0]];
    let expected = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_noise(0.5).train();

    // The variances are added: 0.3² + 0.4² = 0.5²
    let mut gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_noise(0.3)
                                                                          .set_sample_noises(&[0.4; 40])
                                                                          .train();
    assert!((gp.likelihood() - expected.likelihood()).abs() < 1e-9);
    let (means, variances): (Vec<f64>, Vec<f64>) = gp.predict_mean_variance(&points);
    let (expected_means, expected_variances): (Vec<f64>, Vec<f64>) = expected.predict_mean_variance(&points);
    for i in 0..points.len()
    {
        assert!((means[i] - expected_means[i]).abs() < 1e-9);
        assert!((variances[i] - expected_variances[i]).abs() < 1e-9);
    }

    // The fit keeps the noise of the samples.
    gp.fit_parameters(true, true, 20, 0.0, std::time::Duration::from_secs(60));
    assert_eq!(gp.sample_noises(), Some([0.4; 40].as_slice()));
    assert!(gp.likelihood() > expected.likelihood());
    let refitted =
        GaussianProcess::new(gp.prior().clone(), *gp.kernel(), gp.noise().hypot(0.4), inputs, outputs);
    assert!((gp.likelihood() - refitted.likelihood()).abs() < 1e-9);
}

#[test]
fn precise_samples_have_more_weight()
{
    // The same input is measured two times.
    let build = |noises: &[f64]| {
        GaussianProcess::builder(vec![vec![1.0], vec![1.0]], vec![0.0, 1.0]).set_kernel(Gaussian::new(1.0,
                                                                                                      1e6))
                                                                            .set_sample_noises(noises)
                                                                            .train()
    };
    // The mean is weighted by the inverse of the variances: 1 / (1 + 0.5²) = 0.8
    let gp = build(&[1.0, 0.5]);
    assert_eq!(gp.noise(), 0.0);
    assert!((gp.predict(&vec![1.0]) - 0.8).abs() < 1e-3);

    // Adding the samples one by one gives the same model.
    let mut grown = GaussianProcess::builder(vec![vec![1.0]], vec![0.0]).set_kernel(Gaussian::new(1.0, 1e6))
                                                                        .set_sample_noises(&[1.0])
                                                                        .train();
    grown.add_noisy_samples(&vec![1.0], &1.0, &[0.5]);
    assert!((grown.predict(&vec![1.0]) - gp.predict(&vec![1.0])).abs() < 1e-9);
    assert_eq!(grown.sample_noises(), gp.sample_noises());

    // The model is unchanged after an error.
    assert!(grown.try_add_noisy_samples(&vec![f64::NAN], &1.0, &[0.5]).is_err());
    assert_eq!(grown.sample_noises(), gp.sample_noises());
}

#[test]
fn a_fit_with_sample_noises_improves_the_likelihood()
{
    // The second half of the data has large errors.
    let (inputs, _) = noisy_sine();
    let noises: Vec<f64> = (0..40).map(|i| if i < 20 { 0.01 } else { 1.0 }).collect();
    let outputs: Vec<f64> = inputs.iter()
                                  .zip(&noises)
                                  .enumerate()
                                  .map(|(i, (x, s))| x[0].sin() + s * ((i * 37 % 41) as f64 / 12.0 - 1.7))
                                  .collect();
    let fit =
        |builder: friedrich::gaussian_process::GaussianProcessBuilder<Gaussian,
                                                             friedrich::prior::ConstantPrior>| {
            builder.fit_kernel().train()
        };
    let known = fit(GaussianProcess::builder(inputs.clone(), outputs.clone()).set_sample_noises(&noises));
    let unknown = fit(GaussianProcess::builder(inputs, outputs));
    assert_eq!(known.noise(), 0.0);
    assert!(known.likelihood() > unknown.likelihood() + 10.0);
    let error = |gp: &GaussianProcess<Gaussian, friedrich::prior::ConstantPrior>| {
        (gp.predict(&vec![2.1]) - 2.1f64.sin()).abs()
    };
    assert!(error(&known) < 0.02 && error(&known) < error(&unknown), "{} {}", error(&known), error(&unknown));
}

#[test]
fn sample_at_supports_certain_predictions()
{
    // Without a constant term, the output is known to be zero at zero.
    let gp =
        GaussianProcess::builder(vec![vec![1.0]], vec![1.0]).set_kernel(friedrich::kernel::Linear::new(0.0))
                                                            .set_noise(0.1)
                                                            .train();
    let sample: f64 = gp.sample_at(&vec![0.0]).sample(&mut rand::rng());
    assert_eq!(sample, 0.0);
    let samples: Vec<f64> = gp.sample_at(&vec![vec![0.0], vec![1.0]]).sample(&mut rand::rng());
    assert!(samples[0].abs() < 1e-5 && samples[1].is_finite(), "got {samples:?}");
}

#[test]
fn empty_batches_are_supported()
{
    let mut gp = make_gp();
    let empty: Vec<Vec<f64>> = vec![];
    let expected: f64 = gp.predict(&vec![1.5]);
    gp.add_samples(&empty, &vec![]);
    gp.add_noisy_samples(&empty, &vec![], &[]);
    assert_eq!(gp.predict(&vec![1.5]), expected);

    assert!(gp.predict(&empty).is_empty());
    assert!(gp.predict_variance(&empty).is_empty());
    assert_eq!(gp.predict_covariance(&empty).shape(), (0, 0));
    assert!(gp.sample_at(&empty).sample(&mut rand::rng()).is_empty());
}

#[test]
#[should_panic(expected = "at least one sample")]
fn training_without_samples_is_rejected()
{
    GaussianProcess::default(Vec::<Vec<f64>>::new(), vec![]);
}

#[test]
fn a_clone_is_independent()
{
    let gp = make_gp();
    let point = vec![5.0];
    let before: f64 = gp.predict(&point);
    let mut clone = gp.clone();
    clone.add_samples(&point, &10.0);
    assert!(clone.predict(&point) > before + 1.0);
    assert_eq!(gp.predict(&point), before);

    // The debug output contains the parameters but not the data.
    let debug = format!("{gp:?}");
    assert!(debug.contains("SquaredExp") && debug.contains("nb_samples: 5"), "{debug}");
    assert!(debug.len() < 300, "{debug}");
}

#[test]
fn variances_are_never_negative()
{
    for nb_samples in [5, 10, 20, 40]
    {
        for ls in [0.3, 1.0, 3.0]
        {
            let inputs: Vec<_> = (0..nb_samples).map(|i| vec![i as f64 / 4.]).collect();
            let outputs: Vec<_> = inputs.iter().map(|x| x[0].sin()).collect();
            let gp = GaussianProcess::builder(inputs.clone(), outputs).set_kernel(Gaussian::new(ls, 1.0))
                                                                      .set_noise(0.0)
                                                                      .train();
            assert!(gp.predict_variance(&inputs).iter().all(|&v| v >= 0.));
            assert!(gp.predict_mean_variance(&inputs).1.iter().all(|&v| v >= 0.));
        }
    }
}

/// A sine with an alternating noise of 0.3.
fn make_noisy_sine() -> (Vec<Vec<f64>>, Vec<f64>)
{
    let inputs: Vec<_> = (0..40).map(|i| vec![0.15 * i as f64]).collect();
    let outputs = (0..40).map(|i| (0.15 * i as f64).sin() + if i % 2 == 0 { 0.3 } else { -0.3 }).collect();
    (inputs, outputs)
}

#[test]
fn noise_can_be_fitted_after_a_start_from_identical_outputs()
{
    let (inputs, outputs) = make_noisy_sine();
    for nb_starts in [1, 2]
    {
        // The sine is zero for these inputs.
        let start_inputs: Vec<_> = (1..=nb_starts).map(|i| vec![-std::f64::consts::PI * i as f64]).collect();
        let mut gp = GaussianProcess::default(start_inputs, vec![0.0; nb_starts]);
        gp.add_samples(&inputs, &outputs);
        gp.fit_parameters(true, true, 1000, 0.001, std::time::Duration::from_secs(60));
        assert!((0.2..0.5).contains(&gp.noise()), "noise: {}", gp.noise());
    }
}

#[test]
fn zero_noise_is_not_fitted()
{
    let (inputs, outputs) = make_noisy_sine();
    let gp = GaussianProcess::builder(inputs, outputs).set_noise(0.0).fit_kernel().train();
    assert_eq!(gp.noise(), 0.0);
}

#[test]
fn outputs_that_are_not_finite_are_rejected()
{
    use friedrich::prior::ConstantPrior;
    let mut gp = make_gp();
    let expected = gp.predict(&vec![2.5]);
    for value in [f64::NAN, f64::INFINITY]
    {
        let inputs = vec![vec![0.0], vec![1.0], vec![2.0]];
        let outputs = vec![1.0, value, 0.0];
        assert!(GaussianProcess::builder(inputs.clone(), outputs.clone()).try_train().is_err());
        assert!(GaussianProcess::builder(inputs.clone(), outputs.clone()).fit_kernel()
                                                                         .fit_prior()
                                                                         .try_train()
                                                                         .is_err());
        assert!(GaussianProcess::builder(inputs, outputs).set_noise(0.1).try_train().is_err());

        assert!(gp.try_add_samples(&vec![1.5], &value).is_err());
        assert!(gp.try_add_noisy_samples(&vec![1.5], &value, &[0.1]).is_err());
        assert!(gp.try_set_parameters(ConstantPrior::new(value), *gp.kernel(), gp.noise()).is_err());
        assert_eq!(gp.predict(&vec![2.5]), expected);
    }
}

#[test]
fn exponential_fit_does_not_depend_on_the_scale_of_the_inputs()
{
    let (inputs, outputs) = make_noisy_sine();
    let likelihood = |scale: f64| {
        let inputs: Vec<_> = inputs.iter().map(|x| vec![x[0] * scale]).collect();
        GaussianProcess::builder(inputs, outputs.clone()).set_kernel(friedrich::kernel::Exponential::default())
                                                         .fit_kernel()
                                                         .train()
                                                         .likelihood()
    };
    let expected = likelihood(1.0);
    for scale in [1e-8, 1e8]
    {
        assert!((likelihood(scale) - expected).abs() < 1e-3);
    }
}

#[test]
fn period_can_be_fitted_from_an_imprecise_value()
{
    use friedrich::kernel::Periodic;
    let inputs: Vec<_> = (0..100).map(|i| vec![-3. + 0.06 * i as f64]).collect();
    let outputs: Vec<_> =
        inputs.iter()
              .enumerate()
              .map(|(i, x)| (4. * std::f64::consts::PI * x[0]).sin() + if i % 2 == 0 { 0.1 } else { -0.1 })
              .collect();
    for period in [0.48, 0.51, 0.525]
    {
        let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(Periodic::new(1.,
                                                                                                    period,
                                                                                                    1.))
                                                                          .fit_kernel()
                                                                          .train();
        assert!((gp.kernel().period - 0.5).abs() < 1e-3, "from {period} to {}", gp.kernel().period);
    }
}

#[test]
fn parameters_that_start_at_zero_are_fitted()
{
    let inputs: Vec<_> = (0..20).map(|i| vec![i as f64 * 0.1 - 1.]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| x[0] + 1.).collect();
    let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(friedrich::kernel::Linear::new(0.))
                                                          .set_noise(0.1)
                                                          .train();
    gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
    assert!(gp.kernel().c > 0.1, "c: {}", gp.kernel().c);
}

#[test]
fn fit_of_an_invalid_kernel_keeps_reasonable_predictions()
{
    use friedrich::kernel::HyperTan;
    // The covariance of this kernel has negative eigenvalues, the noise can hide them.
    let inputs: Vec<_> = (0..40).map(|i| vec![-1. + 0.05 * i as f64]).collect();
    let outputs: Vec<_> =
        inputs.iter().enumerate().map(|(i, x)| 2. * x[0] + if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
    for (alpha, c, noise) in [(1., 0., 1.), (0.1, 0.5, 1.), (0.1, 0., 0.3)]
    {
        let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(HyperTan::new(alpha,
                                                                                                    c))
                                                                          .set_noise(noise)
                                                                          .fit_kernel()
                                                                          .train();
        for (x, prediction) in inputs.iter().zip(gp.predict(&inputs))
        {
            assert!((prediction - 2. * x[0]).abs() < 1., "at {x:?}: {prediction}");
        }
    }
}

/// A linear kernel around a center: k(x,y) = A (x-c)(y-c)
#[derive(Clone, Debug)]
struct Centered
{
    center: f64,
    ampl: f64
}

impl Default for Centered
{
    fn default() -> Self
    {
        Centered { center: 0., ampl: 1. }
    }
}

impl Kernel for Centered
{
    fn nb_parameters(&self) -> usize
    {
        2
    }

    fn kernel(&self, x: &[f64], y: &[f64]) -> f64
    {
        self.ampl.abs() * (x[0] - self.center) * (y[0] - self.center)
    }

    fn gradient(&self, x: &[f64], y: &[f64], gradient: &mut [f64])
    {
        let (a, b) = (x[0] - self.center, y[0] - self.center);
        gradient[0] = -self.ampl.abs() * (a + b);
        gradient[1] = self.ampl.signum() * a * b;
    }

    fn get_parameters(&self) -> Vec<f64>
    {
        vec![self.center, self.ampl]
    }

    fn set_parameters(&mut self, parameters: &[f64])
    {
        self.center = parameters[0];
        self.ampl = parameters[1];
    }

    fn can_change_sign(&self, parameter: usize) -> bool
    {
        parameter == 0
    }
}

#[test]
fn some_parameters_can_change_sign()
{
    use friedrich::kernel::{Constant, KernelArith, OnColumns};
    let noise = |i: usize| if i.is_multiple_of(2) { 0.05 } else { -0.05 };
    for scale in [1e-3, 1., 1e3]
    {
        for (start, center) in [(0.5, -0.4), (-0.5, 0.4), (0., -0.4), (0., 0.4)]
        {
            let inputs: Vec<_> = (0..30).map(|i| vec![(i as f64 / 15. - 1.) * scale]).collect();
            let outputs: Vec<_> = (0..30).map(|i| 2. * (inputs[i][0] / scale - center) + noise(i)).collect();
            let start = Centered { center: start * scale, ampl: 1. / (scale * scale) };

            let mut gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(start.clone())
                                                                                  .set_noise(0.1)
                                                                                  .train();
            gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
            let found = gp.kernel().center / scale;
            assert!((found - center).abs() < 0.05, "scale {scale}: {found}, expected {center}");

            // The combined kernels use the right index.
            let kernel = KernelArith(Constant::default()) * KernelArith(OnColumns::new(vec![0], start));
            let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(kernel).set_noise(0.1).train();
            gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
            let found = gp.kernel().get_parameters()[1] / scale;
            assert!((found - center).abs() < 0.05, "combined, scale {scale}: {found}, expected {center}");
        }
    }
}

#[test]
fn fit_recovers_from_a_noise_that_is_too_small()
{
    use friedrich::kernel::{Linear, Polynomial};
    use friedrich::prior::ZeroPrior;
    let max_time = std::time::Duration::from_secs(60);
    let inputs: Vec<_> = (0..30).map(|i| vec![-2. + 4. * i as f64 / 29.]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| x[0] * x[0]).collect();
    for noise in [1e-7, 4e-7, 1e-5]
    {
        let prior = ZeroPrior::default();
        let mut gp = GaussianProcess::new(prior, Linear::new(2.), noise, inputs.clone(), outputs.clone());
        gp.fit_parameters(false, true, 100, 0.01, max_time);
        assert!(gp.likelihood() > -60., "from a noise of {noise}: {}", gp.likelihood());
    }

    // The first fit gives a very small noise, as the kernel is perfect for the first samples.
    let exact: Vec<_> = inputs.iter().map(|x| 2. * x[0] + 1.).collect();
    let mut linear = GaussianProcess::builder(inputs.clone(), exact.clone()).set_kernel(Linear::default())
                                                                            .fit_kernel()
                                                                            .train();
    linear.add_samples(&inputs, &outputs);
    linear.fit_parameters(false, true, 100, 0.01, max_time);
    assert!(linear.noise() > 0.1, "noise: {}", linear.noise());
    let mut polynomial = GaussianProcess::builder(inputs.clone(), exact).set_kernel(Polynomial::default())
                                                                        .fit_kernel()
                                                                        .train();
    polynomial.add_samples(&inputs, &outputs);
    polynomial.fit_parameters(false, true, 100, 0.01, max_time);
    assert!(polynomial.noise() > 0.1, "noise: {}", polynomial.noise());
}

#[test]
fn negative_zero_is_a_zero()
{
    let (inputs, outputs) = make_noisy_sine();
    let fit = |ampl: f64| {
        let mut gp =
            GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(Gaussian::new(1., ampl))
                                                                     .set_noise(0.1)
                                                                     .train();
        gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
        gp.likelihood()
    };
    assert_eq!(fit(-0.), fit(0.));
}

#[test]
fn linear_prior_supports_inputs_that_are_far_from_zero()
{
    use friedrich::prior::{LinearPrior, Prior};
    use nalgebra::{DMatrix, DVector};
    // Timestamps in seconds and in milliseconds.
    for (start, day) in [(1.7e9, 86400.), (1.7e12, 86400e3)]
    {
        let inputs = DMatrix::from_fn(30, 1, |i, _| start + day * i as f64);
        let outputs = DVector::from_fn(30, |i, _| 10. + i as f64);
        let mut prior = LinearPrior::default(1);
        prior.fit(&inputs, &outputs);
        let prediction = prior.prior(&DMatrix::from_element(1, 1, start + 365. * day))[0];
        assert!((prediction - 375.).abs() < 1e-3, "predicted {prediction}");
    }

    // Columns of very different scales, the last one is constant and has no influence.
    let inputs = DMatrix::from_fn(30, 3, |i, j| match j
    {
        0 => 1e-4 * i as f64,
        1 => 1e9 * (i * i % 7) as f64,
        _ => 0.1
    });
    let outputs = DVector::from_fn(30, |i, _| 3. + 1e4 * inputs[(i, 0)] + 1e-9 * inputs[(i, 1)]);
    let mut prior = LinearPrior::default(3);
    prior.fit(&inputs, &outputs);
    assert!((prior.weights[0] - 1e4).abs() < 1e-6, "{prior:?}");
    assert!((prior.weights[1] - 1e-9).abs() < 1e-18, "{prior:?}");
    assert_eq!(prior.weights[2], 0.);
    assert!((prior.intercept - 3.).abs() < 1e-9, "{prior:?}");
}

/// A prior whose fit fails.
struct BrokenPrior(f64);

impl friedrich::prior::Prior for BrokenPrior
{
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, input: &friedrich::SMatrix<S>) -> nalgebra::DVector<f64>
    {
        nalgebra::DVector::from_element(input.nrows(), self.0)
    }

    fn fit<SM: Storage<f64, Dyn, Dyn> + Clone, SV: Storage<f64, Dyn, U1>>(&mut self,
                                                                          _training_inputs: &friedrich::SMatrix<SM>,
                                                                          _training_outputs: &friedrich::SVector<SV>)
    {
        self.0 = f64::NAN;
    }
}

#[test]
fn fitted_prior_that_is_not_finite_is_an_error()
{
    let (inputs, outputs) = make_noisy_sine();
    let prior = BrokenPrior(0.);
    let builder = GaussianProcess::builder(inputs, outputs).set_prior(prior).fit_prior();
    assert!(builder.try_train().is_err());
}

#[test]
#[should_panic(expected = "OnColumns: there is no column 3")]
fn on_columns_names_the_missing_column()
{
    let (inputs, outputs) = make_noisy_sine();
    let kernel = friedrich::kernel::OnColumns::new(vec![3], Gaussian::default());
    let _ = GaussianProcess::builder(inputs, outputs).set_kernel(kernel).fit_kernel().try_train();
}

#[test]
fn columns_that_are_constant_up_to_rounding_errors_are_ignored()
{
    use friedrich::kernel::GaussianArd;
    use friedrich::prior::{LinearPrior, Prior};
    use nalgebra::{DMatrix, DVector};
    let inputs = DMatrix::from_column_slice(4, 1, &[0.3, 0.1 + 0.2, 0.3, 0.3]);
    let mut prior = LinearPrior::default(1);
    prior.fit(&inputs, &DVector::from_vec(vec![1., 2., 1., 1.]));
    assert_eq!(prior.weights[0], 0.);
    assert!((prior.intercept - 1.25).abs() < 1e-12);

    let inputs: Vec<_> = (0..10).map(|i| vec![0.6 * i as f64, 0.1]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| x[0].sin()).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(GaussianArd::default())
                                                      .fit_kernel()
                                                      .fit_prior()
                                                      .train();
    assert!((gp.predict(&vec![2., 0.101]) - 2f64.sin()).abs() < 0.05, "{:?}", gp.kernel());
}

#[test]
fn samples_can_be_drawn_from_an_ill_conditioned_model()
{
    let inputs: Vec<_> = [0.07556948046313106,
                          -0.46275397082129466,
                          0.2585495413798393,
                          0.0942153396189116,
                          0.052318427551008684,
                          -0.2824028903557565,
                          0.9961227856512294,
                          0.3569007390845089,
                          0.5781104767056391].iter()
                                             .map(|&x: &f64| vec![x])
                                             .collect();
    let outputs: Vec<_> = inputs.iter().map(|x| (3. * x[0]).sin()).collect();
    let points: Vec<_> = (0..200).map(|i| vec![-1. + 2. * i as f64 / 199.]).collect();
    let exact = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_noise(0.)
                                                                         .fit_kernel()
                                                                         .fit_prior()
                                                                         .train();
    for gp in [GaussianProcess::default(inputs, outputs), exact]
    {
        let sample = gp.sample_at(&points).sample(&mut rand::rng());
        for (x, y) in points.iter().zip(sample)
        {
            assert!((y - (3. * x[0]).sin()).abs() < 0.5, "at {x:?}: {y}");
        }
    }
}

#[test]
fn small_noise_does_not_give_an_absurd_amplitude()
{
    use friedrich::kernel::Periodic;
    let inputs: Vec<_> = (0..40).map(|i| vec![((i * 7919) % 600) as f64 - 300. + 0.01 * i as f64]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| (x[0] / 100.).sin()).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(Periodic::default())
                                                      .set_noise(1e-6)
                                                      .fit_kernel()
                                                      .fit_prior()
                                                      .train();
    assert!(gp.kernel().ampl.abs() < 100., "{:?}", gp.kernel());
}

#[test]
fn fit_does_not_depend_on_the_offset_of_the_outputs()
{
    use friedrich::kernel::Linear;
    let fit = |offset: f64| {
        let inputs: Vec<_> = (0..60).map(|i| vec![-3. + 0.1 * i as f64]).collect();
        let outputs: Vec<_> =
            (0..60).map(|i| offset + 2. * inputs[i][0] + 0.1 * (i as f64 * 1.7).sin()).collect();
        GaussianProcess::builder(inputs, outputs).set_kernel(Linear::default())
                                                 .fit_kernel()
                                                 .fit_prior()
                                                 .train()
    };
    let expected = fit(0.);
    let gp = fit(1e6);
    assert!((gp.likelihood() - expected.likelihood()).abs() < 0.1,
            "{} instead of {}",
            gp.likelihood(),
            expected.likelihood());
}

#[test]
fn linear_prior_reports_inputs_that_are_not_finite()
{
    use friedrich::prior::LinearPrior;
    for value in [f64::NAN, f64::INFINITY]
    {
        let inputs = vec![vec![1., 2., 3.], vec![4., value, 6.], vec![7., 9., 1.]];
        let result = GaussianProcess::builder(inputs, vec![0., 1., 2.]).set_prior(LinearPrior::default(3))
                                                                       .fit_prior()
                                                                       .try_train();
        assert!(result.is_err());
    }
}

#[test]
fn small_signal_is_found_behind_a_large_trend()
{
    use friedrich::kernel::Matern2;
    use friedrich::prior::LinearPrior;
    let signal = |x: f64| (2. * x).sin();
    for slope in [0., 1e3, 1e4]
    {
        let inputs: Vec<_> = (0..50).map(|i| vec![i as f64 * 0.2]).collect();
        let outputs: Vec<_> =
            (0..50).map(|i| slope * inputs[i][0] + signal(inputs[i][0]) + 0.05 * (i as f64 * 7.3).sin())
                   .collect();
        let gp = GaussianProcess::builder(inputs, outputs).set_prior(LinearPrior::default(1))
                                                          .fit_prior()
                                                          .set_kernel(Matern2::default())
                                                          .fit_kernel()
                                                          .train();
        let prediction: f64 = gp.predict(&vec![3.9]);
        assert!((prediction - slope * 3.9 - signal(3.9)).abs() < 0.1, "slope {slope}: {prediction}");
    }
}

#[test]
fn fit_does_not_set_the_noise_to_zero()
{
    let start: Vec<_> = (0..10).map(|i| vec![-0.7 * i as f64]).collect();
    let mut gp = GaussianProcess::builder(start, vec![5.; 10]).set_noise(1e-6).fit_kernel().train();
    assert!(gp.noise() > 0.);
    let (inputs, outputs) = make_noisy_sine();
    gp.add_samples(&inputs, &outputs);
    gp.fit_parameters(true, true, 100, 0.01, std::time::Duration::from_secs(60));
    assert!(gp.noise() > 0.1, "noise: {}", gp.noise());
}

#[test]
fn default_model_does_not_mistake_a_signal_for_noise()
{
    for phase in 0..10
    {
        let signal = |x: f64| (2. * x + 0.6 * phase as f64).sin();
        let inputs: Vec<_> = (0..40).map(|i| vec![0.25 * i as f64]).collect();
        let outputs: Vec<_> =
            inputs.iter().enumerate().map(|(i, x)| signal(x[0]) + 0.3 * (i as f64 * 7.3).sin()).collect();
        let gp = GaussianProcess::default(inputs, outputs);
        assert!(gp.noise() < 0.4, "phase {phase}: noise {}, {:?}", gp.noise(), gp.kernel());
    }
}

/// Samples with a precise and a noisy sensor, whose noises are 0.05 and 2.
fn make_two_sensors() -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>)
{
    let inputs: Vec<_> = (0..40).map(|i| vec![0.1 * i as f64]).collect();
    let noises: Vec<_> = (0..40).map(|i| if i % 2 == 0 { 0.05 } else { 2. }).collect();
    let outputs =
        (0..40).map(|i| 3. + 2. * inputs[i][0] + noises[i] * (0.5 + (i as f64 * 7.3).sin())).collect();
    (inputs, outputs, noises)
}

#[test]
fn priors_are_the_most_likely_ones_if_the_samples_have_different_noises()
{
    use friedrich::prior::{ConstantPrior, LinearPrior};
    use nalgebra::DVector;
    let (inputs, outputs, noises) = make_two_sensors();
    for fit_kernel in [false, true]
    {
        let builder = || {
            let builder =
                GaussianProcess::builder(inputs.clone(), outputs.clone()).set_sample_noises(&noises)
                                                                         .fit_prior();
            if fit_kernel { builder.fit_kernel() } else { builder }
        };

        let mut gp = builder().train();
        let (c, kernel, best) = (gp.prior().c, *gp.kernel(), gp.likelihood());
        for step in [-0.01, 0.01]
        {
            gp.set_parameters(ConstantPrior::new(c + step), kernel, gp.noise());
            assert!(gp.likelihood() < best, "constant {c}, step {step}");
        }

        let mut gp = builder().set_prior(LinearPrior::new(DVector::zeros(1), 0.)).train();
        let (slope, intercept) = (gp.prior().weights[0], gp.prior().intercept);
        let (kernel, best) = (*gp.kernel(), gp.likelihood());
        assert!((slope - 2.).abs() < 0.1 && (intercept - 3.).abs() < 0.1, "{:?}", gp.prior());
        for (a, b) in [(0.01, 0.), (-0.01, 0.), (0., 0.01), (0., -0.01)]
        {
            let prior = LinearPrior::new(DVector::from_element(1, slope + a), intercept + b);
            gp.set_parameters(prior, kernel, gp.noise());
            assert!(gp.likelihood() < best, "slope {slope}, intercept {intercept}, step {a} {b}");
        }
    }
}

#[test]
fn refitted_prior_uses_the_noise_of_the_samples()
{
    let mut gp =
        GaussianProcess::builder(vec![vec![0.], vec![1.]], vec![3., 3.1]).set_noise(0.1).fit_prior().train();
    let inputs: Vec<_> = (0..20).map(|i| vec![10. * i as f64]).collect();
    let outputs: Vec<_> = (0..20).map(|i| if i < 10 { 3. } else { 20. }).collect();
    let noises: Vec<_> = (0..20).map(|i| if i < 10 { 0.1 } else { 100. }).collect();
    gp.add_noisy_samples(&inputs, &outputs, &noises);
    gp.fit_parameters(true, false, 100, 0.01, std::time::Duration::from_secs(60));
    assert!((gp.prior().c - 3.).abs() < 0.1, "{:?}", gp.prior());
}

#[test]
fn equal_sample_noises_are_equivalent_to_a_noise()
{
    use friedrich::prior::LinearPrior;
    let (inputs, outputs) = make_noisy_sine();
    let builder = || {
        GaussianProcess::builder(inputs.clone(), outputs.clone()).set_prior(LinearPrior::default(1))
                                                                 .fit_prior()
    };
    let expected = builder().set_noise(0.3).train();
    let gp = builder().set_sample_noises(&[0.3; 40]).train();
    assert!((&gp.prior().weights - &expected.prior().weights).amax() < 1e-10);
    assert!((gp.prior().intercept - expected.prior().intercept).abs() < 1e-10);
}

#[test]
fn uncertainty_of_a_fitted_prior_is_in_the_predictions()
{
    use friedrich::kernel::{Constant, KernelArith, SquaredExp};
    use friedrich::prior::ZeroPrior;
    use nalgebra::DMatrix;
    let (inputs, outputs) = make_noisy_sine();
    let kernel = SquaredExp::new(0.8, 1.3);
    let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(kernel)
                                                                      .set_noise(0.3)
                                                                      .fit_prior()
                                                                      .train();
    // A fitted constant is equivalent to a random constant with a very large variance.
    let equivalent = GaussianProcess::builder(inputs, outputs).set_kernel(KernelArith(kernel)
                                                                          + KernelArith(Constant::new(1e6)))
                                                              .set_noise(0.3)
                                                              .set_prior(ZeroPrior {})
                                                              .train();
    let new_inputs = vec![vec![0.05], vec![1.], vec![50.], vec![51.]];
    let (means, variances) = gp.predict_mean_variance(&new_inputs);
    let (expected_means, expected_variances) = equivalent.predict_mean_variance(&new_inputs);
    for i in 0..new_inputs.len()
    {
        assert!((means[i] - expected_means[i]).abs() < 1e-4, "{means:?} {expected_means:?}");
        assert!((variances[i] - expected_variances[i]).abs() < 1e-4, "{variances:?} {expected_variances:?}");
    }
    let covariance = gp.predict_covariance(&new_inputs);
    let difference: DMatrix<f64> = &covariance - equivalent.predict_covariance(&new_inputs);
    assert!(difference.amax() < 1e-4, "{difference}");
    assert_eq!(gp.predict_variance(&new_inputs), variances);

    // Far from the data, the two outputs share the error on the prior.
    assert!(variances[2] > 1.3 && covariance[(2, 3)] > 0.6 * 1.3 / 2.);
    // A prior that is chosen by the user is certain.
    let mut known = gp.clone();
    known.set_parameters(gp.prior().clone(), *gp.kernel(), gp.noise());
    assert!((known.predict_variance(&vec![50.]) - 1.3).abs() < 1e-9);
}

#[test]
fn fitted_prior_does_not_bias_the_kernel()
{
    use friedrich::kernel::SquaredExp;
    use friedrich::prior::LinearPrior;
    use nalgebra::{DMatrix, DVector};
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let (length, amplitude, noise) = (1.5, 1., 0.3);
    let mut length_scales = vec![];
    let mut amplitudes = vec![];
    for seed in 0..60
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let inputs = DMatrix::from_fn(60, 8, |_, _| rng.random_range(-1.0..1.0));
        let covariance = DMatrix::from_fn(60, 60, |i, j| {
            let distance: f64 = (inputs.row(i) - inputs.row(j)).norm_squared();
            amplitude * (-distance / (2. * length * length)).exp() + if i == j { noise * noise } else { 0. }
        });
        let normal = DVector::from_fn(60, |_, _| {
            // Box-Muller transform.
            let (u, v): (f64, f64) = (rng.random_range(1e-12..1.0), rng.random_range(0.0..1.0));
            (-2. * u.ln()).sqrt() * (2. * std::f64::consts::PI * v).cos()
        });
        let outputs = covariance.cholesky().unwrap().l() * normal + inputs.column(0) * 2.;
        let gp = GaussianProcess::builder(inputs, outputs).set_prior(LinearPrior::default(8))
                                                          .fit_prior()
                                                          .fit_kernel()
                                                          .train();
        let kernel: &SquaredExp = gp.kernel();
        length_scales.push(kernel.ls);
        amplitudes.push(kernel.ampl);
    }
    length_scales.sort_by(f64::total_cmp);
    amplitudes.sort_by(f64::total_cmp);
    assert!((0.7..1.4).contains(&(length_scales[30] / length)), "length scale: {}", length_scales[30]);
    assert!((0.6..1.7).contains(&(amplitudes[30] / amplitude)), "amplitude: {}", amplitudes[30]);
}

#[test]
fn prior_with_covariance_supports_difficult_inputs()
{
    use friedrich::prior::LinearPrior;
    // Timestamps, a constant column, a column with a large scale and a copy of it.
    let inputs: Vec<_> =
        (0..30).map(|i| {
                   vec![1.7e9 + 86400. * i as f64, 0.1, 1e9 * (i * i % 7) as f64, 1e9 * (i * i % 7) as f64]
               })
               .collect();
    let truth = |x: &[f64]| 10. + (x[0] - 1.7e9) / 86400. + 1e-9 * x[2];
    let outputs: Vec<_> = inputs.iter().map(|x| truth(x)).collect();
    let noises: Vec<_> = (0..30).map(|i| if i % 3 == 0 { 0.01 } else { 1. }).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_sample_noises(&noises)
                                                      .set_prior(LinearPrior::default(4))
                                                      .fit_prior()
                                                      .train();
    let input = vec![1.7e9 + 86400. * 365., 0.1, 3e9, 3e9];
    assert!((gp.predict(&input) - truth(&input)).abs() < 1e-2, "{:?}", gp.prior());
}

#[test]
fn prior_with_covariance_supports_linked_columns()
{
    use friedrich::prior::LinearPrior;
    // The sum of the columns is constant.
    let values: Vec<_> = (0..30).map(|i| (i as f64 * 0.618034) % 1.).collect();
    let inputs: Vec<_> = values.iter().map(|x| vec![20. + x, 80. - x]).collect();
    let outputs: Vec<_> = values.iter()
                                .enumerate()
                                .map(|(i, x)| 1. + 2. * x + (3. * x).sin() + 0.001 * (i as f64 * 7.).sin())
                                .collect();
    let noises: Vec<_> = (0..30).map(|i| if i % 2 == 0 { 0.001 } else { 0.01 }).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_sample_noises(&noises)
                                                      .set_prior(LinearPrior::default(2))
                                                      .fit_prior()
                                                      .fit_kernel()
                                                      .train();
    assert!(gp.prior().weights.amax() < 10., "{:?}", gp.prior());
    assert!((gp.predict(&vec![20.5, 79.5]) - gp.predict(&vec![20.5, 79.51])).abs() < 0.1);

    // The same time in seconds and in hours, the rounding errors are large compared to the duration.
    let inputs: Vec<_> =
        values.iter().map(|x| vec![1.7e9 + 3600. * x, (1.7e9 + 3600. * x) / 3600.]).collect();
    let outputs: Vec<_> = values.iter().map(|x| 1. + 2. * x).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_sample_noises(&noises)
                                                      .set_prior(LinearPrior::default(2))
                                                      .fit_prior()
                                                      .train();
    let input = vec![1.7e9 + 7200., (1.7e9 + 7200.) / 3600.];
    assert!((gp.predict(&input) - 5.).abs() < 0.01, "{} {:?}", gp.predict(&input), gp.prior());
}

#[test]
fn predictions_are_updated_after_the_fit_of_the_prior()
{
    let (inputs, outputs, noises) = make_two_sensors();
    let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_sample_noises(&noises)
                                                                      .fit_prior()
                                                                      .fit_kernel()
                                                                      .train();
    // Computes everything again from the same parameters.
    let mut expected = gp.clone();
    expected.set_parameters(gp.prior().clone(), *gp.kernel(), gp.noise());
    for (prediction, expected) in gp.predict(&inputs).iter().zip(expected.predict(&inputs))
    {
        assert!((prediction - expected).abs() < 1e-9, "{prediction} instead of {expected}");
    }
}

#[test]
fn linear_prior_finds_exact_lines()
{
    use friedrich::prior::{LinearPrior, Prior};
    use nalgebra::{DMatrix, DVector};
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    for (nb_samples, nb_columns) in [(1, 2), (2, 1), (3, 2), (3, 3), (3, 4), (5, 4), (30, 4), (30, 15)]
    {
        for seed in 0..200
        {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut random = || rng.random_range(-1.0..1.0);
            let inputs = DMatrix::from_fn(nb_samples, nb_columns, |_, _| random());
            let weights = DVector::from_fn(nb_columns, |_, _| random());
            let outputs = (&inputs * weights).add_scalar(3.);
            let mut prior = LinearPrior::default(nb_columns);
            prior.fit(&inputs, &outputs);
            let error = (prior.prior(&inputs) - &outputs).amax();
            assert!(error < 1e-10, "{nb_samples} samples, {nb_columns} columns, seed {seed}: {error}");

            let noises: Vec<_> = (0..nb_samples).map(|i| if i % 2 == 0 { 1e-2 } else { 1. }).collect();
            let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_sample_noises(&noises)
                                                                              .set_prior(prior)
                                                                              .fit_prior()
                                                                              .train();
            let error = (gp.prior().prior(&inputs) - &outputs).amax();
            assert!(error < 1e-10,
                    "{nb_samples} samples, {nb_columns} columns, seed {seed}: {error} in a model");
        }
    }
}

#[test]
fn linear_prior_ignores_the_rounding_errors_of_linked_columns()
{
    use friedrich::prior::LinearPrior;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    // The same quantity in two units, its variations are small compared to its value.
    // The second value is `scale * first + offset`.
    for (offset, spread, link_scale, link_offset) in
        [(99., 0.01, -1., 100.), (1.7e9, 3600., 1. / 3600., 0.), (20., 0.1, 1.8, 32.)]
    {
        for seed in 0..20
        {
            let mut rng = StdRng::seed_from_u64(seed);
            let times: Vec<f64> = (0..100).map(|_| rng.random_range(-1.0..1.0)).collect();
            let make_input = |t: f64| {
                let x = offset + spread * t;
                vec![x, link_scale * x + link_offset]
            };
            let inputs: Vec<_> = times.iter().map(|&t| make_input(t)).collect();
            let outputs: Vec<_> = times.iter().map(|t| 10. + t + rng.random_range(-0.01..0.01)).collect();
            let noises: Vec<_> = (0..100).map(|i| if i % 2 == 0 { 0.01 } else { 0.1 }).collect();
            let builder = || {
                GaussianProcess::builder(inputs.clone(), outputs.clone()).set_prior(LinearPrior::default(2))
                                                                         .fit_prior()
            };
            for gp in [builder().train(), builder().set_sample_noises(&noises).train()]
            {
                let slopes = &gp.prior().weights;
                assert!(slopes[0].abs() * spread < 2. && (slopes[1] * spread * link_scale).abs() < 2.,
                        "offset {offset}, seed {seed}: {:?}",
                        gp.prior());
            }
        }
    }
}

#[test]
fn linear_prior_keeps_the_directions_of_precise_columns()
{
    use friedrich::prior::{LinearPrior, Prior};
    use nalgebra::{DMatrix, DVector};
    // The first two columns are almost equal, the last one has large rounding errors.
    let u = |i: usize| (i as f64 * 0.618034) % 1.;
    let z = |i: usize| (i as f64 * 0.414214) % 1.;
    let inputs = DMatrix::from_fn(50, 3, |i, j| match j
    {
        0 => u(i),
        1 => u(i) + 1e-5 * z(i),
        _ => 1.7e9 + 1e-3 * ((i as f64 * 0.732051) % 1.)
    });
    let outputs = DVector::from_fn(50, |i, _| u(i) + z(i));
    let mut prior = LinearPrior::default(3);
    prior.fit(&inputs, &outputs);
    let error = (prior.prior(&inputs) - outputs).amax();
    assert!(error < 1e-3, "{error} {prior:?}");
}

#[test]
fn linear_prior_supports_more_columns_than_samples()
{
    use friedrich::prior::{LinearPrior, Prior};
    use nalgebra::{DMatrix, DVector};
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(1);
    let inputs = DMatrix::from_fn(20, 1000, |_, _| rng.random_range(-1.0..1.0));
    let outputs = DVector::from_fn(20, |i, _| (i as f64).sin());
    let start = std::time::Instant::now();
    let mut prior = LinearPrior::default(1000);
    prior.fit(&inputs, &outputs);
    assert!((prior.prior(&inputs) - &outputs).amax() < 1e-10);
    // The smallest weights that explain the outputs.
    assert!(prior.weights.norm() < 1., "{}", prior.weights.norm());
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
}

#[test]
fn fitted_prior_follows_the_samples_and_the_kernel()
{
    use friedrich::kernel::SquaredExp;
    use friedrich::prior::LinearPrior;
    let (inputs, outputs) = make_noisy_sine();
    let kernel = SquaredExp::new(0.8, 1.3);
    let train = |nb_samples: usize, kernel| {
        GaussianProcess::builder(inputs[..nb_samples].to_vec(), outputs[..nb_samples].to_vec())
            .set_kernel(kernel)
            .set_noise(0.3)
            .set_prior(LinearPrior::default(1))
            .fit_prior()
            .train()
    };
    let expected = train(40, kernel);

    // One sample does not give the slope, which is a redundant function until there are more samples.
    for nb_samples in [1, 2, 10]
    {
        let mut gp = train(nb_samples, kernel);
        gp.add_samples(&inputs[nb_samples..].to_vec(), &outputs[nb_samples..].to_vec());
        check_same_predictions(&gp, &expected);
    }

    let mut gp = train(40, SquaredExp::new(0.1, 5.));
    gp.set_kernel(kernel, 0.3);
    check_same_predictions(&gp, &expected);

    let mut gp = train(40, kernel);
    gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
    let mut refitted = gp.clone();
    refitted.fit_parameters(true, false, 100, 0.01, std::time::Duration::from_secs(60));
    check_same_predictions(&gp, &refitted);
}

fn check_same_predictions(gp: &GaussianProcess<friedrich::kernel::SquaredExp, friedrich::prior::LinearPrior>,
                          expected: &GaussianProcess<friedrich::kernel::SquaredExp,
                                           friedrich::prior::LinearPrior>)
{
    for x in [0.3, 5., 100.]
    {
        let (mean, variance): (f64, f64) = gp.predict_mean_variance(&vec![x]);
        let (expected_mean, expected_variance) = expected.predict_mean_variance(&vec![x]);
        assert!((mean - expected_mean).abs() < 1e-9 * (1. + expected_mean.abs()),
                "{x}: {mean} {expected_mean}");
        assert!((variance - expected_variance).abs() < 1e-9 * (1. + expected_variance),
                "{x}: {variance} {expected_variance}");
    }
}

#[test]
fn kernel_that_overlaps_the_prior_is_fitted()
{
    use friedrich::kernel::Linear;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    // The constant of the kernel has no influence, as the prior already contains it.
    for seed in 0..300
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let inputs: Vec<_> = (0..10).map(|_| vec![rng.random_range(-1.0..1.0)]).collect();
        let outputs: Vec<_> = inputs.iter().map(|x| 1. + 2. * x[0] + rng.random_range(-0.1..0.1)).collect();
        for sample_noises in [None, Some([0.1; 10])]
        {
            let builder =
                GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(Linear::default())
                                                                         .fit_kernel()
                                                                         .fit_prior();
            let result = match sample_noises
            {
                Some(noises) => builder.set_sample_noises(&noises).try_train(),
                None => builder.set_noise(0.).try_train()
            };
            assert!(result.is_ok(), "seed {seed}");
        }
    }
}

#[test]
fn failed_updates_of_a_fitted_prior_have_no_effect()
{
    use friedrich::kernel::SquaredExp;
    use friedrich::prior::LinearPrior;
    let inputs: Vec<_> = (0..20).map(|i| vec![0.1 * i as f64, (i as f64).sin()]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| 1. + 0.5 * x[0] + 0.5 * x[1] + (5. * x[0]).sin()).collect();
    let mut gp = GaussianProcess::builder(inputs, outputs).set_prior(LinearPrior::default(2))
                                                          .fit_prior()
                                                          .fit_kernel()
                                                          .train();
    let new_inputs = vec![vec![1., 1.], vec![30., -30.]];
    let expected = gp.predict_mean_variance(&new_inputs);
    for (input, output) in
        [(vec![1., 1e200], 1.), (vec![1., f64::MAX], 1.), (vec![1., 1.], f64::MAX), (vec![1., f64::NAN], 1.)]
    {
        let mut updated = gp.clone();
        let is_updated = updated.try_add_samples(&input, &output).is_ok();
        assert!(updated.predict(&new_inputs).iter().all(|prediction| prediction.is_finite()));
        assert_eq!(is_updated, updated.predict_mean_variance(&new_inputs) != expected, "{input:?} {output}");
    }
    assert!(gp.clone().try_add_samples(&vec![1., 1.], &f64::MAX).is_err());

    // The covariance is so small that its inverse is infinite.
    assert!(gp.try_set_kernel(SquaredExp::new(1., 1e-320), 0.).is_err());
    assert_eq!(gp.predict_mean_variance(&new_inputs), expected);
    let prior = LinearPrior::default(2);
    assert!(gp.try_set_parameters(prior, SquaredExp::new(1., f64::NAN), 0.1).is_err());
    assert_eq!(gp.predict_mean_variance(&new_inputs), expected);
    // The prior is still fitted.
    let mut updated = gp.clone();
    updated.set_kernel(*gp.kernel(), gp.noise());
    assert!((updated.predict_variance(&new_inputs)[1] / expected.1[1] - 1.).abs() < 1e-6);

    gp.add_samples(&vec![2.5, 0.3], &1.);
    assert!(gp.predict(&vec![1., 1.]).is_finite());
}

/// The prior `offset + sum(weights[i] * x^i)`.
struct PolynomialPrior
{
    weights: nalgebra::DVector<f64>,
    offset: f64,
    is_reversed: bool
}

impl PolynomialPrior
{
    fn new(nb_weights: usize, offset: f64, is_reversed: bool) -> Self
    {
        PolynomialPrior { weights: nalgebra::DVector::zeros(nb_weights), offset, is_reversed }
    }
}

impl friedrich::prior::Prior for PolynomialPrior
{
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &friedrich::SMatrix<S>) -> nalgebra::DVector<f64>
    {
        (self.functions(inputs).unwrap() * &self.weights).add_scalar(self.offset)
    }

    fn functions<S: Storage<f64, Dyn, Dyn>>(&self,
                                            inputs: &friedrich::SMatrix<S>)
                                            -> Option<nalgebra::DMatrix<f64>>
    {
        let power = |input: f64, i: usize| input.powi(i as i32);
        Some(nalgebra::DMatrix::from_fn(inputs.nrows(), self.weights.nrows(), |row, i| {
                 power(inputs[(row, 0)], i)
             }))
    }

    fn set_weights(&mut self, weights: &nalgebra::DVector<f64>)
    {
        self.weights.copy_from(weights);
        if self.is_reversed
        {
            self.weights.as_mut_slice().reverse();
        }
    }
}

#[test]
fn fitted_prior_supports_samples_that_are_far_from_the_first_ones()
{
    let kernel = friedrich::kernel::SquaredExp::new(1., 1.);
    let output = |x: &Vec<f64>| 1. + (x[0] / 10.).powi(2) + x[0].sin();
    let start: Vec<_> = (0..5).map(|i| vec![2e-3 * i as f64]).collect();
    let next: Vec<_> = (0..30).map(|i| vec![-10. + 0.7 * i as f64]).collect();
    let train = |inputs: Vec<Vec<f64>>| {
        let outputs = inputs.iter().map(output).collect();
        GaussianProcess::builder(inputs, outputs).set_kernel(kernel)
                                                 .set_noise(0.1)
                                                 .set_prior(PolynomialPrior::new(5, 0., false))
                                                 .fit_prior()
                                                 .train()
    };
    let mut gp = train(start.clone());
    gp.add_samples(&next, &next.iter().map(output).collect());
    let expected = train([start, next].concat());
    for x in [0.5, 12., 20.]
    {
        let (mean, variance): (f64, f64) = gp.predict_mean_variance(&vec![x]);
        let (expected_mean, expected_variance): (f64, f64) = expected.predict_mean_variance(&vec![x]);
        assert!((mean - expected_mean).abs() < 1e-5, "{x}: {mean} instead of {expected_mean}");
        assert!((variance / expected_variance - 1.).abs() < 1e-6, "{x}: {variance} {expected_variance}");
    }
}

#[test]
#[should_panic(expected = "should be equal to `functions * weights`")]
fn prior_with_a_fixed_part_is_rejected()
{
    let (inputs, outputs) = make_noisy_sine();
    GaussianProcess::builder(inputs, outputs).set_prior(PolynomialPrior::new(2, 10., false))
                                             .fit_prior()
                                             .train();
}

#[test]
#[should_panic(expected = "should be equal to `functions * weights`")]
fn prior_that_mixes_its_weights_is_rejected()
{
    let (inputs, outputs) = make_noisy_sine();
    GaussianProcess::builder(inputs, outputs).set_prior(PolynomialPrior::new(2, 0., true))
                                             .fit_prior()
                                             .train();
}

/// `slope * t + offset`, or a sine if there is a period. Its functions are computed differently from its outputs.
#[derive(Clone)]
struct RoundedPrior
{
    weight: f64,
    period: Option<f64>
}

impl friedrich::prior::Prior for RoundedPrior
{
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &friedrich::SMatrix<S>) -> nalgebra::DVector<f64>
    {
        inputs.column(0).map(|x| match self.period
                        {
                            Some(period) => self.weight * (std::f64::consts::TAU / period * x).sin(),
                            None => self.weight * x - self.weight * 1.7e9
                        })
    }

    fn functions<S: Storage<f64, Dyn, Dyn>>(&self,
                                            inputs: &friedrich::SMatrix<S>)
                                            -> Option<nalgebra::DMatrix<f64>>
    {
        Some(nalgebra::DMatrix::from_fn(inputs.nrows(), 1, |row, _| {
                 let x: f64 = inputs[(row, 0)];
                 match self.period
                 {
                     Some(period) => (std::f64::consts::TAU * x / period).sin(),
                     None => x - 1.7e9
                 }
             }))
    }

    fn set_weights(&mut self, weights: &nalgebra::DVector<f64>)
    {
        self.weight = weights[0];
    }
}

#[test]
fn rounding_errors_of_a_prior_are_accepted()
{
    // All the functions are zero for some of the inputs.
    for period in [Some(7.), Some(12.), Some(30.), Some(52.), None]
    {
        let input = |i: usize| vec![i as f64 + if period.is_none() { 1.7e9 } else { 0. }];
        let output = |i: usize| (i as f64 * 0.9).sin() + 0.1 * (i as f64 * 7.).cos();
        let mut gp = GaussianProcess::builder((0..6).map(input).collect::<Vec<_>>(), (0..6).map(output).collect())
            .set_prior(RoundedPrior { weight: 0., period })
            .fit_prior()
            .train();
        for i in 6..100
        {
            gp.add_samples(&input(i), &output(i));
        }
        assert!(gp.predict(&input(100)).is_finite());
    }
}

#[test]
fn builder_limits_the_duration_of_the_fit()
{
    use std::time::Duration;
    let (inputs, outputs) = make_noisy_sine();
    let train = |max_iter, max_time| {
        GaussianProcess::builder(inputs.clone(), outputs.clone()).set_fit_parameters(max_iter, 0.01, max_time)
                                                                 .fit_kernel()
                                                                 .train()
                                                                 .likelihood()
    };
    let without_limit = train(100, Duration::from_secs(3600));
    let without_time = train(100, Duration::ZERO);
    assert!(without_time < without_limit - 0.1, "{without_time} {without_limit}");
}

#[test]
#[should_panic(expected = "should be equal to `functions * weights`")]
fn prior_with_a_small_fixed_part_is_rejected()
{
    let (inputs, outputs) = make_noisy_sine();
    GaussianProcess::builder(inputs, outputs).set_prior(PolynomialPrior::new(2, 0.01, false))
                                             .fit_prior()
                                             .train();
}

/// The prior `weight * ln(x)`, which is zero if the logarithm is not defined.
#[derive(Clone)]
struct LogarithmPrior(f64);

impl friedrich::prior::Prior for LogarithmPrior
{
    fn prior<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &friedrich::SMatrix<S>) -> nalgebra::DVector<f64>
    {
        inputs.column(0).map(|x| if x > 0. { self.0 * x.ln() } else { 0. })
    }

    fn functions<S: Storage<f64, Dyn, Dyn>>(&self,
                                            inputs: &friedrich::SMatrix<S>)
                                            -> Option<nalgebra::DMatrix<f64>>
    {
        Some(nalgebra::DMatrix::from_fn(inputs.nrows(), 1, |row, _| inputs[(row, 0)].ln()))
    }

    fn set_weights(&mut self, weights: &nalgebra::DVector<f64>)
    {
        self.0 = weights[0];
    }
}

#[test]
fn functions_that_are_not_finite_are_an_error()
{
    let inputs: Vec<_> = (0..20).map(|i| vec![0.5 * i as f64]).collect();
    let outputs: Vec<_> = (0..20).map(|i| (i as f64).sqrt()).collect();
    let builder = |inputs: &[Vec<f64>], outputs: &[f64]| {
        GaussianProcess::builder(inputs.to_vec(), outputs.to_vec()).set_prior(LogarithmPrior(0.))
                                                                   .set_noise(0.1)
    };
    // The first input is zero.
    assert!(builder(&inputs, &outputs).fit_prior().try_train().is_err());

    let mut gp = builder(&inputs[1..], &outputs[1..]).fit_prior().train();
    let expected = gp.predict_mean_variance(&inputs[1..].to_vec());
    assert!(gp.try_add_samples(&inputs[0], &outputs[0]).is_err());
    assert_eq!(gp.predict_mean_variance(&inputs[1..].to_vec()), expected);

    let mut gp = builder(&inputs, &outputs).train();
    let expected = gp.predict_mean_variance(&inputs);
    assert!(gp.try_fit_parameters(true, true, 100, 0.01, std::time::Duration::from_secs(60)).is_err());
    assert_eq!(gp.predict_mean_variance(&inputs), expected);
}

#[test]
fn fast_oscillations_are_not_mistaken_for_noise()
{
    for nb_periods in [2., 6., 8., 12.]
    {
        let signal = |x: f64| (std::f64::consts::TAU * nb_periods * x).sin();
        for noise in [0., 0.3]
        {
            let inputs: Vec<_> = (0..100).map(|i| vec![i as f64 / 99.]).collect();
            let outputs: Vec<_> =
                (0..100).map(|i| signal(i as f64 / 99.) + noise * (i as f64 * 7.3).sin()).collect();
            let gp = GaussianProcess::default(inputs, outputs);
            assert!(gp.noise() < 0.4, "{nb_periods} periods, noise {noise}: {}", gp.noise());
            let prediction: f64 = gp.predict(&vec![0.52]);
            let error = (prediction - signal(0.52)).abs();
            assert!(error < 0.05 + noise, "{nb_periods} periods, noise {noise}: error of {error}");
        }
    }
}

#[test]
fn rounding_errors_do_not_dominate_a_fitted_model()
{
    use friedrich::kernel::Matern2;
    use friedrich::prior::LinearPrior;
    // Without a limit, the best kernel for a quadratic function is infinitely large.
    let coordinate = |i: usize, step: f64| (i as f64 * step).fract() * 6. - 3.;
    let input = |i| vec![coordinate(i, 0.7548776662466927), coordinate(i, 0.5698402909980532)];
    let tests: Vec<_> = (500..550).map(input).collect();
    for (noise, are_noises_known) in [(0., false), (0.01, false), (0.01, true)]
    {
        let inputs: Vec<_> = (1..=120).map(input).collect();
        let outputs: Vec<_> =
            inputs.iter()
                  .enumerate()
                  .map(|(i, x)| {
                      x[0] * x[0] + x[0] * x[1] - 0.5 * x[1] * x[1] + noise * (i as f64 * 7.3).sin()
                  })
                  .collect();
        let mut builder = GaussianProcess::builder(inputs, outputs).set_kernel(Matern2::default())
                                                                   .set_prior(LinearPrior::default(2))
                                                                   .fit_kernel()
                                                                   .fit_prior();
        if are_noises_known
        {
            builder = builder.set_sample_noises(&[noise; 120]);
        }
        let mut gp = builder.train();
        let (means, variances) = gp.predict_mean_variance(&tests);
        // A sample equal to its prediction gives no information on the other outputs.
        let sample = vec![0.1, 0.2];
        let output: f64 = gp.predict(&sample);
        if are_noises_known
        {
            gp.add_noisy_samples(&sample, &output, &[noise]);
        }
        else
        {
            gp.add_samples(&sample, &output);
        }
        for ((mean, variance), new_mean) in means.iter().zip(&variances).zip(gp.predict(&tests))
        {
            let change = (mean - new_mean).abs() / variance.sqrt();
            assert!(change < 0.05, "noise {noise}: changed by {change} standard deviations");
        }
    }
}

#[test]
fn fit_converges_when_the_noise_is_minimal()
{
    use friedrich::kernel::SquaredExp;
    use friedrich::prior::ZeroPrior;
    // The large offset gives a large variance to the kernel, thus a minimum that is above the noise.
    let inputs: Vec<_> = (0..60).map(|i| vec![0.1 * i as f64]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| 1e6 + (1.5 * x[0]).sin()).collect();
    let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(SquaredExp::default())
                                                          .set_prior(ZeroPrior::default())
                                                          .fit_kernel()
                                                          .train();
    let likelihood = gp.likelihood();
    gp.fit_parameters(false, true, 100, 0.01, std::time::Duration::from_secs(60));
    assert!(gp.likelihood() - likelihood < 0.1, "from {likelihood} to {}", gp.likelihood());
}

#[test]
fn a_precise_sample_does_not_block_the_fit()
{
    let signal = |x: f64| 100. * x.sin() + 30. * x;
    let inputs: Vec<_> = (0..30).map(|i| vec![0.2 * i as f64]).collect();
    let outputs: Vec<_> = (0..30).map(|i| signal(0.2 * i as f64) + (i as f64 * 7.3).sin()).collect();
    let length_scale = |first_noise: f64| {
        let mut noises = [1.; 30];
        noises[0] = first_noise;
        let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_sample_noises(&noises)
                                                                          .fit_kernel()
                                                                          .fit_prior()
                                                                          .train();
        gp.kernel().ls
    };
    let expected = length_scale(1e-2);
    for noise in [0., 1e-9, 1e-6, 1e-4]
    {
        let ls = length_scale(noise);
        assert!((ls - expected).abs() < 0.1 * expected, "noise {noise}: {ls} instead of {expected}");
    }
}

#[test]
fn predictions_of_a_large_model_do_not_depend_on_the_order_of_the_samples()
{
    use friedrich::kernel::SquaredExp;
    use friedrich::prior::LinearPrior;
    // The variance of the kernel is 1e12 times the variance of the noise.
    let coordinate = |i: usize, step: f64| (i as f64 * step).fract() * 6. - 3.;
    let input = |i| vec![coordinate(i, 0.7548776662466927), coordinate(i, 0.5698402909980532)];
    let tests: Vec<_> = (1000..1050).map(input).collect();
    let mut samples: Vec<_> = (1..=600).map(|i| {
                                           let x = input(i);
                                           let y = x[0] * x[0] + x[0] * x[1] + 0.03 * (i as f64 * 7.3).sin();
                                           (x, y)
                                       })
                                       .collect();
    let mut train = || {
        samples.reverse();
        let (inputs, outputs): (Vec<_>, Vec<_>) = samples.iter().cloned().unzip();
        GaussianProcess::builder(inputs, outputs).set_kernel(SquaredExp::new(200., 9e8))
                                                 .set_noise(0.03)
                                                 .set_prior(LinearPrior::default(2))
                                                 .fit_prior()
                                                 .train()
    };
    let gp = train();
    let (means, variances) = gp.predict_mean_variance(&tests);
    let (new_means, new_variances) = train().predict_mean_variance(&tests);
    let covariance = gp.predict_covariance(&tests);
    for i in 0..tests.len()
    {
        let change = (means[i] - new_means[i]).abs() / variances[i].sqrt();
        assert!(change < 0.01, "changed by {change} standard deviations");
        let ratio = new_variances[i] / variances[i];
        assert!((ratio - 1.).abs() < 0.03, "variance multiplied by {ratio}");
        let ratio = covariance[(i, i)] / variances[i];
        assert!((ratio - 1.).abs() < 0.03, "diagonal of the covariance multiplied by {ratio}");
    }
}

#[test]
fn quadratic_function_is_fitted_precisely()
{
    use friedrich::kernel::Matern2;
    // The best kernel has a variance that is more than 1e14 times the variance of the noise.
    let coordinate = |i: usize, step: f64| (i as f64 * step).fract() * 6. - 3.;
    let input = |i| vec![coordinate(i, 0.7548776662466927), coordinate(i, 0.5698402909980532)];
    let output = |x: &Vec<f64>| 0.2 * x[0] * x[0] + 0.1 * x[0] * x[1] - 0.1 * x[1];
    let inputs: Vec<_> = (1..=100).map(input).collect();
    let outputs: Vec<_> = inputs.iter().map(output).collect();
    let tests: Vec<_> = (1000..1200).map(input).collect();
    let gp = GaussianProcess::builder(inputs, outputs).set_kernel(Matern2::default())
                                                      .fit_kernel()
                                                      .fit_prior()
                                                      .train();
    let squared_errors =
        gp.predict(&tests).iter().zip(&tests).map(|(y, x)| (y - output(x)).powi(2)).sum::<f64>();
    let error = (squared_errors / tests.len() as f64).sqrt();
    assert!(error < 1e-5, "error: {error:e}");
}

#[test]
fn trends_support_inputs_that_are_far_from_zero()
{
    use friedrich::kernel::{Constant, KernelArith, Linear, Matern2};
    // The variance of a linear kernel is a lot larger than its constant for these inputs.
    let days: Vec<_> = (0..40).map(|i| vec![1.7e9 + 86400. * i as f64]).collect();
    let outputs: Vec<_> = (0..40).map(|i| 0.1 * i as f64 + (i as f64 * 0.5).sin()).collect();
    let trend = KernelArith(Linear::default()) + KernelArith(Gaussian::new(3e5, 1.));
    let gp =
        GaussianProcess::builder(days.clone(), outputs.clone()).set_kernel(trend).set_noise(0.1).try_train();
    assert!(gp.is_ok());
    let trend = KernelArith(Constant::default()) * KernelArith(Linear::default());
    let kernel = KernelArith(trend) + KernelArith(Matern2::default());
    assert!(GaussianProcess::builder(days, outputs).set_kernel(kernel).fit_kernel().try_train().is_ok());

    // The fitted uncertainty must include the rounding errors.
    let output = |year: f64| 0.02 * (year - 2000.) + (year / 5.).sin();
    let years: Vec<_> = (0..40).map(|i| vec![1980. + i as f64]).collect();
    let outputs: Vec<_> = years.iter().map(|x| output(x[0])).collect();
    let kernel = KernelArith(Linear::default()) + KernelArith(Gaussian::default());
    let gp = GaussianProcess::builder(years, outputs).set_kernel(kernel).fit_kernel().train();
    let nb_inside = (0..39).filter(|&i| {
                               let year = 1980.5 + i as f64;
                               let (mean, variance) = gp.predict_mean_variance(&vec![year]);
                               (mean - output(year)).abs() < 2. * variance.sqrt()
                           })
                           .count();
    assert!(nb_inside > 30, "{nb_inside} intervals out of 39 are right");
}

#[test]
fn repeated_first_sample_supports_tiny_noises()
{
    let inputs = vec![vec![0.], vec![0.], vec![1.]];
    for noise in [1e-157, 1e-170, 1e-300]
    {
        let gp = GaussianProcess::builder(inputs.clone(), vec![1., 1.001, 2.]).set_noise(noise).train();
        let prediction: f64 = gp.predict(&vec![0.1]);
        assert!((prediction - 1.13).abs() < 0.02, "noise {noise}: {prediction}");
    }
}

#[test]
fn intervals_are_right_for_inputs_far_from_zero()
{
    use friedrich::kernel::{KernelArith, Matern2, NeuralNetwork, Polynomial};
    fn check<K: friedrich::kernel::Kernel>(name: &str, offset: f64, kernel: K)
    {
        // Almost without noise, such as temperatures in kelvins.
        let input = |i: usize| vec![offset + 10. * (i as f64 * 0.7548776662466927).fract()];
        let output = |x: &Vec<f64>| (x[0] - offset).sin() + 0.3 * (x[0] - offset);
        let inputs: Vec<_> = (1..=40).map(input).collect();
        let outputs: Vec<_> = inputs.iter().map(output).collect();
        let tests: Vec<_> = (100..200).map(input).collect();
        let gp =
            GaussianProcess::builder(inputs, outputs).set_kernel(kernel).fit_kernel().fit_prior().train();
        let (means, variances) = gp.predict_mean_variance(&tests);
        let is_inside = |i: &usize| (means[*i] - output(&tests[*i])).abs() < 2. * variances[*i].sqrt();
        let nb_inside = (0..100).filter(is_inside).count();
        assert!(nb_inside > 85, "{name} at {offset}: {nb_inside} intervals out of 100 are right");
    }
    for offset in [0., 100., 273., 1000.]
    {
        check("NeuralNetwork", offset, NeuralNetwork::default());
        check("Gaussian", offset, Gaussian::default());
        check("Matern2", offset, Matern2::default());
        let polynomial = KernelArith(Polynomial::default());
        check("Polynomial + Gaussian", offset, polynomial + KernelArith(Gaussian::default()));
    }
}

#[test]
fn zero_noise_supports_outputs_that_are_not_exact()
{
    // The median error must stay close to the noise.
    let mut errors: Vec<_> =
        (0..15).map(|seed| {
                   let value = |i: usize| ((seed * 100 + i) as f64 * 0.7548776662466927).fract();
                   let inputs: Vec<_> = (0..30).map(|i| vec![10. * value(i)]).collect();
                   let noise =
                       |i: usize| 0.1 * (((seed * 100 + i) as f64 * 0.5698402909980532).fract() - 0.5) * 3.5;
                   let outputs: Vec<_> = (0..30).map(|i| inputs[i][0].sin() + noise(i)).collect();
                   let gp = GaussianProcess::builder(inputs, outputs).set_noise(0.).fit_kernel().train();
                   let tests: Vec<_> = (0..50).map(|i| vec![1. + 0.16 * i as f64]).collect();
                   let squares: f64 =
                       gp.predict(&tests).iter().zip(&tests).map(|(y, x)| (y - x[0].sin()).powi(2)).sum();
                   (squares / 50.).sqrt()
               })
               .collect();
    errors.sort_by(f64::total_cmp);
    assert!(errors[7] < 0.2, "median error: {}", errors[7]);
}

#[test]
fn exact_outputs_are_fitted_precisely()
{
    use friedrich::kernel::{Matern2, NeuralNetwork};
    fn check<K: friedrich::kernel::Kernel>(kernel: K, noise: Option<f64>, limit: f64)
    {
        let coordinate = |i: usize, step: f64| (i as f64 * step).fract() * 6. - 3.;
        let input = |i| vec![coordinate(i, 0.7548776662466927), coordinate(i, 0.5698402909980532)];
        let output = |x: &Vec<f64>| 0.2 * x[0] * x[0] + 0.1 * x[0] * x[1] - 0.1 * x[1];
        let inputs: Vec<_> = (1..=60).map(input).collect();
        let outputs: Vec<_> = inputs.iter().map(output).collect();
        let tests: Vec<_> = (1000..1200).map(input).collect();
        let mut builder =
            GaussianProcess::builder(inputs, outputs).set_kernel(kernel).fit_kernel().fit_prior();
        if let Some(noise) = noise
        {
            builder = builder.set_noise(noise);
        }
        let (means, variances) = builder.train().predict_mean_variance(&tests);
        let errors: Vec<_> = means.iter().zip(&tests).map(|(mean, x)| mean - output(x)).collect();
        let error = (errors.iter().map(|e| e * e).sum::<f64>() / 200.).sqrt();
        let nb_inside = errors.iter().zip(&variances).filter(|(e, v)| e.abs() < 2. * v.sqrt()).count();
        assert!(error < limit && nb_inside > 170,
                "noise {noise:?}: error {error:e}, {nb_inside} right intervals");
    }
    check(Matern2::default(), Some(1e-6), 1e-5);
    check(NeuralNetwork::default(), None, 1e-4);
}

#[test]
fn samples_vary_as_much_as_predicted()
{
    use friedrich::kernel::SquaredExp;
    use friedrich::prior::LinearPrior;
    use rand::{SeedableRng, rngs::StdRng};
    let coordinate = |i: usize, step: f64| (i as f64 * step).fract() * 6. - 3.;
    let input = |i| vec![coordinate(i, 0.7548776662466927), coordinate(i, 0.5698402909980532)];
    let inputs: Vec<_> = (1..=200).map(input).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| x[0] * x[0] + x[0] * x[1]).collect();
    let tests: Vec<_> = (1000..1050).map(input).collect();
    // The variance of the last kernel is 1e12 times the variance of the noise.
    for kernel in [SquaredExp::new(1., 1.), SquaredExp::new(100., 9e6), SquaredExp::new(200., 9e8)]
    {
        let gp = GaussianProcess::builder(inputs.clone(), outputs.clone()).set_kernel(kernel)
                                                                          .set_noise(0.03)
                                                                          .set_prior(LinearPrior::default(2))
                                                                          .fit_prior()
                                                                          .train();
        let variances = gp.predict_variance(&tests);
        let distribution = gp.sample_at(&tests);
        let means = distribution.mean();
        let mut rng = StdRng::seed_from_u64(0);
        let samples: Vec<_> = (0..2000).map(|_| distribution.sample(&mut rng)).collect();
        for i in 0..tests.len()
        {
            let variance =
                samples.iter().map(|s| (s[i] - means[i]).powi(2)).sum::<f64>() / samples.len() as f64;
            let ratio = (variance / variances[i]).sqrt();
            assert!((ratio - 1.).abs() < 0.1, "{kernel:?}: deviation multiplied by {ratio}");
        }
    }
}

#[test]
fn constructors_give_the_same_predictions()
{
    use friedrich::prior::ConstantPrior;
    use friedrich::kernel::SquaredExp;
    // The variance of the kernel is 1e12 times the variance of the noise.
    let inputs: Vec<_> = (0..300).map(|i| vec![(i as f64 * 0.7548776662466927).fract() * 6. - 3.]).collect();
    let outputs: Vec<_> = inputs.iter().map(|x| x[0] * x[0] + 0.03 * (x[0] * 70.).sin()).collect();
    let kernel = SquaredExp::new(200., 9e8);
    let gp = GaussianProcess::new(ConstantPrior::new(3.), kernel, 0.03, inputs.clone(), outputs.clone());
    let built = GaussianProcess::builder(inputs.clone(), outputs).set_prior(ConstantPrior::new(3.))
                                                                 .set_kernel(kernel)
                                                                 .set_noise(0.03)
                                                                 .train();
    assert_eq!(gp.predict(&inputs), built.predict(&inputs));
}

#[test]
fn variance_of_an_exact_sample_is_not_negative()
{
    use friedrich::kernel::SquaredExp;
    let gp = GaussianProcess::builder(vec![vec![0.], vec![5.]], vec![1., 2.]).set_kernel(SquaredExp::new(1.,
                                                                                                         1.))
                                                                             .set_noise(0.)
                                                                             .train();
    let variance: f64 = gp.predict_variance(&vec![0.]);
    assert!(variance.is_sign_positive() && variance < 1e-10, "{variance}");
}

#[test]
#[should_panic(expected = "one output per input")]
fn missing_outputs_are_reported()
{
    GaussianProcess::builder(vec![vec![0.], vec![1.]], vec![1.]).train();
}

#[test]
fn a_huge_noise_can_hide_the_first_sample()
{
    let inputs: Vec<_> = (0..30).map(|i| vec![0.2 * i as f64]).collect();
    let mut outputs: Vec<_> =
        (0..30).map(|i| 10. + 3. * (0.2 * i as f64).sin() + 1e-3 * (i as f64 * 7.3).sin()).collect();
    let mut noises = vec![0.; 30];
    outputs[0] = 1e8;
    noises[0] = 1e8;
    let gp = GaussianProcess::builder(inputs, outputs).set_noise(0.1)
                                                      .set_sample_noises(&noises)
                                                      .fit_kernel()
                                                      .fit_prior()
                                                      .train();
    assert!(gp.noise() < 2e-3, "noise: {}", gp.noise());
    let error = gp.predict(&vec![2.51]) - 10. - 3. * 2.51f64.sin();
    assert!(error.abs() < 2e-3, "error: {error}");
}
