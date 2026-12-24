use friedrich::gaussian_process::GaussianProcess;
use friedrich::kernel::{Gaussian, Kernel, RationalQuadratic};
use friedrich::prior::ConstantPrior;

type Model<K> = GaussianProcess<K, ConstantPrior>;

/// The models that were used to produce the files in `tests/data`.
fn make_model<K: Kernel>(kernel: K) -> Model<K>
{
    let inputs = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let mut gp =
        GaussianProcess::builder(inputs, vec![0.0, 1.0, 0.5, -1.0]).set_kernel(kernel).set_noise(0.1).train();
    // Leaves some unused space in the storage.
    gp.add_samples(&vec![vec![4.0]], &vec![-0.5]);
    gp
}

/// The model must predict, grow and fit like the original.
fn check<K: Kernel>(mut loaded: Model<K>, kernel: K)
{
    let mut model = make_model(kernel);
    let point = vec![1.6];
    for _ in 0..2
    {
        let (mean, variance): (f64, f64) = loaded.predict_mean_variance(&point);
        let (expected_mean, expected_variance): (f64, f64) = model.predict_mean_variance(&point);
        assert!((mean - expected_mean).abs() < 1e-9, "mean {mean}, expected {expected_mean}");
        assert!((variance - expected_variance).abs() < 1e-9,
                "variance {variance}, expected {expected_variance}");

        for gp in [&mut loaded, &mut model]
        {
            gp.add_samples(&vec![vec![5.0], vec![6.0]], &vec![0.5, 0.0]);
            gp.fit_parameters(true, true, 10, 0.05, std::time::Duration::from_secs(60));
        }
    }
}

#[test]
fn json_round_trip()
{
    let gaussian = Gaussian::default();
    check(serde_json::from_str(&serde_json::to_string(&make_model(gaussian)).unwrap()).unwrap(), gaussian);
    let quadratic = RationalQuadratic::new(1.4, 0.7, 2.0);
    check(serde_json::from_str(&serde_json::to_string(&make_model(quadratic)).unwrap()).unwrap(), quadratic);
}

#[test]
fn postcard_round_trip()
{
    let gaussian = Gaussian::default();
    check(postcard::from_bytes(&postcard::to_stdvec(&make_model(gaussian)).unwrap()).unwrap(), gaussian);
    let quadratic = RationalQuadratic::new(1.4, 0.7, 2.0);
    check(postcard::from_bytes(&postcard::to_stdvec(&make_model(quadratic)).unwrap()).unwrap(), quadratic);
}

#[test]
fn loads_json_from_version_0_6()
{
    check(serde_json::from_str(include_str!("data/model_0_6.json")).unwrap(), Gaussian::default());
    check(serde_json::from_str(include_str!("data/rational_quadratic_0_6.json")).unwrap(),
          RationalQuadratic::new(1.4, 0.7, 1.0));
}

#[test]
fn loads_postcard_from_version_0_6()
{
    check(postcard::from_bytes(include_bytes!("data/model_0_6.postcard")).unwrap(), Gaussian::default());
    check(postcard::from_bytes(include_bytes!("data/rational_quadratic_0_6.postcard")).unwrap(),
          RationalQuadratic::new(1.4, 0.7, 1.0));
}

#[test]
fn corrupted_files_are_rejected()
{
    let json = serde_json::to_value(make_model(Gaussian::default())).unwrap();
    let is_valid = |json| serde_json::from_value::<Model<Gaussian>>(json).is_ok();
    assert!(is_valid(json.clone()));

    // More rows than what is stored.
    let mut corrupted = json.clone();
    corrupted["training_inputs"]["nrows"] = 99.into();
    assert!(!is_valid(corrupted));

    // One output is missing.
    let mut corrupted = json.clone();
    corrupted["training_outputs"]["nrows"] = 4.into();
    assert!(!is_valid(corrupted));

    // The covariance matrix is not valid.
    let mut corrupted = json;
    corrupted["covmat_cholesky"]["chol"][0][0] = 0.0.into();
    assert!(!is_valid(corrupted));
}

#[test]
fn sample_noises_are_saved()
{
    let mut gp = make_model(Gaussian::default());
    gp.add_noisy_samples(&vec![vec![5.0], vec![6.0]], &vec![0.5, 0.0], &[0.3, 0.0]);
    let expected = Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0].as_slice());
    assert_eq!(gp.sample_noises(), expected);

    let json: Model<Gaussian> = serde_json::from_str(&serde_json::to_string(&gp).unwrap()).unwrap();
    let binary: Model<Gaussian> = postcard::from_bytes(&postcard::to_stdvec(&gp).unwrap()).unwrap();
    for loaded in [json, binary]
    {
        assert_eq!(loaded.sample_noises(), expected);
        assert!((loaded.predict(&vec![5.0]) - gp.predict(&vec![5.0])).abs() < 1e-9);
    }
}

#[test]
fn uncertainty_of_the_prior_is_saved()
{
    let mut gp = make_model(Gaussian::default());
    let point = vec![20.0];
    let known: f64 = gp.predict_variance(&point);
    gp.fit_parameters(true, false, 10, 0.05, std::time::Duration::from_secs(60));
    let expected: f64 = gp.predict_variance(&point);
    assert!(expected > 1.1 * known);

    let json = serde_json::to_value(&gp).unwrap();
    let binary = postcard::to_stdvec(&gp).unwrap();
    let load = |json| serde_json::from_value::<Model<Gaussian>>(json).unwrap();
    assert!((load(json.clone()).predict_variance(&point) - expected).abs() < 1e-9);
    let loaded: Model<Gaussian> = postcard::from_bytes(&binary).unwrap();
    assert!((loaded.predict_variance(&point) - expected).abs() < 1e-9);

    // The files of version 0.7 do not have the last field.
    let mut json = json;
    json.as_object_mut().unwrap().remove("is_prior_fitted").unwrap();
    assert!((load(json).predict_variance(&point) - known).abs() < 1e-9);
    let loaded: Model<Gaussian> = postcard::from_bytes(&binary[..binary.len() - 1]).unwrap();
    assert!((loaded.predict_variance(&point) - known).abs() < 1e-9);
}

#[test]
fn ignores_the_cholesky_epsilon_of_version_0_6()
{
    let json = include_str!("data/model_0_6.json").replace("\"cholesky_epsilon\":null",
                                                           "\"cholesky_epsilon\":0.001");
    check(serde_json::from_str(&json).unwrap(), Gaussian::default());

    // The prior, the two parameters of the kernel and the noise come before the option.
    let mut bytes = include_bytes!("data/model_0_6.postcard").to_vec();
    assert_eq!(bytes[32], 0);
    bytes[32] = 1;
    bytes.splice(33..33, 0.001f64.to_le_bytes());
    check(postcard::from_bytes(&bytes).unwrap(), Gaussian::default());
}

#[test]
fn a_jitter_on_the_first_sample_is_corrected()
{
    // The variance of the kernel is 1e13 times the variance of the noise.
    let inputs: Vec<_> = (0..10).map(|i| vec![i as f64]).collect();
    let outputs: Vec<_> = (0..10).map(|i| 1. + (i as f64 * 0.5).sin()).collect();
    let gp =
        GaussianProcess::builder(inputs, outputs).set_kernel(Gaussian::new(50., 1e3)).set_noise(1e-5).train();
    let mut json = serde_json::to_value(&gp).unwrap();
    let pivot = json.pointer_mut("/covmat_cholesky/chol/0/0").expect("The format of the file changed.");
    *pivot = (pivot.as_f64().unwrap() * (1. + 1e-4)).into();
    let loaded: Model<Gaussian> = serde_json::from_value(json).unwrap();
    let ((mean, variance), (expected, expected_variance)) =
        (loaded.predict_mean_variance(&vec![4.5]), gp.predict_mean_variance(&vec![4.5]));
    assert!((mean - expected).abs() < 1e-6 && (variance / expected_variance - 1.).abs() < 1e-3,
            "{mean} ± {variance}, expected {expected} ± {expected_variance}");
}
