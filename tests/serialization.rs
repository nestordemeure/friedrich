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
            gp.fit_parameters(true, true, 10, 0.05, chrono::Duration::seconds(60));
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
