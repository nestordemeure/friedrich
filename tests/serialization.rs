use friedrich::gaussian_process::GaussianProcess;
use friedrich::{kernel::Gaussian, prior::ConstantPrior};

type Model = GaussianProcess<Gaussian, ConstantPrior>;

/// The model that was used to produce the files in `tests/data`.
fn make_model() -> Model
{
    let inputs = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let mut gp = GaussianProcess::builder(inputs, vec![0.0, 1.0, 0.5, -1.0]).set_noise(0.1).train();
    // Leaves some unused space in the storage.
    gp.add_samples(&vec![vec![4.0]], &vec![-0.5]);
    gp
}

/// The model must predict, grow and fit like the original.
fn check(mut loaded: Model)
{
    let mut model = make_model();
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
    check(serde_json::from_str(&serde_json::to_string(&make_model()).unwrap()).unwrap());
}

#[test]
fn postcard_round_trip()
{
    check(postcard::from_bytes(&postcard::to_stdvec(&make_model()).unwrap()).unwrap());
}

#[test]
fn loads_json_from_version_0_6()
{
    check(serde_json::from_str(include_str!("data/model_0_6.json")).unwrap());
}

#[test]
fn loads_postcard_from_version_0_6()
{
    check(postcard::from_bytes(include_bytes!("data/model_0_6.postcard")).unwrap());
}
