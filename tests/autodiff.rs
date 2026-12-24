use friedrich::SRowVector;
use friedrich::autodiff::{AutoDiff, AutoDiffKernel, DualNum};
use friedrich::gaussian_process::GaussianProcess;
use friedrich::kernel::{Kernel, KernelArith, Matern2, RationalQuadratic};
use nalgebra::{Dyn, RowDVector, U1, storage::Storage};

#[derive(Default)]
struct AutoMatern2(Matern2);

impl AutoDiffKernel<2> for AutoMatern2
{
    fn evaluate<D: DualNum<Primitive = f64>, S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                                   x1: &SRowVector<S1>,
                                                                                                   x2: &SRowVector<S2>,
                                                                                                   [ls, ampl]: [D; 2])
                                                                                                   -> D
    {
        let x = ls.abs().recip() * (5f64.sqrt() * (x1 - x2).norm());
        ampl.abs() * (x.clone() * x.clone() / 3. + x.clone() + 1.) * (-x).exp()
    }

    fn get_parameters(&self) -> [f64; 2]
    {
        [self.0.ls, self.0.ampl]
    }

    fn set_parameters(&mut self, [ls, ampl]: [f64; 2])
    {
        self.0 = Matern2::new(ls, ampl);
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn rescale(&mut self, scale: f64)
    {
        self.0.rescale(scale)
    }
}

/// Has a parameter as an exponent.
#[derive(Default)]
struct AutoRationalQuadratic(RationalQuadratic);

impl AutoDiffKernel<3> for AutoRationalQuadratic
{
    fn evaluate<D: DualNum<Primitive = f64>, S1: Storage<f64, U1, Dyn>, S2: Storage<f64, U1, Dyn>>(&self,
                                                                                                   x1: &SRowVector<S1>,
                                                                                                   x2: &SRowVector<S2>,
                                                                                                   [alpha, ls, ampl]: [D; 3])
                                                                                                   -> D
    {
        let x = (alpha.clone() * ls.clone() * ls * 2.).recip() * (x1 - x2).norm_squared();
        ampl.abs() * (x + 1.).powd(-alpha)
    }

    fn get_parameters(&self) -> [f64; 3]
    {
        [self.0.alpha, self.0.ls, self.0.ampl]
    }

    fn set_parameters(&mut self, [alpha, ls, ampl]: [f64; 3])
    {
        self.0 = RationalQuadratic::new(alpha, ls, ampl);
    }

    fn is_scalable(&self) -> bool
    {
        true
    }

    fn rescale(&mut self, scale: f64)
    {
        self.0.rescale(scale)
    }
}

/// Checks the values, the gradients and the result of a fit.
fn check_same<A: Kernel, B: Kernel>(expected: A, kernel: B)
{
    assert_eq!(kernel.nb_parameters(), expected.nb_parameters());
    let x1 = RowDVector::from_vec(vec![0.5, 1.0]);
    for offset in [0.0, 0.5, 2.0]
    {
        let x2 = RowDVector::from_vec(vec![0.5 + offset, 1.0]);
        assert!((kernel.kernel(&x1, &x2) - expected.kernel(&x1, &x2)).abs() < 1e-12);
        let (gradient, expected_gradient) = (kernel.gradient(&x1, &x2), expected.gradient(&x1, &x2));
        assert_eq!(gradient.len(), expected_gradient.len());
        for (g, e) in gradient.iter().zip(&expected_gradient)
        {
            assert!((g - e).abs() < 1e-12,
                    "at distance {offset}: {gradient:?}, expected {expected_gradient:?}");
        }
    }

    let (fitted, expected) = (fit(kernel), fit(expected));
    for (p, e) in fitted.iter().zip(&expected)
    {
        assert!((p - e).abs() < 1e-6 * e.abs(), "fitted to {fitted:?}, expected {expected:?}");
    }
}

/// Fits a kernel, returns its parameters and the noise.
fn fit<K: Kernel>(kernel: K) -> Vec<f64>
{
    let inputs: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64 * 0.5]).collect();
    let outputs: Vec<f64> =
        inputs.iter().enumerate().map(|(i, x)| x[0].sin() + 0.1 * (i * 7 % 5) as f64).collect();
    let mut gp = GaussianProcess::builder(inputs, outputs).set_kernel(kernel).set_noise(0.2).train();
    gp.fit_parameters(false, true, 5, 0.0, std::time::Duration::from_secs(60));
    let mut parameters = gp.kernel().get_parameters();
    parameters.push(gp.noise());
    parameters
}

#[test]
fn matern2_matches_manual_gradient()
{
    check_same(Matern2::new(1.3, 0.7), AutoDiff(AutoMatern2(Matern2::new(1.3, 0.7))));
    check_same(Matern2::new(-1.3, -0.7), AutoDiff(AutoMatern2(Matern2::new(-1.3, -0.7))));
}

#[test]
fn rational_quadratic_matches_manual_gradient()
{
    check_same(RationalQuadratic::new(1.4, 0.7, 0.8),
               AutoDiff(AutoRationalQuadratic(RationalQuadratic::new(1.4, 0.7, 0.8))));
}

#[test]
fn can_be_combined_with_other_kernels()
{
    let matern = Matern2::new(1.3, 0.7);
    let quadratic = RationalQuadratic::new(1.4, 0.7, 0.8);
    check_same(KernelArith(matern) * KernelArith(quadratic),
               KernelArith(AutoDiff(AutoMatern2(matern))) * KernelArith(quadratic));
}
