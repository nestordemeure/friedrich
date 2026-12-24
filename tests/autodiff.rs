use friedrich::autodiff::{AutoDiff, AutoDiffKernel, DualNum};
use friedrich::gaussian_process::GaussianProcess;
use friedrich::kernel::{Exponential, Kernel, KernelArith, Matern2, RationalQuadratic, distance_squared};

#[derive(Default)]
struct AutoMatern2(Matern2);

impl AutoDiffKernel<2> for AutoMatern2
{
    fn evaluate<D: DualNum<Primitive = f64>>(&self, x: &[f64], y: &[f64], [ls, ampl]: [D; 2]) -> D
    {
        let x = ls.abs().recip() * (5f64.sqrt() * distance_squared(x, y).sqrt());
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

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.0.rescale(scale)
    }
}

/// Has a parameter as an exponent.
#[derive(Default)]
struct AutoRationalQuadratic(RationalQuadratic);

impl AutoDiffKernel<3> for AutoRationalQuadratic
{
    fn evaluate<D: DualNum<Primitive = f64>>(&self, x: &[f64], y: &[f64], [alpha, ls, ampl]: [D; 3]) -> D
    {
        let x = (alpha.clone() * ls.clone() * ls * 2.).recip() * distance_squared(x, y);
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

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.0.rescale(scale)
    }
}

/// Computes a covariance and its gradient.
fn evaluate<K: Kernel>(kernel: &K, x: &[f64], y: &[f64]) -> (f64, Vec<f64>)
{
    let (mut gradient, mut constant_gradient) =
        (vec![0.; kernel.nb_parameters()], vec![0.; kernel.nb_parameters()]);
    kernel.gradient(x, y, &mut gradient);
    kernel.constant_gradient(&mut constant_gradient);
    let gradient = gradient.iter().zip(constant_gradient).map(|(g, c)| g + c).collect();
    (kernel.constant() + kernel.kernel(x, y), gradient)
}

/// Checks the values, the gradients and the result of a fit.
fn check_same<A: Kernel, B: Kernel>(expected: A, kernel: B)
{
    assert_eq!(kernel.nb_parameters(), expected.nb_parameters());
    let x1 = [0.5, 1.0];
    for offset in [0.0, 0.5, 2.0]
    {
        let x2 = [0.5 + offset, 1.0];
        let ((value, gradient), (expected_value, expected_gradient)) =
            (evaluate(&kernel, &x1, &x2), evaluate(&expected, &x1, &x2));
        assert!((value - expected_value).abs() < 1e-12);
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

/// Separates its constant.
#[derive(Default)]
struct AutoExponential(Exponential);

impl AutoDiffKernel<2> for AutoExponential
{
    fn evaluate<D: DualNum<Primitive = f64>>(&self, x: &[f64], y: &[f64], [ls, ampl]: [D; 2]) -> D
    {
        let distance = distance_squared(x, y).sqrt();
        ampl.abs() * ((ls.clone() * ls * 2.).recip() * -distance).exp_m1()
    }

    fn constant<D: DualNum<Primitive = f64>>(&self, [_, ampl]: [D; 2]) -> D
    {
        ampl.abs()
    }

    fn get_parameters(&self) -> [f64; 2]
    {
        [self.0.ls, self.0.ampl]
    }

    fn set_parameters(&mut self, [ls, ampl]: [f64; 2])
    {
        self.0 = Exponential::new(ls, ampl);
    }

    fn rescale(&mut self, scale: f64) -> bool
    {
        self.0.rescale(scale)
    }
}

#[test]
fn constant_can_be_separated()
{
    for sign in [1., -1.]
    {
        let expected = Exponential::new(sign * 1.3, sign * 0.7);
        let kernel = AutoDiff(AutoExponential(expected));
        assert_eq!(kernel.constant(), expected.constant());
        check_same(expected, kernel);
    }
}

#[test]
fn can_be_combined_with_other_kernels()
{
    let matern = Matern2::new(1.3, 0.7);
    let quadratic = RationalQuadratic::new(1.4, 0.7, 0.8);
    check_same(KernelArith(matern) * KernelArith(quadratic),
               KernelArith(AutoDiff(AutoMatern2(matern))) * KernelArith(quadratic));
}
