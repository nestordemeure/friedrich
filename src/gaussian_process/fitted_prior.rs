//! Fit and uncertainty of the prior.
//!
//! The weights of a fitted prior are estimated on the training data, thus they have an error.
//! This is known as [universal kriging](https://en.wikipedia.org/wiki/Kriging#Universal), see [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/chapters/RW2.pdf), section 2.7, for the formulas.

use super::{check_outputs, CholeskyError, GaussianProcess};
use crate::algebra::OrthonormalBasis;
use crate::parameters::{kernel::Kernel, prior::Prior};
use nalgebra::{DMatrix, DVector};

/// The functions of the prior, seen through the covariance of the training outputs.
#[derive(Clone)]
pub(super) struct FittedPrior
{
    /// Converts the functions of the prior to an orthonormal basis.
    transformation: DMatrix<f64>,
    /// q * r = l^-1 * basis, where covariance = l * transpose(l)
    pub q: DMatrix<f64>,
    pub r: DMatrix<f64>
}

impl<KernelType: Kernel, PriorType: Prior> GaussianProcess<KernelType, PriorType>
{
    /// Returns the functions of the prior on the training inputs, or an error if they are not finite.
    pub(super) fn prior_functions(&self) -> Result<Option<DMatrix<f64>>, CholeskyError>
    {
        let functions = self.prior.functions(&self.training_inputs.as_matrix());
        let is_finite = functions.iter().flatten().all(|value| value.is_finite());
        if is_finite { Ok(functions) } else { Err(CholeskyError) }
    }

    /// Returns a basis of the functions of the prior on the training inputs, if the prior was fitted.
    pub(super) fn prior_basis(&self) -> Result<Option<OrthonormalBasis>, CholeskyError>
    {
        let functions = if self.is_prior_fitted { self.prior_functions()? } else { None };
        let basis = functions.map(|functions| OrthonormalBasis::new(&functions));
        Ok(basis.filter(|basis| basis.vectors.ncols() > 0))
    }

    /// Computes the influence of the current covariance on the functions of the prior.
    pub(super) fn make_fitted_prior(&self, basis: &OrthonormalBasis) -> FittedPrior
    {
        let qr = self.solve_l(&basis.vectors).qr();
        FittedPrior { transformation: basis.transformation.clone(), q: qr.q(), r: qr.r() }
    }

    /// Returns a matrix `e` such that `transpose(e) * e` is the covariance added to the predictions by the error on the prior.
    /// `kl` is `l^-1 * cov(train,input)`.
    pub(super) fn prior_deviations(&self, inputs: &DMatrix<f64>, kl: &DMatrix<f64>) -> Option<DMatrix<f64>>
    {
        // formula: transpose(r)^-1 * (transpose(basis(input)) - transpose(basis(train)) * cov(train,train)^-1 * cov(train,input))
        let FittedPrior { transformation, q, r } = self.fitted_prior.as_ref()?;
        let basis = self.prior.functions(inputs)? * transformation;
        let mut deviations = r.tr_solve_upper_triangular(&basis.transpose())?;
        deviations.gemm_tr(-1., q, kl, 1.);
        Some(deviations)
    }

    /// Sets the weights of the prior to their most likely value, given the covariance of the training outputs.
    /// This is known as [generalized least squares](https://en.wikipedia.org/wiki/Generalized_least_squares).
    ///
    /// The model is unchanged after an error.
    pub(super) fn fit_prior_weights(&mut self, fitted_prior: &FittedPrior) -> Result<(), CholeskyError>
    {
        let FittedPrior { transformation, q, r } = fitted_prior;
        let Some(functions) = self.prior_functions()?
        else
        {
            return Ok(());
        };
        let inputs = self.training_inputs.as_matrix();
        let outputs: DVector<f64> = self.training_outputs.as_vector() + self.prior.prior(&inputs);
        let coefficients =
            r.solve_upper_triangular(&q.tr_mul(&self.solve_l(&outputs))).ok_or(CholeskyError)?;
        let weights = transformation * coefficients;
        let expected = &functions * &weights;
        check_outputs(&(&outputs - &expected))?;

        self.prior.set_weights(&weights);
        let prior_outputs = self.prior.prior(&inputs);
        // Detects the mistakes of a user-defined prior, the margin accepts all rounding errors.
        let tolerance = 1e-5 * (functions.abs() * weights.abs()).max();
        assert!((&prior_outputs - expected).amax() <= tolerance,
                "The outputs of the prior should be equal to `functions * weights`.");
        self.training_outputs.assign(&(outputs - prior_outputs));
        Ok(())
    }
}
