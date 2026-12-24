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
    /// Converts the functions of the prior to a basis without redundant functions.
    transformation: DMatrix<f64>,
    /// l^-1 * basis, where covariance = l * transpose(l)
    whitened_basis: DMatrix<f64>,
    /// QR decomposition of the whitened basis.
    pub q: DMatrix<f64>,
    pub r: DMatrix<f64>
}

impl<KernelType: Kernel, PriorType: Prior> GaussianProcess<KernelType, PriorType>
{
    /// Returns a basis of the functions of the prior on the training inputs, if the prior was fitted.
    pub(super) fn prior_basis(&self) -> Option<OrthonormalBasis>
    {
        if !self.is_prior_fitted
        {
            return None;
        }
        let functions = self.prior.functions(&self.training_inputs.as_matrix())?;
        let basis = match &self.fitted_prior
        {
            // Without redundant functions, the previous transformation stays valid when samples are added.
            Some(FittedPrior { transformation, .. }) if transformation.is_square() =>
            {
                OrthonormalBasis { vectors: functions * transformation,
                                   transformation: transformation.clone() }
            }
            _ => OrthonormalBasis::new(&functions)
        };
        Some(basis).filter(|basis| basis.vectors.ncols() > 0)
    }

    /// Computes the influence of the current covariance on the functions of the prior.
    pub(super) fn make_fitted_prior(&self, basis: &OrthonormalBasis) -> FittedPrior
    {
        let whitened_basis = self.solve_l(&basis.vectors);
        let qr = whitened_basis.clone().qr();
        FittedPrior { transformation: basis.transformation.clone(), whitened_basis, q: qr.q(), r: qr.r() }
    }

    /// Returns a matrix `e` such that `transpose(e) * e` is the covariance added to the predictions by the error on the prior.
    /// `kl` is `l^-1 * cov(train,input)`.
    pub(super) fn prior_deviations(&self, inputs: &DMatrix<f64>, kl: &DMatrix<f64>) -> Option<DMatrix<f64>>
    {
        // formula: transpose(r)^-1 * (transpose(basis(input)) - transpose(basis(train)) * cov(train,train)^-1 * cov(train,input))
        let FittedPrior { transformation, whitened_basis, r, .. } = self.fitted_prior.as_ref()?;
        let mut deviations = (self.prior.functions(inputs)? * transformation).transpose();
        deviations.gemm_tr(-1., whitened_basis, kl, 1.);
        r.tr_solve_upper_triangular(&deviations)
    }

    /// Sets the weights of the prior to their most likely value, given the covariance of the training outputs.
    /// This is known as [generalized least squares](https://en.wikipedia.org/wiki/Generalized_least_squares).
    pub(super) fn fit_prior_weights(&mut self, fitted_prior: &FittedPrior) -> Result<(), CholeskyError>
    {
        let FittedPrior { transformation, q, r, .. } = fitted_prior;
        let inputs = self.training_inputs.as_matrix();
        let outputs: DVector<f64> = self.training_outputs.as_vector() + self.prior.prior(&inputs);
        let coefficients =
            r.solve_upper_triangular(&q.tr_mul(&self.solve_l(&outputs))).ok_or(CholeskyError)?;
        let weights = transformation * coefficients;
        check_outputs(&weights)?;
        self.prior.set_weights(&weights);
        let residuals = outputs - self.prior.prior(&inputs);
        check_outputs(&residuals)?;
        self.training_outputs.assign(&residuals);
        Ok(())
    }
}
