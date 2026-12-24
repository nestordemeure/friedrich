use super::{SMatrix, make_covariance_matrix};
use crate::parameters::kernel::Kernel;
use nalgebra::{DMatrix, DMatrixViewMut, DVector, RowDVector, storage::Storage, Dyn};

/// First step of the Cholesky decomposition of the training covariance, computed without its rounding errors.
///
/// With a large length scale, all the covariances are almost equal to a constant.
/// The first step of the decomposition removes this constant, but the digits that matter were already lost.
/// Thus we compute the result of this step from the rest of the kernel, once its constant is removed.
///
/// The first training sample is the reference: what is left is the covariance once this sample is known.
/// Nothing is removed from the kernels that do not have a constant.
pub struct Reduction<'a, K: Kernel>
{
    kernel: &'a K,
    /// Constant of the kernel, zero if nothing is removed.
    constant: f64,
    reference: RowDVector<f64>,
    /// Variance of the output of the reference, without the constant.
    rest: f64,
    /// Variance of the output of the reference.
    variance: f64
}

impl<'a, K: Kernel> Reduction<'a, K>
{
    /// `noise_variance` is the variance of the noise of the first training sample.
    pub fn new<S: Storage<f64, Dyn, Dyn>>(kernel: &'a K,
                                          training_inputs: &SMatrix<S>,
                                          noise_variance: f64)
                                          -> Self
    {
        let reference = training_inputs.row(0).into_owned();
        let rest = kernel.kernel_without_constant(&reference, &reference) + noise_variance;
        let constant = kernel.constant();
        let variance = constant + rest;
        let is_valid = constant.is_normal() && constant > 0. && variance.is_normal() && variance > 0.;
        Reduction { kernel, constant: if is_valid { constant } else { 0. }, reference, rest, variance }
    }

    /// Number of steps of the decomposition that are already done, zero or one.
    pub fn nb_steps(&self) -> usize
    {
        if self.constant > 0. { 1 } else { 0 }
    }

    /// Standard deviation of the output of the reference.
    pub fn standard_deviation(&self) -> f64
    {
        self.variance.sqrt()
    }

    /// Covariance between the reference and some inputs, without the constant.
    fn reference_covariances<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> DVector<f64>
    {
        let covariance = |row| self.kernel.kernel_without_constant(&self.reference, &inputs.row(row));
        if self.constant > 0.
        {
            DVector::from_fn(inputs.nrows(), |row, _| covariance(row))
        }
        else
        {
            DVector::zeros(inputs.nrows())
        }
    }

    /// Computes `cov(x,y) - cov(x,reference) * cov(reference,y) / variance` from the covariances without the constant.
    fn reduce(&self, covariance: f64, reference_x: f64, reference_y: f64) -> f64
    {
        if self.constant == 0.
        {
            return covariance;
        }
        self.constant / self.variance * (self.rest + covariance - reference_x - reference_y)
        + self.rest / self.variance * covariance
        - reference_x / self.variance * reference_y
    }

    /// First row of the transposed decomposition, for some inputs.
    fn first_row(&self, reference_covariances: &DVector<f64>) -> RowDVector<f64>
    {
        reference_covariances.map(|c| (self.constant + c) / self.variance.sqrt()).transpose()
    }

    /// Computes the lower triangular part of the covariance of some inputs, and the first column of its decomposition.
    pub fn symmetric<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>)
                                                -> (DMatrix<f64>, RowDVector<f64>)
    {
        let references = self.reference_covariances(inputs);
        let mut result = DMatrix::zeros(inputs.nrows(), inputs.nrows());
        for (col, x) in inputs.row_iter().enumerate()
        {
            for (row, y) in inputs.row_iter().enumerate().skip(col)
            {
                let covariance = self.kernel.kernel_without_constant(&x, &y);
                result[(row, col)] = self.reduce(covariance, references[row], references[col]);
            }
        }
        let first_row = self.first_row(&references);
        (result, first_row)
    }

    /// Computes the variances of some inputs.
    pub fn variances<S: Storage<f64, Dyn, Dyn>>(&self, inputs: &SMatrix<S>) -> DVector<f64>
    {
        let references = self.reference_covariances(inputs);
        DVector::from_fn(inputs.nrows(), |i, _| {
            let input = inputs.row(i);
            self.reduce(self.kernel.kernel_without_constant(&input, &input), references[i], references[i])
        })
    }

    /// Computes the covariance between the training samples and some inputs.
    /// Its first row is the one of `l^-1 * cov(train,input)` if a step is done.
    pub fn covariance<S1: Storage<f64, Dyn, Dyn>, S2: Storage<f64, Dyn, Dyn>>(&self,
                                                                              training_inputs: &SMatrix<S1>,
                                                                              inputs: &SMatrix<S2>)
                                                                              -> DMatrix<f64>
    {
        if self.constant == 0.
        {
            return make_covariance_matrix(training_inputs, inputs, self.kernel);
        }
        let training_references = self.reference_covariances(training_inputs);
        let references = self.reference_covariances(inputs);
        let mut result = DMatrix::from_fn(training_inputs.nrows(), inputs.nrows(), |row, col| {
            let covariance = self.kernel.kernel_without_constant(&training_inputs.row(row), &inputs.row(col));
            self.reduce(covariance, training_references[row], references[col])
        });
        result.set_row(0, &self.first_row(&references));
        result
    }

    /// Computes `l^-1 * cov(train,input)` from the output of `covariance`.
    pub fn solve(&self, l: &DMatrix<f64>, covariance: &mut DMatrix<f64>) -> bool
    {
        let start = self.nb_steps();
        let size = l.nrows() - start;
        let mut rest: DMatrixViewMut<f64> = covariance.rows_mut(start, size).into();
        l.view((start, start), (size, size)).solve_lower_triangular_mut(&mut rest)
    }
}
