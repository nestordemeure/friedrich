use super::Inputs;
use crate::parameters::kernel::Kernel;
use nalgebra::{DMatrix, DVector, RowDVector};

/// First step of the Cholesky decomposition of the training covariance, computed without its rounding errors.
///
/// With a large length scale, all the covariances are almost equal to the constant of the kernel.
/// The first step of the decomposition removes this constant, but the digits that matter were already lost.
/// Thus we compute the result of this step from the kernel without its constant.
///
/// The first training sample is the reference: what is left is the covariance once this sample is known.
/// Nothing is removed if the kernel does not have a constant or if the reference does not have a noise.
pub struct Reduction<'a, K: Kernel>
{
    kernel: &'a K,
    /// Constant of the kernel, zero if nothing is removed.
    constant: f64,
    reference: &'a [f64],
    /// Variance of the output of the reference, without the constant.
    rest: f64,
    /// Variance of the output of the reference.
    variance: f64
}

impl<'a, K: Kernel> Reduction<'a, K>
{
    /// `noise_variance` is the variance of the noise of the first training sample.
    pub fn new(kernel: &'a K, training_inputs: Inputs<'a>, noise_variance: f64) -> Self
    {
        let reference = training_inputs.row(0);
        let rest = kernel.kernel(reference, reference) + noise_variance;
        let constant = kernel.constant();
        let variance = constant + rest;
        // A reference without noise would give an infinite weight to the samples that have the same input.
        let is_valid = constant > 0. && constant.is_normal() && variance.is_normal() && noise_variance > 0.;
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
    pub fn reference_covariances(&self, inputs: Inputs) -> DVector<f64>
    {
        let mut covariances = DVector::zeros(inputs.nrows());
        if self.constant > 0.
        {
            self.kernel.kernel_batch(self.reference, &inputs, covariances.as_mut_slice());
        }
        covariances
    }

    /// Computes `cov(x,y) - cov(x,reference) * cov(reference,y) / variance` for several x.
    ///
    /// `covariances` contains the covariances without the constant, `references_x` and `reference_y` the ones with the reference.
    fn reduce(&self, covariances: &mut [f64], references_x: &[f64], reference_y: f64)
    {
        if self.constant == 0.
        {
            // The kernel can have a constant that is not valid.
            let constant = self.kernel.constant();
            covariances.iter_mut().for_each(|covariance| *covariance += constant);
            return;
        }
        // formula: k(x,y) + (constant * (rest - k(x,reference) - k(reference,y)) - k(x,reference) * k(reference,y)) / variance
        let constant = self.constant / self.variance;
        let reference_y_ratio = reference_y / self.variance;
        let offset = constant * (self.rest - reference_y);
        for (covariance, &reference_x) in covariances.iter_mut().zip(references_x)
        {
            *covariance += offset - reference_x * (constant + reference_y_ratio);
        }
    }

    /// First row of the transposed decomposition, for some inputs.
    fn first_row(&self, reference_covariances: &DVector<f64>) -> RowDVector<f64>
    {
        reference_covariances.map(|c| (self.constant + c) / self.variance.sqrt()).transpose()
    }

    /// Computes the lower triangular part of the covariance of some inputs, and the first column of its decomposition.
    pub fn symmetric(&self, inputs: Inputs) -> (DMatrix<f64>, RowDVector<f64>)
    {
        let references = self.reference_covariances(inputs);
        let nb_inputs = inputs.nrows();
        let mut result = DMatrix::zeros(nb_inputs, nb_inputs);
        for col in 0..nb_inputs
        {
            let covariances = &mut result.as_mut_slice()[col * nb_inputs + col..(col + 1) * nb_inputs];
            self.kernel.kernel_batch(inputs.row(col), &inputs.skip(col), covariances);
            self.reduce(covariances, &references.as_slice()[col..], references[col]);
        }
        let first_row = self.first_row(&references);
        (result, first_row)
    }

    /// Computes the variances of some inputs.
    pub fn variances(&self, inputs: Inputs) -> DVector<f64>
    {
        let references = self.reference_covariances(inputs);
        DVector::from_fn(inputs.nrows(), |i, _| {
            let input = inputs.row(i);
            let mut variance = [self.kernel.kernel(input, input)];
            self.reduce(&mut variance, &[references[i]], references[i]);
            variance[0]
        })
    }

    /// Computes the covariance between the training samples and some inputs.
    /// If a step is done, its first row is the one of `l^-1 * cov(train,input)`.
    ///
    /// `training_references` is the output of `reference_covariances` for the training samples.
    pub fn covariance(&self,
                      training_inputs: Inputs,
                      training_references: &DVector<f64>,
                      inputs: Inputs)
                      -> DMatrix<f64>
    {
        let mut result = DMatrix::zeros(training_inputs.nrows(), inputs.nrows());
        for (col, mut covariances) in result.column_iter_mut().enumerate()
        {
            let covariances = covariances.as_mut_slice();
            self.kernel.kernel_batch(inputs.row(col), &training_inputs, covariances);
            // The first training sample is the reference.
            let reference = covariances[0];
            self.reduce(covariances, training_references.as_slice(), reference);
            if self.constant > 0.
            {
                covariances[0] = (self.constant + reference) / self.variance.sqrt();
            }
        }
        result
    }

    /// Computes `l^-1 * cov(train,input)` from the output of `covariance`.
    pub fn solve(&self, l: &DMatrix<f64>, covariance: &mut DMatrix<f64>) -> bool
    {
        let start = self.nb_steps();
        let size = l.nrows() - start;
        let mut rest = covariance.rows_mut(start, size);
        l.view((start, start), (size, size)).solve_lower_triangular_mut(&mut rest)
    }
}
