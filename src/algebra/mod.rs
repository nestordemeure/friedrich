//! Operations on matrix
//!
//! Various internal operations

mod extendable_matrix;
mod orthonormal;
mod reduction;
#[cfg(feature = "friedrich_serde")]
pub mod serialization;
pub use extendable_matrix::{EMatrix, EVector, Inputs};
pub use orthonormal::OrthonormalBasis;
pub use reduction::Reduction;

use crate::parameters::kernel::Kernel;
use accurate::dot::{traits::DotAccumulator, Dot2};
use nalgebra::{storage::Storage, Cholesky, DMatrix, DVector, Dyn, Matrix, ViewStorage, U1};

//-----------------------------------------------------------------------------
// ARBITRARY STORAGE TYPES

/// Matrix with an arbitrary storage.
///
/// `S: Storage<f64, Dyn, Dyn>`
pub type SMatrix<S> = Matrix<f64, Dyn, Dyn, S>;

/// Vector with an arbitrary storage.
///
/// `S: Storage<f64, Dyn, U1>`
pub type SVector<S> = Matrix<f64, Dyn, U1, S>;

//-----------------------------------------------------------------------------
// SLICE TYPES

/// Represents a slice of a matrix.
pub type MatrixSlice<'a> = Matrix<f64, Dyn, Dyn, ViewStorage<'a, f64, Dyn, Dyn, U1, Dyn>>;

/// Represents a view to a column from a matrix.
pub type VectorSlice<'a> = Matrix<f64, Dyn, U1, ViewStorage<'a, f64, Dyn, U1, U1, Dyn>>;

//-----------------------------------------------------------------------------
// COVARIANCE MATRIX

/// The model cannot be trained, as the Cholesky decomposition of its covariance matrix failed or its outputs are not finite.
///
/// The usual causes are values that are not finite, or a kernel that is not positive definite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CholeskyError;

impl std::fmt::Display for CholeskyError
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result
    {
        write!(f,
               "Cholesky decomposition failed, check the inputs, the outputs, the kernel and the prior, or increase the noise")
    }
}

impl std::error::Error for CholeskyError {}

/// Computes `value + transpose(x) * y` with a compensation of the rounding errors.
///
/// The result is as precise as if the precision was doubled, which matters when large products cancel out.
/// See [Accurate Sum and Dot Product](https://doi.org/10.1137/030601818).
pub fn compensated_dot<S1: Storage<f64, Dyn, U1>, S2: Storage<f64, Dyn, U1>>(value: f64,
                                                                             x: &SVector<S1>,
                                                                             y: &SVector<S2>)
                                                                             -> f64
{
    let products = x.iter().copied().zip(y.iter().copied());
    let result = Dot2::from(value).absorb(products).dot();
    // The compensation overflows before the products do.
    if result.is_finite() { result } else { value + x.dot(y) }
}

/// Computes `matrix - transpose(factor) * factor`, where `factor` is `l^-1 * cov(train,input)`.
///
/// The factor contains large values that cancel out with the matrix, most of them are usually in its first rows.
/// The rows are subtracted a few at a time, as the rounding errors of a single product would be proportional to these values.
pub fn subtract_product(matrix: &mut DMatrix<f64>, factor: &DMatrix<f64>)
{
    let nb_rows = factor.nrows();
    let mut start = 0;
    while start < nb_rows
    {
        let step = if start < 32 { 1 } else { 16 };
        let rows = factor.rows(start, step.min(nb_rows - start));
        // `gemm_tr` is slower than a product for large matrices.
        matrix.gemm(-1., &rows.transpose(), &rows, 1.);
        start += step;
    }
}

/// Returns true if all the values are identical, up to rounding errors.
pub fn is_constant<S: Storage<f64, Dyn, U1>>(values: &SVector<S>) -> bool
{
    values.max() - values.min() <= 1e-14 * values.amax()
}

/// Computes the variance of some outputs.
/// It is exactly zero if they are identical, without rounding errors.
pub fn output_variance<S: Storage<f64, Dyn, U1>>(outputs: &SVector<S>) -> f64
{
    if is_constant(outputs) { 0. } else { outputs.variance() }
}

/// Computes the Cholesky decomposition of the covariance matrix of some inputs.
/// Adds the variance of the noise of each row to the diagonal.
/// Relies on the fact that only the lower triangular part of the matrix is needed for the decomposition.
///
/// If the matrix is numerically singular, a small jitter is added to its diagonal.
pub fn make_cholesky_cov_matrix<K: Kernel>(inputs: Inputs,
                                           kernel: &K,
                                           noise_variance: impl Fn(usize) -> f64)
                                           -> Result<Cholesky<f64, Dyn>, CholeskyError>
{
    let nb_inputs = inputs.nrows();
    let reduction = Reduction::new(kernel, inputs, noise_variance(0));
    let start = reduction.nb_steps();
    let (mut covariance, first_row) = reduction.symmetric(inputs.skip(start));
    for i in 0..nb_inputs - start
    {
        covariance[(i, i)] += noise_variance(start + i);
    }
    let scales = reduction.scales(inputs.skip(start), &covariance);
    let cholesky = make_cholesky(covariance, &scales)?;
    if start == 0
    {
        return Ok(cholesky);
    }
    let mut l = DMatrix::zeros(nb_inputs, nb_inputs);
    l[(0, 0)] = reduction.standard_deviation();
    l.view_mut((1, 0), (nb_inputs - 1, 1)).tr_copy_from(&first_row);
    l.view_mut((1, 1), (nb_inputs - 1, nb_inputs - 1)).copy_from(&cholesky.unpack());
    Ok(Cholesky::pack_dirty(l))
}

/// Computes the Cholesky decomposition of a covariance matrix.
/// If the matrix is numerically singular, a small jitter is added to its diagonal.
///
/// `variances` gives the scale of the values that were used to compute each row of the matrix.
/// It sets the size of the rounding errors and of the jitter.
pub fn make_cholesky(matrix: DMatrix<f64>,
                     variances: &DVector<f64>)
                     -> Result<Cholesky<f64, Dyn>, CholeskyError>
{
    if let Some(cholesky) =
        decompose(matrix.clone()).filter(|c| is_well_conditioned(c, variances, variances.nrows()))
    {
        return Ok(cholesky);
    }

    // Adds the smallest jitter that makes the decomposition succeed.
    let diagonal = matrix.diagonal();
    // The rounding errors of a row are proportional to its variance, the minimum is for rows full of zeros.
    let minimum = 1e-12 * variances.mean();
    let scales = variances.map(|v| v.max(minimum));
    for exponent in -12..=-4
    {
        let mut jittered = matrix.clone();
        jittered.set_diagonal(&(&diagonal + &scales * 10f64.powi(exponent)));
        if let Some(cholesky) =
            decompose(jittered).filter(|c| is_well_conditioned(c, variances, variances.nrows()))
        {
            return Ok(cholesky);
        }
    }

    Err(CholeskyError)
}

/// Size of the matrix products in the decompositions.
const BLOCK_SIZE: usize = 64;

/// Number of columns that are decomposed together.
/// A larger number increases the rounding errors of matrices that are almost singular.
const NB_DECOMPOSED_COLUMNS: usize = 16;

/// Computes the Cholesky decomposition of a matrix, block by block, from its lower triangular part.
/// It is a lot faster than the function of nalgebra for large matrices, as it relies on matrix products.
fn decompose(mut matrix: DMatrix<f64>) -> Option<Cholesky<f64, Dyn>>
{
    // formula: [[a, transpose(b)], [b, c]] = l * transpose(l)
    // l = [[l_a, 0], [l_b, l_c]]
    // l_a = cholesky(a)
    // l_b = b * transpose(l_a)^-1
    // l_c = cholesky(c - l_b * transpose(l_b))
    let n = matrix.nrows();
    for start in (0..n).step_by(NB_DECOMPOSED_COLUMNS)
    {
        let size = NB_DECOMPOSED_COLUMNS.min(n - start);
        let end = start + size;
        let l_a = matrix.view((start, start), (size, size)).into_owned().cholesky()?.unpack();
        matrix.view_mut((start, start), (size, size)).copy_from(&l_a);

        let mut l_b_transposed = matrix.view((end, start), (n - end, size)).transpose();
        l_a.solve_lower_triangular_mut(&mut l_b_transposed);
        let l_b = l_b_transposed.transpose();
        matrix.view_mut((end, start), (n - end, size)).copy_from(&l_b);

        // Only updates the lower triangular part of c.
        for col in (end..n).step_by(BLOCK_SIZE)
        {
            let nb_cols = BLOCK_SIZE.min(n - col);
            matrix.view_mut((col, col), (n - col, nb_cols))
                  .gemm(-1., &l_b.rows(col - end, n - col), &l_b_transposed.columns(col - end, nb_cols), 1.);
        }
    }
    matrix.fill_upper_triangle(0., 1);
    Some(Cholesky::pack_dirty(matrix))
}

/// Returns false if a pivot of the decomposition is not finite or is so small that it only contains rounding errors.
/// `variances` gives the scale of the values that were used to compute each row of the matrix.
/// `matrix_size` is the number of rows of the full matrix if only its last rows are given.
fn is_well_conditioned(cholesky: &Cholesky<f64, Dyn>, variances: &DVector<f64>, matrix_size: usize) -> bool
{
    let tolerance = matrix_size as f64 * f64::EPSILON;
    cholesky.l_dirty()
            .diagonal()
            .iter()
            .zip(variances.iter())
            .all(|(l, v)| l.is_finite() && l * l > tolerance * v)
}

/// Computes the inverse of a matrix from its Cholesky decomposition.
/// It is a lot faster than the function of nalgebra for large matrices, as it relies on matrix products.
pub fn inverse_cholesky(cholesky: &Cholesky<f64, Dyn>) -> DMatrix<f64>
{
    // formula: transpose(l^-1) * l^-1, as a sum over blocks of rows of l^-1
    let l_inv = inverse_lower_triangular(&cholesky.l());
    let n = l_inv.nrows();
    let mut inverse = DMatrix::zeros(n, n);
    for start in (0..n).step_by(BLOCK_SIZE)
    {
        // The values after the diagonal are zeros.
        let end = (start + BLOCK_SIZE).min(n);
        let rows = l_inv.view((start, 0), (end - start, end)).into_owned();
        let rows_transposed = rows.transpose();
        // Only computes the lower triangular part of the inverse.
        for col in (0..end).step_by(BLOCK_SIZE)
        {
            let nb_cols = BLOCK_SIZE.min(end - col);
            inverse.view_mut((col, col), (end - col, nb_cols))
                   .gemm(1., &rows_transposed.rows(col, end - col), &rows.columns(col, nb_cols), 1.);
        }
    }
    inverse.fill_upper_triangle_with_lower_triangle();
    inverse
}

/// Computes the inverse of a lower triangular matrix, block by block.
fn inverse_lower_triangular(l: &DMatrix<f64>) -> DMatrix<f64>
{
    let n = l.nrows();
    if n <= BLOCK_SIZE
    {
        return l.solve_lower_triangular(&DMatrix::identity(n, n)).expect("The matrix is singular.");
    }
    // formula: [[a, 0], [b, c]]^-1 = [[a^-1, 0], [-c^-1 * b * a^-1, c^-1]]
    let half = n / 2;
    let a_inv = inverse_lower_triangular(&l.view((0, 0), (half, half)).into_owned());
    let c_inv = inverse_lower_triangular(&l.view((half, half), (n - half, n - half)).into_owned());
    let b_inv = -(&c_inv * (l.view((half, 0), (n - half, half)) * &a_inv));
    let mut l_inv = DMatrix::zeros(n, n);
    l_inv.view_mut((0, 0), (half, half)).copy_from(&a_inv);
    l_inv.view_mut((half, half), (n - half, n - half)).copy_from(&c_inv);
    l_inv.view_mut((half, 0), (n - half, half)).copy_from(&b_inv);
    l_inv
}

/// Adds rows to a covariance matrix by extending its Cholesky decomposition.
/// This is a O(n²*c) operation where n is the number of rows of the covariance matrix and c the number of new rows.
/// `all_inputs` contains the inputs, the last ones are the ones that are not in the decomposition.
///
/// Returns `None` if the update is numerically unstable, the decomposition must then be computed from scratch.
pub fn add_rows_cholesky_cov_matrix<K: Kernel>(cholesky: &Cholesky<f64, Dyn>,
                                               all_inputs: Inputs,
                                               kernel: &K,
                                               noise_variance: impl Fn(usize) -> f64)
                                               -> Option<Cholesky<f64, Dyn>>
{
    // formula, for a matrix split in old and new rows :
    // l = [[l_old, 0], [transpose(x), l_new]]
    // x = l_old^-1 * cov(old,new)
    // l_new = cholesky(cov(new,new) - transpose(x)*x)
    let l_old = cholesky.l_dirty();
    let nb_inputs = all_inputs.nrows();
    let nb_old = l_old.nrows();
    let nb_new = nb_inputs - nb_old;
    let new_inputs = all_inputs.skip(nb_old);

    let reduction = Reduction::new(kernel, all_inputs, noise_variance(0));
    let start = reduction.nb_steps();
    let old_inputs = all_inputs.take(nb_old);
    let references = reduction.reference_covariances(old_inputs);
    let mut x = reduction.covariance(old_inputs, &references, new_inputs);
    if !reduction.solve(l_old, &mut x)
    {
        return None;
    }

    let (mut covariance, _) = reduction.symmetric(new_inputs);
    covariance.fill_upper_triangle_with_lower_triangle();
    for i in 0..nb_new
    {
        covariance[(i, i)] += noise_variance(nb_old + i);
    }
    let scales = reduction.scales(new_inputs, &covariance);
    subtract_product(&mut covariance, &x.rows(start, nb_old - start).into_owned());
    let l_new = covariance.cholesky().filter(|c| is_well_conditioned(c, &scales, nb_inputs))?;

    let mut l = DMatrix::<f64>::zeros(nb_inputs, nb_inputs);
    l.view_mut((0, 0), (nb_old, nb_old)).copy_from(l_old);
    l.view_mut((nb_old, 0), (nb_new, nb_old)).tr_copy_from(&x);
    l.view_mut((nb_old, nb_old), (nb_new, nb_new)).copy_from(l_new.l_dirty());
    l.fill_upper_triangle(0., 1);
    Some(Cholesky::pack_dirty(l))
}

#[cfg(test)]
mod tests
{
    use super::*;

    #[test]
    fn compensated_dot_is_precise_and_does_not_overflow()
    {
        let x = DVector::from_vec(vec![1e10 + 1., 1e10, 3.]);
        let y = DVector::from_vec(vec![1e10 - 1., -1e10, 1.]);
        // (1e10 + 1) * (1e10 - 1) - 1e20 = -1
        assert_eq!(compensated_dot(0.5, &x, &y), 2.5);
        let large = DVector::from_vec(vec![1e305, 1e305]);
        assert_eq!(compensated_dot(0., &large, &DVector::from_vec(vec![1., 2.])), 3e305);
    }

    #[test]
    fn subtract_product_matches_nalgebra()
    {
        for n in [0, 1, 31, 32, 33, 48, 49, 500]
        {
            let factor = DMatrix::from_fn(n, 7, |i, j| ((i * 7 + j) as f64).sin());
            let mut matrix = DMatrix::from_element(7, 7, 2.);
            let expected = &matrix - factor.transpose() * &factor;
            subtract_product(&mut matrix, &factor);
            assert!((matrix - expected).amax() < 1e-11, "size {n}");
        }
    }

    #[test]
    fn decompose_matches_nalgebra()
    {
        for n in [0, 1, 2, 16, 17, 80, 81, 150]
        {
            let mut matrix = DMatrix::from_fn(n, n, |i, j| {
                (-(i as f64 - j as f64).powi(2) / 50.).exp() + if i == j { 0.1 } else { 0. }
            });
            let expected = matrix.clone().cholesky().unwrap().l();
            // The upper triangular part is ignored.
            matrix.fill_upper_triangle(f64::NAN, 1);
            let l = decompose(matrix.clone()).unwrap().unpack_dirty();
            assert!((l - expected).iter().all(|difference| difference.abs() < 1e-12), "size {n}");
            if n > 0
            {
                matrix[(n - 1, n - 1)] = 0.;
                assert!(decompose(matrix).is_none(), "size {n}");
            }
        }
    }

    #[test]
    fn inverse_cholesky_matches_nalgebra()
    {
        for n in [1, 2, 64, 65, 150]
        {
            let matrix = DMatrix::from_fn(n, n, |i, j| {
                (-(i as f64 - j as f64).powi(2) / 50.).exp() + if i == j { 0.1 } else { 0. }
            });
            let cholesky = matrix.cholesky().unwrap();
            assert!((inverse_cholesky(&cholesky) - cholesky.inverse()).amax() < 1e-10, "size {n}");
        }
    }
}
