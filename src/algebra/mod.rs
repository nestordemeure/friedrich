//! Operations on matrix
//!
//! Various internal operations

mod extendable_matrix;
#[cfg(feature = "friedrich_serde")]
pub mod serialization;
pub use extendable_matrix::{EMatrix, EVector};

use crate::parameters::kernel::Kernel;
use nalgebra::{storage::Storage, Cholesky, DMatrix, DVector, Dyn, Matrix, ViewStorage, U1};

//-----------------------------------------------------------------------------
// ARBITRARY STORAGE TYPES

/// matrix with arbitrary storage
/// S: Storage<f64, Dyn, Dyn>
pub type SMatrix<S> = Matrix<f64, Dyn, Dyn, S>;

/// row vector with arbitrary storage
/// S: Storage<f64, U1, Dyn>
pub type SRowVector<S> = Matrix<f64, U1, Dyn, S>;

/// vector with arbitrary storage
/// S: Storage<f64, Dyn, U1>
pub type SVector<S> = Matrix<f64, Dyn, U1, S>;

//-----------------------------------------------------------------------------
// SLICE TYPES

/// represents a slice of a matrix
pub type MatrixSlice<'a> = Matrix<f64, Dyn, Dyn, ViewStorage<'a, f64, Dyn, Dyn, U1, Dyn>>;

/// represents a view to a column from a matrix
pub type VectorSlice<'a> = Matrix<f64, Dyn, U1, ViewStorage<'a, f64, Dyn, U1, U1, Dyn>>;

//-----------------------------------------------------------------------------
// COVARIANCE MATRIX

/// The Cholesky decomposition of the covariance matrix failed.
///
/// The usual causes are values that are not finite, or a kernel that is not positive definite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CholeskyError;

impl std::fmt::Display for CholeskyError
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result
    {
        write!(f, "Cholesky decomposition failed, check the inputs and the kernel, or increase the noise")
    }
}

impl std::error::Error for CholeskyError {}

/// computes a covariance matrix using a given kernel and two matrices
/// the output has one row per row in m1 and one column per row in m2
pub fn make_covariance_matrix<S1: Storage<f64, Dyn, Dyn>, S2: Storage<f64, Dyn, Dyn>, K: Kernel>(
    m1: &SMatrix<S1>,
    m2: &SMatrix<S2>,
    kernel: &K)
    -> DMatrix<f64>
{
    DMatrix::<f64>::from_fn(m1.nrows(), m2.nrows(), |r, c| {
        let x = m1.row(r);
        let y = m2.row(c);
        kernel.kernel(&x, &y)
    })
}

/// Computes the cholesky decomposition of the covariance matrix of some inputs.
/// Adds a given diagonal noise.
/// Relies on the fact that only the lower triangular part of the matrix is needed for the decomposition.
///
/// If the matrix is numerically singular, a small jitter is added to its diagonal.
pub fn make_cholesky_cov_matrix<S: Storage<f64, Dyn, Dyn>, K: Kernel>(
    inputs: &SMatrix<S>,
    kernel: &K,
    diagonal_noise: f64)
    -> Result<Cholesky<f64, Dyn>, CholeskyError>
{
    // Empty covariance matrix
    // The upper triangular part stays at zero.
    // TODO It would be faster to start with an an uninitialized matrix but it would require unsafe.
    let mut covmatix = DMatrix::<f64>::zeros(inputs.nrows(), inputs.nrows());

    // computes the covariance for all the lower triangular matrix
    for (col_index, x) in inputs.row_iter().enumerate()
    {
        for (row_index, y) in inputs.row_iter().enumerate().skip(col_index)
        {
            covmatix[(row_index, col_index)] = kernel.kernel(&x, &y);
        }

        // adds diagonal noise
        covmatix[(col_index, col_index)] += diagonal_noise * diagonal_noise;
    }

    let variances = covmatix.diagonal();
    make_cholesky(covmatix, &variances)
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
    if let Some(cholesky) = matrix.clone().cholesky().filter(|c| is_well_conditioned(c, variances))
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
        if let Some(cholesky) = jittered.cholesky().filter(|c| is_well_conditioned(c, variances))
        {
            return Ok(cholesky);
        }
    }

    Err(CholeskyError)
}

/// Returns false if a pivot of the decomposition is not finite or is so small that it only contains rounding errors.
/// `variances` gives the scale of the values that were used to compute each row of the matrix.
fn is_well_conditioned(cholesky: &Cholesky<f64, Dyn>, variances: &DVector<f64>) -> bool
{
    let tolerance = variances.nrows() as f64 * f64::EPSILON;
    cholesky.l_dirty()
            .diagonal()
            .iter()
            .zip(variances.iter())
            .all(|(l, v)| l.is_finite() && l * l > tolerance * v)
}

/// Add rows to the covariance matrix by updating its Cholesky decomposition in place.
/// This is a O(n²*c) operation where n is the number of rows of the covariance matrix and c the number of new rows.
/// `all_inputs` is a matrix with one row per input, the `nb_new_inputs` last rows are the one we want to add.
///
/// Returns false if the update is numerically unstable, the decomposition must then be computed from scratch.
pub fn add_rows_cholesky_cov_matrix<S: Storage<f64, Dyn, Dyn>, K: Kernel>(covmat_cholesky: &mut Cholesky<f64, Dyn>,
                                                                          all_inputs: &SMatrix<S>,
                                                                          nb_new_inputs: usize,
                                                                          kernel: &K,
                                                                          diagonal_noise: f64)
                                                                          -> bool
{
    // Extracts the number of old inputs and new inputs from full inputs.
    let nb_old_inputs = all_inputs.nrows() - nb_new_inputs;
    let new_inputs = all_inputs.rows(nb_old_inputs, nb_new_inputs);

    // Add samples one row at a time.
    for (row_index, row) in new_inputs.row_iter().enumerate()
    {
        // Index where the column will be added in the Cholesky decomposition.
        let col_index = nb_old_inputs + row_index;

        // Computes the column, the covariance between the new row and previous rows.
        let column_size = col_index + 1;
        let mut new_column = DVector::<f64>::from_fn(column_size, |training_row_index, _| {
            let training_row = all_inputs.row(training_row_index);
            kernel.kernel(&training_row, &row)
        });

        // Add diagonal noise.
        new_column[col_index] += diagonal_noise * diagonal_noise;

        // Updates the cholesky decomposition with O(n²) operation.
        *covmat_cholesky = covmat_cholesky.insert_column(col_index, new_column);
    }

    let variances = DVector::<f64>::from_iterator(all_inputs.nrows(),
                                                  all_inputs.row_iter().map(|x| {
                                                                           kernel.kernel(&x, &x)
                                                                           + diagonal_noise * diagonal_noise
                                                                       }));
    is_well_conditioned(covmat_cholesky, &variances)
}

/// Returns a vector with the gradient of the covariance matrix (which is a matrix) for each kernel parameter.
pub fn make_gradient_covariance_matrices<S: Storage<f64, Dyn, Dyn>, K: Kernel>(inputs: &SMatrix<S>,
                                                                               kernel: &K)
                                                                               -> Vec<DMatrix<f64>>
{
    // Empty covariance matrices.
    let mut covmatrices: Vec<_> =
        (0..kernel.nb_parameters()).map(|_| {
                                       DMatrix::<f64>::from_element(inputs.nrows(), inputs.nrows(), f64::NAN)
                                   })
                                   .collect();

    // Computes the covariance for all the lower triangular matrix.
    for (col_index, x) in inputs.row_iter().enumerate()
    {
        for (row_index, y) in inputs.row_iter().enumerate().skip(col_index)
        {
            for (&grad, mat) in kernel.gradient(&x, &y).iter().zip(covmatrices.iter_mut())
            {
                mat[(row_index, col_index)] = grad;
                mat[(col_index, row_index)] = grad;
            }
        }
    }

    covmatrices
}
