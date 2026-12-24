//! Orthonormal basis of the columns of a matrix.

use super::{is_constant, SMatrix};
use nalgebra::{storage::Storage, DMatrix, DVector, Dyn};

/// An [orthonormal basis](https://en.wikipedia.org/wiki/Orthonormal_basis) of the columns of a matrix, without the redundant columns.
#[derive(Clone, Debug)]
pub struct OrthonormalBasis
{
    /// One vector per column, they are orthogonal and have a norm of one.
    pub vectors: DMatrix<f64>,
    /// vectors = matrix * transformation
    pub transformation: DMatrix<f64>
}

impl OrthonormalBasis
{
    /// Uses a [singular value decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition): matrix = vectors * singular values * transpose(v)
    pub fn new<S: Storage<f64, Dyn, Dyn>>(matrix: &SMatrix<S>) -> Self
    {
        let mut values = matrix.clone_owned();
        let (nb_rows, nb_columns) = values.shape();
        // With a constant column, the other ones are centered. Otherwise their variations can be lost in the rounding errors of large values.
        let constant = values.column_iter().position(|column| column.amax() > 0. && is_constant(&column));
        let mut means = DVector::zeros(nb_columns);
        let mut scales = DVector::zeros(nb_columns);
        let mut rounding_errors = DVector::zeros(nb_columns);
        for (i, mut column) in values.column_iter_mut().enumerate()
        {
            let is_redundant = constant.is_some() && is_constant(&column);
            let rounding_error = f64::EPSILON * column.amax() * (nb_rows as f64).sqrt();
            if constant.is_some()
            {
                means[i] = column.mean();
                column.add_scalar_mut(-means[i]);
                // Removes the rounding error of the mean, otherwise it looks like a direction if the columns are linked.
                let mean_error = column.mean();
                column.add_scalar_mut(-mean_error);
            }
            let norm = column.norm();
            // Only the rounding errors of a constant column are left.
            scales[i] = if is_redundant || norm == 0. { 0. } else { 1. / norm };
            column.scale_mut(scales[i]);
            rounding_errors[i] = rounding_error * scales[i];
        }

        let v = orthogonalize_columns(&mut values);
        let singular_values: Vec<_> = values.column_iter().map(|column| column.norm()).collect();
        let largest = singular_values.iter().copied().fold(0., f64::max);
        // Ignores the directions that only contain rounding errors.
        let errors = v.abs().tr_mul(&rounding_errors);
        let mut order: Vec<_> =
            (0..values.ncols()).filter(|&i| singular_values[i] > errors[i].max(1e-12 * largest)).collect();
        order.sort_by(|&i, &j| singular_values[j].total_cmp(&singular_values[i]));
        // The constant uses one of the possible directions.
        order.truncate(if constant.is_some() { nb_rows - 1 } else { nb_rows });

        let mut vectors = DMatrix::from_fn(nb_rows, order.len(), |row, i| {
            values[(row, order[i])] / singular_values[order[i]]
        });
        let mut transformation = DMatrix::from_fn(nb_columns, order.len(), |row, i| {
            scales[row] * v[(row, order[i])] / singular_values[order[i]]
        });
        if let Some(constant) = constant
        {
            let value = matrix[(0, constant)];
            let offsets = transformation.tr_mul(&means) / -value;
            transformation.row_mut(constant).tr_copy_from(&offsets);
            let norm = (nb_rows as f64).sqrt();
            vectors = vectors.insert_column(0, 1. / norm);
            transformation = transformation.insert_column(0, 0.);
            transformation[(constant, 0)] = 1. / (value * norm);
        }
        OrthonormalBasis { vectors, transformation }
    }
}

/// Multiplies a matrix by a rotation `v` that makes its columns orthogonal, returns `v`.
///
/// This is the [one-sided Jacobi algorithm](https://en.wikipedia.org/wiki/Singular_value_decomposition#One-sided_Jacobi_algorithm).
/// If there are more columns than rows, the result has as many columns as rows.
///
/// We do not use the decomposition of nalgebra, as it can be wrong for small matrices.
fn orthogonalize_columns(matrix: &mut DMatrix<f64>) -> DMatrix<f64>
{
    let nb_columns = matrix.ncols();
    if nb_columns > matrix.nrows()
    {
        // transpose(matrix) = q * r, thus we only need the decomposition of transpose(r), which is smaller.
        let qr = matrix.transpose().qr();
        *matrix = qr.r().transpose();
        return qr.q() * orthogonalize_columns(matrix);
    }
    let mut v = DMatrix::identity(nb_columns, nb_columns);
    // A column that is smaller than this only contains rounding errors, it would never be orthogonal.
    let negligible = (4. * f64::EPSILON).powi(2) * matrix.norm_squared();
    // It usually converges in about ten iterations.
    for _ in 0..50
    {
        let mut is_orthogonal = true;
        for i in 0..nb_columns
        {
            for j in (i + 1)..nb_columns
            {
                let (norm_i, norm_j) = (matrix.column(i).norm_squared(), matrix.column(j).norm_squared());
                let product = matrix.column(i).dot(&matrix.column(j));
                if product.abs() <= f64::EPSILON * (norm_i * norm_j).sqrt()
                   || norm_i.min(norm_j) <= negligible
                {
                    continue;
                }
                is_orthogonal = false;
                let zeta = (norm_j - norm_i) / (2. * product);
                let tangent = zeta.signum() / (zeta.abs() + zeta.hypot(1.));
                let cosine = 1. / tangent.hypot(1.);
                let sine = cosine * tangent;
                for m in [&mut *matrix, &mut v]
                {
                    for row in 0..m.nrows()
                    {
                        let (a, b) = (m[(row, i)], m[(row, j)]);
                        m[(row, i)] = cosine * a - sine * b;
                        m[(row, j)] = sine * a + cosine * b;
                    }
                }
            }
        }
        if is_orthogonal
        {
            break;
        }
    }
    v
}
