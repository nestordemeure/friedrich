//! Resizable matrices
//!
//! Matrix and vectors that can be extended with additional rows.

use super::{MatrixSlice, VectorSlice};
use crate::algebra::{SMatrix, SVector};
use nalgebra::*;
use nalgebra::{storage::Storage, Dyn, U1};

//-----------------------------------------------------------------------------
// MATRIX

/// A matrix that can grow to add additional rows efficiently.
#[derive(Clone)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
#[cfg_attr(feature = "friedrich_serde", serde(from = "SavedMatrix"))]
pub struct EMatrix
{
    data: DMatrix<f64>,
    nrows: usize,
    /// Same values, row by row.
    #[cfg_attr(feature = "friedrich_serde", serde(skip_serializing))]
    rows: Vec<f64>
}

/// The fields of an `EMatrix`, as they are stored in a file.
#[cfg(feature = "friedrich_serde")]
#[derive(serde::Deserialize)]
struct SavedMatrix
{
    #[serde(deserialize_with = "crate::algebra::serialization::deserialize_matrix")]
    data: DMatrix<f64>,
    nrows: usize
}

#[cfg(feature = "friedrich_serde")]
impl From<SavedMatrix> for EMatrix
{
    fn from(SavedMatrix { data, nrows }: SavedMatrix) -> Self
    {
        // The number of rows can be wrong in a corrupted file, see `is_valid`.
        let rows = data.rows(0, nrows.min(data.nrows())).transpose().as_slice().to_vec();
        EMatrix { data, nrows, rows }
    }
}

/// Several inputs, given to [`Kernel::kernel_batch`](crate::kernel::Kernel::kernel_batch) and [`Kernel::gradient_batch`](crate::kernel::Kernel::gradient_batch).
#[derive(Clone, Copy, Debug)]
pub struct Inputs<'a>
{
    /// Values column by column, `stride` is the distance between two columns.
    columns: &'a [f64],
    stride: usize,
    /// Values row by row.
    rows: &'a [f64],
    /// Index of the first row.
    start: usize,
    end: usize,
    ncols: usize
}

impl<'a> Inputs<'a>
{
    /// Gives access to the rows of a matrix, use it to test your own kernels.
    ///
    /// It requires the matrix and its transpose, `matrix.transpose()`, as an input must be stored without gaps.
    pub fn new(matrix: &'a DMatrix<f64>, transpose: &'a DMatrix<f64>) -> Self
    {
        assert_eq!((matrix.nrows(), matrix.ncols()),
                   (transpose.ncols(), transpose.nrows()),
                   "The second matrix should be the transpose of the first one.");
        Inputs { columns: matrix.as_slice(),
                 stride: matrix.nrows(),
                 rows: transpose.as_slice(),
                 start: 0,
                 end: matrix.nrows(),
                 ncols: matrix.ncols() }
    }

    /// Returns the number of inputs.
    pub fn nrows(&self) -> usize
    {
        self.end - self.start
    }

    /// Returns the number of columns.
    pub fn ncols(&self) -> usize
    {
        self.ncols
    }

    /// Returns an input.
    pub fn row(&self, row: usize) -> &'a [f64]
    {
        let start = (self.start + row) * self.ncols;
        &self.rows[start..start + self.ncols]
    }

    /// Returns the values of a column for all the inputs.
    pub fn column(&self, column: usize) -> &'a [f64]
    {
        &self.columns[column * self.stride + self.start..column * self.stride + self.end]
    }

    /// Returns the inputs without the first ones.
    pub(crate) fn skip(self, nrows: usize) -> Self
    {
        Inputs { start: self.start + nrows, ..self }
    }

    /// Returns the first inputs.
    pub(crate) fn take(self, nrows: usize) -> Self
    {
        Inputs { end: self.start + nrows, ..self }
    }

    /// Copies some of the columns.
    pub(crate) fn select_columns(&self, columns: &[usize]) -> DMatrix<f64>
    {
        DMatrix::from_iterator(self.nrows(),
                               columns.len(),
                               columns.iter().flat_map(|&column| self.column(column).iter().copied()))
    }
}

impl EMatrix
{
    pub fn new(data: DMatrix<f64>) -> Self
    {
        let nrows = data.nrows();
        let rows = data.transpose().as_slice().to_vec();
        EMatrix { data, nrows, rows }
    }

    /// Adds rows to the matrix.
    pub fn add_rows<S: Storage<f64, Dyn, Dyn>>(&mut self, rows: &SMatrix<S>)
    {
        // If we do not have enough rows, we grow the underlying matrix.
        let capacity = self.data.nrows();
        let required_size = self.nrows + rows.nrows();
        if required_size > capacity
        {
            // Compute new capacity.
            let grown_capacity = (3 * capacity) / 2; // capacity increased by a factor 1.5
            let new_capacity = std::cmp::max(required_size, grown_capacity);
            // Builds new matrix with more rows.
            let mut new_data = DMatrix::zeros(new_capacity, self.data.ncols());
            new_data.index_mut((..self.nrows, ..)).copy_from(&self.as_matrix());
            self.data = new_data;
        }

        // Add rows below data.
        self.data.index_mut((self.nrows..required_size, ..)).copy_from(rows);
        self.nrows += rows.nrows();
        self.rows.extend(rows.transpose().iter());
    }

    /// Returns the rows, in the format used by the kernels.
    pub fn as_inputs(&self) -> Inputs<'_>
    {
        Inputs { columns: self.data.as_slice(),
                 stride: self.data.nrows(),
                 rows: &self.rows,
                 start: 0,
                 end: self.nrows,
                 ncols: self.data.ncols() }
    }

    /// Returns a slice to the data inside the extendable matrix.
    pub fn as_matrix(&self) -> MatrixSlice<'_>
    {
        self.data.index((..self.nrows, ..))
    }

    /// Removes the last rows to only keep the `nrows` first ones.
    pub fn truncate(&mut self, nrows: usize)
    {
        self.nrows = self.nrows.min(nrows);
        self.rows.truncate(self.nrows * self.data.ncols());
    }

    /// Returns false if there are more rows than what is stored, which can happen in a corrupted file.
    #[cfg(feature = "friedrich_serde")]
    pub fn is_valid(&self) -> bool
    {
        self.nrows <= self.data.nrows()
    }
}

//-----------------------------------------------------------------------------
// VECTOR

/// A vector that can grow to add additional entries efficiently.
#[derive(Clone)]
#[cfg_attr(feature = "friedrich_serde", derive(serde::Deserialize, serde::Serialize))]
pub struct EVector
{
    #[cfg_attr(feature = "friedrich_serde",
               serde(deserialize_with = "crate::algebra::serialization::deserialize_vector"))]
    data: DVector<f64>,
    nrows: usize
}

impl EVector
{
    pub fn new(data: DVector<f64>) -> Self
    {
        let nrows = data.nrows();
        EVector { data, nrows }
    }

    /// Adds rows to the vector.
    pub fn add_rows<S: Storage<f64, Dyn, U1>>(&mut self, rows: &SVector<S>)
    {
        // If we do not have enough rows, we grow the underlying vector.
        let capacity = self.data.nrows();
        let required_size = self.nrows + rows.nrows();
        if required_size > capacity
        {
            // Compute new capacity.
            let grown_capacity = (3 * capacity) / 2; // capacity increased by a factor 1.5
            let new_capacity = std::cmp::max(required_size, grown_capacity);
            // Builds new matrix with more rows.
            let mut new_data = DVector::zeros(new_capacity);
            new_data.index_mut((..self.nrows, ..)).copy_from(&self.as_vector());
            self.data = new_data;
        }

        // Add rows below data.
        self.data.index_mut((self.nrows..required_size, ..)).copy_from(rows);
        self.nrows += rows.nrows();
    }

    /// Returns a slice to the data inside the extendable vector.
    pub fn as_vector(&self) -> VectorSlice<'_>
    {
        self.data.index((..self.nrows, ..))
    }

    /// Removes the last rows to only keep the `nrows` first ones.
    pub fn truncate(&mut self, nrows: usize)
    {
        self.nrows = self.nrows.min(nrows);
    }

    /// Returns false if there are more rows than what is stored, which can happen in a corrupted file.
    #[cfg(feature = "friedrich_serde")]
    pub fn is_valid(&self) -> bool
    {
        self.nrows <= self.data.nrows()
    }

    /// Assigns new content to the vector.
    /// The new vector must be of the same size as the old vector.
    pub fn assign<S: Storage<f64, Dyn, U1>>(&mut self, rows: &SVector<S>)
    {
        assert_eq!(rows.nrows(), self.nrows);
        self.data.index_mut((..rows.nrows(), ..)).copy_from(rows);
    }
}

#[cfg(test)]
mod tests
{
    use super::*;
    use crate::conversion::Input;

    #[test]
    fn ematrix_add_rows_extend_size_when_some_of_current_data_is_masked()
    {
        let x = Input::into_dmatrix(vec![vec![1.0f64], vec![2.0f64]]);
        let mut e = EMatrix::new(x.clone());
        for _ in 0..5
        {
            e.add_rows(&x);
        }
    }
}
