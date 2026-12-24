use nalgebra::{DMatrix, DVector};

#[cfg(feature = "friedrich_ndarray")]
use ndarray::{Array1, ArrayBase, Data, Ix1, Ix2};

//-----------------------------------------------------------------------------
// TRAITS

/// Implemented by the types that can store the inputs of a gaussian process.
///
/// It handles the conversion to nalgebra types and gives the associated output types.
/// Most methods of this library work with the following `input -> output` pairs:
///
/// Input | Output | Description
/// ---|---|---
/// [`Vec<f64>`] | [`f64`] | A single, multidimensional, sample.
/// [`Vec<Vec<f64>>`] | [`Vec<f64>`] | Each inner vector is a sample.
/// [`DMatrix<f64>`] | [`DVector<f64>`] | A [nalgebra](https://nalgebra.rs/) matrix with one row per sample.
/// [`ArrayBase<f64, Ix1>`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html) | [`f64`] | A single sample stored in a [ndarray](https://crates.io/crates/ndarray) array (using the `friedrich_ndarray` feature).
/// [`ArrayBase<f64, Ix2>`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html) | [`Array1<f64>`](https://docs.rs/ndarray/latest/ndarray/type.Array1.html) | Each row is a sample (using the `friedrich_ndarray` feature).
///
/// If your inputs have a single dimension, put each value in its own vector: `vec![vec![0.8], vec![1.2]]`.
///
/// Implement this trait to use your own input type:
///
/// ```rust
/// use friedrich::gaussian_process::GaussianProcess;
/// use friedrich::Input;
/// use nalgebra::{DMatrix, DVector};
///
/// /// Positions on a map.
/// struct Positions(Vec<[f64; 2]>);
///
/// impl Input for Positions
/// {
///     type InVector = Vec<f64>;
///     type OutVector = Vec<f64>;
///
///     fn to_dmatrix(m: &Self) -> DMatrix<f64>
///     {
///         // One row per sample.
///         DMatrix::from_fn(m.0.len(), 2, |row, column| m.0[row][column])
///     }
///
///     fn to_dvector(v: &Vec<f64>) -> DVector<f64>
///     {
///         DVector::from_column_slice(v)
///     }
///
///     fn from_dvector(v: &DVector<f64>) -> Vec<f64>
///     {
///         v.as_slice().to_vec()
///     }
/// }
///
/// let positions = Positions(vec![[0., 1.], [2., 0.5], [3., 3.]]);
/// let gp = GaussianProcess::default(positions, vec![12., 14., 9.]);
/// println!("predictions: {:?}", gp.predict(&Positions(vec![[1., 1.], [2., 2.]])));
/// ```
pub trait Input: Sized
{
    /// Type of the vectors that store the training outputs.
    type InVector: Sized;
    /// Type of the vectors returned by the methods.
    type OutVector;

    /// Converts the inputs to a DMatrix with one row per sample.
    fn to_dmatrix(m: &Self) -> DMatrix<f64>;

    /// Optional: converts an owned input matrix to a DMatrix.
    /// This function is used to reduce copies when the input type is compatible with DMatrix.
    fn into_dmatrix(m: Self) -> DMatrix<f64>
    {
        Self::to_dmatrix(&m)
    }

    /// Converts an input vector to a DVector.
    fn to_dvector(v: &Self::InVector) -> DVector<f64>;

    /// Optional: converts an owned input vector to a DVector.
    /// This function is used to reduce copies when the input type is compatible with DVector.
    fn into_dvector(v: Self::InVector) -> DVector<f64>
    {
        Self::to_dvector(&v)
    }

    /// Converts a DVector to an output vector.
    fn from_dvector(v: &DVector<f64>) -> Self::OutVector;
}

//-----------------------------------------------------------------------------
// IMPLEMENTATIONS

/// Direct implementation.
impl Input for DMatrix<f64>
{
    type InVector = DVector<f64>;
    type OutVector = DVector<f64>;

    /// Converts an input matrix to a DMatrix.
    fn to_dmatrix(m: &Self) -> DMatrix<f64>
    {
        m.clone()
    }

    /// Converts an input vector to a DVector.
    fn to_dvector(v: &Self::InVector) -> DVector<f64>
    {
        v.clone()
    }

    /// Converts an input matrix to a DMatrix.
    fn into_dmatrix(m: Self) -> DMatrix<f64>
    {
        m
    }

    /// Converts an input vector to a DVector.
    fn into_dvector(v: Self::InVector) -> DVector<f64>
    {
        v
    }

    /// Converts a DVector to an output vector.
    fn from_dvector(v: &DVector<f64>) -> Self::OutVector
    {
        v.clone()
    }
}

/// Single row.
impl Input for Vec<f64>
{
    type InVector = f64;
    type OutVector = f64;

    /// Converts an input matrix to a DMatrix.
    fn to_dmatrix(m: &Self) -> DMatrix<f64>
    {
        DMatrix::from_row_slice(1, m.len(), m)
    }

    /// Converts an input vector to a DVector.
    fn to_dvector(v: &Self::InVector) -> DVector<f64>
    {
        DVector::from_element(1, *v)
    }

    /// Converts a DVector to an output vector.
    fn from_dvector(v: &DVector<f64>) -> Self::OutVector
    {
        assert_eq!(v.nrows(), 1);
        v[0]
    }
}

/// Multiple rows, base rust type.
impl Input for Vec<Vec<f64>>
{
    type InVector = Vec<f64>;
    type OutVector = Vec<f64>;

    /// Converts an input matrix to a DMatrix.
    fn to_dmatrix(m: &Self) -> DMatrix<f64>
    {
        let nb_rows = m.len();
        let nb_cols = m.first().map_or(0, |row| row.len());
        assert!(m.iter().all(|row| row.len() == nb_cols), "All the rows should have the same length.");
        DMatrix::from_fn(nb_rows, nb_cols, |r, c| m[r][c])
    }

    /// Converts an input vector to a DVector.
    fn to_dvector(v: &Self::InVector) -> DVector<f64>
    {
        DVector::from_column_slice(v)
    }

    /// Converts an input vector to a DVector.
    fn into_dvector(v: Self::InVector) -> DVector<f64>
    {
        DVector::from_vec(v)
    }

    /// Converts a DVector to an output vector.
    fn from_dvector(v: &DVector<f64>) -> Self::OutVector
    {
        v.iter().cloned().collect()
    }
}

/// Multiple rows, ndarray array type.
#[cfg(feature = "friedrich_ndarray")]
impl<D: Data<Elem = f64>> Input for ArrayBase<D, Ix2>
{
    type InVector = ArrayBase<D, Ix1>;
    type OutVector = Array1<f64>;

    /// Converts an input matrix to a DMatrix.
    fn to_dmatrix(m: &Self) -> DMatrix<f64>
    {
        // Use `.t()` to get from row-major to col-major.
        DMatrix::from_iterator(m.nrows(), m.ncols(), m.t().iter().cloned())
    }

    /// Converts an input vector to a DVector.
    fn to_dvector(v: &Self::InVector) -> DVector<f64>
    {
        DVector::from_iterator(v.len(), v.iter().cloned())
    }

    /// Converts a DVector to an output vector.
    fn from_dvector(v: &DVector<f64>) -> Self::OutVector
    {
        v.iter().cloned().collect()
    }
}

/// Single row, ndarray array type.
#[cfg(feature = "friedrich_ndarray")]
impl<D: Data<Elem = f64>> Input for ArrayBase<D, Ix1>
{
    type InVector = f64;
    type OutVector = f64;

    /// Converts an input matrix to a DMatrix.
    fn to_dmatrix(m: &Self) -> DMatrix<f64>
    {
        DMatrix::from_iterator(1, m.len(), m.iter().cloned())
    }

    /// Converts an input vector to a DVector.
    fn to_dvector(v: &Self::InVector) -> DVector<f64>
    {
        DVector::from_element(1, *v)
    }

    /// Converts a DVector to an output vector.
    fn from_dvector(v: &DVector<f64>) -> Self::OutVector
    {
        assert_eq!(v.nrows(), 1);
        v[0]
    }
}
