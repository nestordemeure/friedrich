//! Serialization
//!
//! Functions to load models, including the ones that contain `null` values.
//! Human readable formats, such as JSON, store the values that are not finite as `null`.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Values, number of rows and number of columns of a matrix.
type SavedMatrix = (Vec<Option<f64>>, usize, usize);

fn into_values(values: Vec<Option<f64>>) -> Vec<f64>
{
    values.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

fn into_matrix<E: serde::de::Error>((values, nrows, ncols): SavedMatrix) -> Result<DMatrix<f64>, E>
{
    if nrows.checked_mul(ncols) != Some(values.len())
    {
        return Err(E::custom("the size of the matrix does not match its number of values"));
    }
    Ok(DMatrix::from_vec(nrows, ncols, into_values(values)))
}

pub fn deserialize_matrix<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DMatrix<f64>, D::Error>
{
    if deserializer.is_human_readable()
    {
        into_matrix(SavedMatrix::deserialize(deserializer)?)
    }
    else
    {
        DMatrix::deserialize(deserializer)
    }
}

pub fn deserialize_vector<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DVector<f64>, D::Error>
{
    if deserializer.is_human_readable()
    {
        let (values, nrows, _) = <(Vec<Option<f64>>, usize, ())>::deserialize(deserializer)?;
        into_matrix((values, nrows, 1)).map(|matrix| matrix.column(0).into_owned())
    }
    else
    {
        DVector::deserialize(deserializer)
    }
}

pub fn deserialize_cholesky<'de, D: Deserializer<'de>>(deserializer: D)
                                                       -> Result<Cholesky<f64, Dyn>, D::Error>
{
    #[derive(Deserialize)]
    struct SavedCholesky
    {
        chol: SavedMatrix
    }

    if deserializer.is_human_readable()
    {
        into_matrix(SavedCholesky::deserialize(deserializer)?.chol).map(Cholesky::pack_dirty)
    }
    else
    {
        Cholesky::deserialize(deserializer)
    }
}

/// Takes the place of an optional number that is no longer used.
/// Binary formats have no field names, thus they need it to load older models.
#[derive(Default)]
pub struct UnusedOption;

impl Serialize for UnusedOption
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error>
    {
        serializer.serialize_none()
    }
}

impl<'de> Deserialize<'de> for UnusedOption
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error>
    {
        Option::<f64>::deserialize(deserializer).map(|_| UnusedOption)
    }
}
