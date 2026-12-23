//! Serialization
//!
//! Functions to load models, including the ones that contain `null` values.
//! Human readable formats, such as JSON, store the values that are not finite as `null`.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use crate::parameters::kernel::RationalQuadratic;
use serde::de::{Error, SeqAccess, Visitor};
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

/// Format of the `RationalQuadratic` kernel when the fields have a name.
#[derive(Serialize, Deserialize)]
#[serde(rename = "RationalQuadratic")]
struct NamedRationalQuadratic
{
    alpha: f64,
    ls: f64,
    /// Older models have no amplitude.
    #[serde(default = "default_amplitude")]
    ampl: f64
}

fn default_amplitude() -> f64
{
    1.
}

/// Binary formats have no field names.
/// They start with a NaN, to distinguish them from older models that only contain `alpha` and `ls`.
impl Serialize for RationalQuadratic
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error>
    {
        let RationalQuadratic { alpha, ls, ampl } = *self;
        if serializer.is_human_readable()
        {
            NamedRationalQuadratic { alpha, ls, ampl }.serialize(serializer)
        }
        else
        {
            (f64::NAN, alpha, ls, ampl).serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for RationalQuadratic
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error>
    {
        struct BinaryVisitor;

        impl<'de> Visitor<'de> for BinaryVisitor
        {
            type Value = RationalQuadratic;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result
            {
                formatter.write_str("the parameters of a RationalQuadratic kernel")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error>
            {
                let mut next =
                    || values.next_element::<f64>()?.ok_or_else(|| A::Error::custom("missing parameter"));
                let first = next()?;
                if first.is_nan()
                {
                    Ok(RationalQuadratic::new(next()?, next()?, next()?))
                }
                else
                {
                    Ok(RationalQuadratic::new(first, next()?, default_amplitude()))
                }
            }
        }

        if deserializer.is_human_readable()
        {
            let NamedRationalQuadratic { alpha, ls, ampl } = Deserialize::deserialize(deserializer)?;
            Ok(RationalQuadratic { alpha, ls, ampl })
        }
        else
        {
            deserializer.deserialize_tuple(4, BinaryVisitor)
        }
    }
}
