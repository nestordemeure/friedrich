use friedrich::Input;
use friedrich::gaussian_process::GaussianProcess;
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ShapeBuilder, s};

/// Value of a coefficient, all of them are different.
fn value((row, col): (usize, usize)) -> f64
{
    (10 * row + col) as f64
}

#[test]
fn matrices_keep_their_rows_for_all_memory_layouts()
{
    let expected = DMatrix::from_fn(5, 3, |row, col| value((row, col)));

    let by_rows = Array2::from_shape_fn((5, 3), value);
    assert_eq!(Input::to_dmatrix(&by_rows), expected);

    let by_columns = Array2::from_shape_fn((5, 3).f(), value);
    assert_eq!(Input::to_dmatrix(&by_columns), expected);

    let transposed = Array2::from_shape_fn((3, 5), |(col, row)| value((row, col))).reversed_axes();
    assert_eq!(Input::to_dmatrix(&transposed), expected);

    // Views that are not contiguous or that have a negative step.
    let large = Array2::from_shape_fn((10, 7), |(row, col)| value((row / 2, col / 2)));
    assert_eq!(Input::to_dmatrix(&large.slice(s![..;2, ..6;2])), expected);
    let reversed = Array2::from_shape_fn((5, 3), |(row, col)| value((4 - row, col)));
    assert_eq!(Input::to_dmatrix(&reversed.slice(s![..;-1, ..])), expected);
}

#[test]
fn a_vector_is_a_single_sample()
{
    let sample = Array1::from_vec(vec![1., 2., 3.]);
    assert_eq!(Input::to_dmatrix(&sample), DMatrix::from_row_slice(1, 3, &[1., 2., 3.]));
}

#[test]
fn predictions_match_the_other_input_types()
{
    let inputs = Array2::from_shape_fn((12, 2), |(row, col)| ((row * (3 + 4 * col)) % 12) as f64 / 4.);
    let outputs = Array1::from_shape_fn(12, |row| inputs[(row, 0)].sin() + inputs[(row, 1)]);
    let expected_inputs = DMatrix::from_fn(12, 2, |row, col| inputs[(row, col)]);
    let expected_outputs = DVector::from_fn(12, |row, _| outputs[row]);

    let gp = GaussianProcess::default(inputs.clone(), outputs);
    let expected = GaussianProcess::default(expected_inputs.clone(), expected_outputs);
    let predictions: Array1<f64> = gp.predict(&inputs);
    assert_eq!(predictions.to_vec(), expected.predict(&expected_inputs).as_slice());

    let prediction: f64 = gp.predict(&inputs.row(3));
    assert!((prediction - predictions[3]).abs() < 1e-12);
}
