# Friedrich: Gaussian Process Regression

[![Crates.io](https://img.shields.io/crates/v/friedrich)](https://crates.io/crates/friedrich)
[![docs](https://img.shields.io/crates/v/friedrich?color=yellow&label=docs)](https://docs.rs/friedrich)

This library implements [Gaussian Process Regression](https://en.wikipedia.org/wiki/Gaussian_process), also known as [Kriging](https://en.wikipedia.org/wiki/Kriging), in Rust.
Our goal is to provide a solid and well-featured building block for other algorithms (such as [Bayesian Optimization](https://en.wikipedia.org/wiki/Bayesian_optimization)).

Gaussian processes extract a lot of information from their training data and return both a prediction and its uncertainty.
They can handle non-linear phenomena, take the noise of the data into account, and encode a prior on the output.
This makes them an algorithm of choice when data is scarce or when you need uncertainty bars.

However, the `O(n^3)` complexity of the training makes them unsuitable for large datasets.

## Functionalities

This implementation lets you:

- define a gaussian process with default parameters or using the builder pattern
- train it on multidimensional data
- fit the parameters (kernel, prior and noise) on the training data
- take the noise of each sample into account, if it is known
- pick a [kernel](https://docs.rs/friedrich/latest/friedrich/kernel/index.html), combine several of them, or define your own
- add additional samples efficiently (`O(n^2)`) and refit the process
- predict the mean, variance and covariance matrix for given inputs
- sample the distribution at a given position
- save and load a trained model with [serde](https://serde.rs/)

(See the [todo.md](https://github.com/nestordemeure/friedrich/blob/master/todo.md) file for the modifications that we consider.)

## Install

```sh
cargo add friedrich
```

It requires Rust 1.89 or newer. You will also need the following crates, in a compatible version, for some uses:

- [rand](https://crates.io/crates/rand) `0.10` to sample from a model
- [chrono](https://crates.io/crates/chrono) `0.4` to call `fit_parameters`
- [nalgebra](https://crates.io/crates/nalgebra) `0.35` to use its matrices or define your own kernels and priors
- [ndarray](https://crates.io/crates/ndarray) `0.17` to use its arrays

The following features are available:

- `friedrich_serde` (enabled by default) saves and loads models with [serde](https://serde.rs/)
- `friedrich_ndarray` accepts [ndarray](https://crates.io/crates/ndarray) arrays as inputs
- `friedrich_autodiff` computes the gradient of your own kernels with [num-dual](https://crates.io/crates/num-dual)

## Code sample

```rust
use friedrich::gaussian_process::GaussianProcess;

// Trains a gaussian process on a dataset of one-dimensional vectors.
let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
let gp = GaussianProcess::default(training_inputs, training_outputs);

// Predicts the mean and variance of a single point.
let input = vec![1.];
let (mean, var) = gp.predict_mean_variance(&input);
println!("prediction: {} ± {}", mean, var.sqrt());

// Makes several predictions.
let inputs = vec![vec![1.0], vec![2.0], vec![3.0]];
let outputs = gp.predict(&inputs);
println!("predictions: {:?}", outputs);

// Samples from the distribution.
let new_inputs = vec![vec![1.0], vec![2.0]];
let sampler = gp.sample_at(&new_inputs);
let mut rng = rand::rng();
println!("samples: {:?}", sampler.sample(&mut rng));
```

Use the builder to choose the kernel, the prior and the parameters to fit:

```rust
use friedrich::gaussian_process::GaussianProcess;
use friedrich::kernel::Matern2;

let training_inputs = vec![vec![0.8], vec![1.2], vec![3.8], vec![4.2]];
let training_outputs = vec![3.0, 4.0, -2.0, -2.0];
let gp = GaussianProcess::builder(training_inputs, training_outputs)
    .set_kernel(Matern2::default())
    .fit_kernel()
    .fit_prior()
    .train();
```

## Inputs

Most methods of this library work with the following `input -> output` pairs:

Input | Output | Description
---|---|---
`Vec<f64>` | `f64` | A single, multidimensional, sample.
`Vec<Vec<f64>>` | `Vec<f64>` | Each inner vector is a sample.
`DMatrix<f64>` | `DVector<f64>` | A [nalgebra](https://nalgebra.rs/) matrix with one row per sample.
`ArrayBase<f64, Ix1>` | `f64` | A single sample stored in a [ndarray](https://crates.io/crates/ndarray) array (using the `friedrich_ndarray` feature).
`ArrayBase<f64, Ix2>` | `Array1<f64>` | Each row is a sample (using the `friedrich_ndarray` feature).

Implement the [Input trait](https://docs.rs/friedrich/latest/friedrich/trait.Input.html) to add your own pairs.

## TODO

- Replace our Jacobi decomposition (`orthogonalize_columns`, in `src/parameters/prior.rs`) with the singular value decomposition of nalgebra, once a published version includes a fix for its [wrong results](https://github.com/dimforge/nalgebra/issues/1650). Three fixes are under review: [#1651](https://github.com/dimforge/nalgebra/pull/1651), [#1638](https://github.com/dimforge/nalgebra/pull/1638) and [#1590](https://github.com/dimforge/nalgebra/pull/1590).

## Why call it Friedrich?

Gaussian Processes are named after the [Gaussian distribution](https://en.wikipedia.org/wiki/Gaussian_function) which is itself named after [Carl Friedrich Gauss](https://en.wikipedia.org/wiki/Carl_Friedrich_Gauss).
