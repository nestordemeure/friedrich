# TODO

List of features and modifications considered for inclusion (from most likely to least likely):

- For 0.9: compute the kernels without the part that a fitted prior absorbs, such as `exp(-u) - 1` instead of `exp(-u)` with a constant prior. With a large length scale, this part takes most of the digits of a `f64`, and the rounding errors limit the precision of the fit. This is the idea behind [intrinsic random functions](https://en.wikipedia.org/wiki/Kriging#IRFk). The kernels that do not implement it would work as they do now.
- Replace the builder pattern with a macro (might rely on [duang](https://crates.io/crates/duang) or something similar)
- Improve test coverage

- Replace our Jacobi decomposition (`orthogonalize_columns`, in `src/algebra/orthonormal.rs`) with the singular value decomposition of nalgebra, once a published version includes a fix for its [wrong results](https://github.com/dimforge/nalgebra/issues/1650). Three fixes are under review: [#1651](https://github.com/dimforge/nalgebra/pull/1651), [#1638](https://github.com/dimforge/nalgebra/pull/1638) and [#1590](https://github.com/dimforge/nalgebra/pull/1590).
- Replace our Cholesky decomposition by blocks (`decompose`, in `src/algebra/mod.rs`) with the one of nalgebra, once it is as fast on large matrices.
- Improve the samples drawn from a model that is almost singular (`MultivariateNormal::with_variances`): the jitter of the decomposition can be larger than the predicted variances, the samples then vary too much.
- Reduce memory usage (the fit, in particular, stores several `n²` elements matrices)
- Store the original output vector (this might simplify some formula)
- Simplify the kernel trait

- Add [benchmarks](http://www.resibots.eu/limbo/release-2.0/reg_benchmarks.html) to confirm correctness and validate performance
- Add simple [kernel regression](https://en.wikipedia.org/wiki/Kernel_regression#Nadaraya%E2%80%93Watson_kernel_regression) (not as clever but much faster and can be turned into a solid method with proper output uncertainty).

- Deal with multidimensional outputs (one can build one GP per output but it is much more efficient and actually meaningful to use one kernel and just rescale the output variance differently for each output). This would require some API change to keep things working and covariance on multidimensional output will require a bit of thinking.
- Introduce low rank gaussian processes using [this](https://arxiv.org/abs/1505.06195) low rank Cholesky decomposition? (it is an interesting alternative to sparse and variational GP) It might be interesting to try and couple it with an implicit matrix representation (having a function calling the kernel whenever a point is needed rather than building the `n²` elements matrix)

*Do not hesitate to start an issue if you want to contribute to one of these points.*
