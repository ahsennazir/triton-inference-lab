# Math

Reference calculations used across experiments.

## GEMM

For $Y_{M \times N} = X_{M \times K} \cdot W_{K \times N}$:

**FLOPs** (one multiply + one add per inner-product term):

$$
\text{FLOPs} \approx 2MNK
$$

**Throughput:**

$$
\text{TFLOPS} = \frac{2MNK}{t \times 10^{12}}
$$

where $t$ is execution time in seconds.
