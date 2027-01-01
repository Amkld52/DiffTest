# Speed vs correctness: Qwen/Qwen2.5-0.5B-Instruct

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 2.35e-11.

Speed: median over 5 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q5_k_m selfconv cpu | 54.8 | 35.3-56.4 | 5.07e-02 [4.02e-02, 6.25e-02] | 10^9x | 0.89 [0.84, 0.95] | 0.51 | yes |
| llama.cpp q4_k_m cpu (official GGUF, different weights) | 53.9 | 35.9-62.9 | 9.69e-02 [7.20e-02, 1.34e-01] | 10^10x | 0.81 [0.74, 0.88] | 0.41 | left out (different weights) |
| llama.cpp q5_k_m cpu (official GGUF, different weights) | 51.0 | 35.1-55.6 | 6.12e-02 [5.08e-02, 7.26e-02] | 10^9x | 0.85 [0.79, 0.91] | 0.43 | left out (different weights) |
| llama.cpp q6_k cpu (official GGUF, different weights) | 50.5 | 33.0-54.0 | 3.00e-02 [2.46e-02, 3.65e-02] | 10^9x | 0.91 [0.85, 0.95] | 0.53 | left out (different weights) |
| llama.cpp q4_k_m selfconv cpu | 48.6 | 26.3-61.2 | 6.66e-02 [5.71e-02, 7.70e-02] | 10^9x | 0.89 [0.84, 0.95] | 0.45 |  |
| llama.cpp q8 selfconv cpu | 43.5 | 33.6-55.0 | 4.07e-03 [3.39e-03, 4.87e-03] | 10^8x | 0.97 [0.94, 0.99] | 0.77 | yes |
| llama.cpp q6_k selfconv cpu | 41.3 | 31.1-52.8 | 1.56e-02 [1.33e-02, 1.82e-02] | 10^9x | 0.94 [0.89, 0.98] | 0.64 |  |
| llama.cpp q8 cpu (official GGUF, different weights) | 37.0 | 32.6-56.1 | 2.98e-02 [2.44e-02, 3.57e-02] | 10^9x | 0.90 [0.84, 0.95] | 0.51 | left out (different weights) |
| llama.cpp f16 cpu (official GGUF, different weights) | 30.8 | 25.5-31.2 | 2.64e-02 [2.17e-02, 3.17e-02] | 10^9x | 0.91 [0.86, 0.96] | 0.52 | left out (different weights) |
| llama.cpp f16 selfconv cpu | 30.6 | 22.3-31.0 | 5.65e-06 [4.21e-06, 7.41e-06] | 10^5x | 0.99 [0.98, 1.00] | 0.99 | yes |
| hf fp32 cpu | 12.9 | 12.6-12.9 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 8.5 | 8.5-8.6 | 2.35e-11 [1.62e-11, 3.39e-11] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.

Official GGUF files marked "different weights" hold other weights than the HF model (docs/gguf_provenance.md). They are listed, and drawn as hollow grey points, but take no part in the best trade-offs.
