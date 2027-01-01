# Speed vs correctness: Qwen/Qwen2.5-0.5B-Instruct

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 2.35e-11.

Speed: median over 2 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q5_k_m cpu (official GGUF, different weights) | 54.2 | 53.6-54.7 | 6.12e-02 [5.08e-02, 7.26e-02] | 10^9x | 0.85 [0.79, 0.91] | 0.43 | left out (different weights) |
| llama.cpp q6_k cpu (official GGUF, different weights) | 46.2 | 41.2-51.3 | 3.00e-02 [2.46e-02, 3.65e-02] | 10^9x | 0.91 [0.85, 0.95] | 0.53 | left out (different weights) |
| llama.cpp q4_k_m cpu (official GGUF, different weights) | 46.2 | 40.2-52.3 | 9.69e-02 [7.20e-02, 1.34e-01] | 10^10x | 0.81 [0.74, 0.88] | 0.41 | left out (different weights) |
| llama.cpp q8 cpu (official GGUF, different weights) | 34.0 | 31.7-36.3 | 2.98e-02 [2.44e-02, 3.57e-02] | 10^9x | 0.90 [0.84, 0.95] | 0.51 | left out (different weights) |
| llama.cpp f16 cpu (official GGUF, different weights) | 24.0 | 18.9-29.2 | 2.64e-02 [2.17e-02, 3.17e-02] | 10^9x | 0.91 [0.86, 0.96] | 0.52 | left out (different weights) |
| hf fp32 cpu | 12.9 | 12.5-13.3 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 8.6 | 8.5-8.6 | 2.35e-11 [1.62e-11, 3.39e-11] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.

Official GGUF files marked "different weights" hold other weights than the HF model (docs/gguf_provenance.md). They are listed, and drawn as hollow grey points, but take no part in the best trade-offs.
