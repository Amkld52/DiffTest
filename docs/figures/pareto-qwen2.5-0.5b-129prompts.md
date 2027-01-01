# Speed vs correctness: Qwen/Qwen2.5-0.5B-Instruct

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 2.35e-11.

Speed: median over 3 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q8 cpu (official GGUF, different weights) | 49.1 | 46.7-50.0 | 2.98e-02 [2.44e-02, 3.57e-02] | 10^9x | 0.90 [0.84, 0.95] | 0.51 | left out (different weights) |
| hf fp32 cpu | 10.0 | 9.9-10.1 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 9.4 | 9.4-9.7 | 2.35e-11 [1.62e-11, 3.39e-11] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.

Official GGUF files marked "different weights" hold other weights than the HF model (docs/gguf_provenance.md). They are listed, and drawn as hollow grey points, but take no part in the best trade-offs.
