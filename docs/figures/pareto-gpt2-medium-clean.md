# Speed vs correctness: openai-community/gpt2-medium

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 3.28e-11.

Speed: median over 5 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q4_k_m cpu | 72.8 | 43.8-76.4 | 2.63e-01 [2.30e-01, 2.97e-01] | 10^10x | 0.59 [0.50, 0.67] | 0.21 | yes |
| llama.cpp q5_k_m cpu | 64.5 | 41.4-70.1 | 2.61e-01 [2.29e-01, 2.94e-01] | 10^10x | 0.62 [0.53, 0.71] | 0.23 | yes |
| llama.cpp q6_k cpu | 55.7 | 32.9-63.1 | 2.59e-01 [2.27e-01, 2.91e-01] | 10^10x | 0.61 [0.53, 0.70] | 0.22 | yes |
| llama.cpp q8 cpu | 51.4 | 38.8-58.8 | 2.53e-02 [2.22e-02, 2.85e-02] | 10^9x | 0.79 [0.72, 0.86] | 0.43 | yes |
| llama.cpp f16 cpu | 37.9 | 19.2-38.8 | 1.15e-05 [1.03e-05, 1.26e-05] | 10^6x | 1.00 [1.00, 1.00] | 0.96 | yes |
| hf fp32 cpu | 14.9 | 11.9-16.0 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 10.3 | 8.0-10.5 | 3.28e-11 [2.63e-11, 4.04e-11] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
