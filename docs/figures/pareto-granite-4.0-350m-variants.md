# Speed vs correctness: ibm-granite/granite-4.0-350m

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 7.27e-12.

Speed: median over 2 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q5_k_m cpu | 69.5 | 68.8-70.2 | 6.54e-02 [5.21e-02, 8.11e-02] | 10^10x | 0.87 [0.81, 0.92] | 0.48 | yes |
| llama.cpp q8 cpu | 59.0 | 58.5-59.5 | 5.54e-03 [3.98e-03, 7.79e-03] | 10^9x | 0.96 [0.92, 0.99] | 0.76 | yes |
| llama.cpp q6_k cpu | 57.3 | 47.1-67.5 | 2.93e-02 [2.43e-02, 3.50e-02] | 10^10x | 0.91 [0.85, 0.95] | 0.58 |  |
| llama.cpp f16 cpu | 37.8 | 37.8-37.9 | 8.16e-05 [6.56e-05, 1.00e-04] | 10^7x | 1.00 [1.00, 1.00] | 0.99 | yes |
| llama.cpp q4_k_m cpu | 17.5 | 17.4-17.7 | 1.86e-01 [1.50e-01, 2.29e-01] | 10^10x | 0.81 [0.74, 0.88] | 0.31 |  |
| hf fp32 cpu | 16.2 | 16.1-16.4 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 10.4 | 10.4-10.4 | 7.27e-12 [6.25e-12, 8.44e-12] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
