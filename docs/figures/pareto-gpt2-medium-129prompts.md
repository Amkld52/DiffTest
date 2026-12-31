# Speed vs correctness: openai-community/gpt2-medium

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 3.28e-11.

Speed: median over 3 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q8 cpu | 33.6 | 33.2-34.0 | 2.53e-02 [2.22e-02, 2.85e-02] | 10^9x | 0.79 [0.72, 0.86] | 0.43 | yes |
| hf fp32 cpu | 11.6 | 11.0-11.8 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 8.0 | 7.7-8.1 | 3.28e-11 [2.63e-11, 4.04e-11] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
