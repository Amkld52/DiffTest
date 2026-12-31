# Speed vs correctness: HuggingFaceTB/SmolLM2-360M-Instruct

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 4.27e-12.

Speed: median over 5 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q8 cpu | 57.6 | 43.1-60.9 | 3.19e-03 [2.61e-03, 3.88e-03] | 10^9x | 0.94 [0.89, 0.98] | 0.74 | yes |
| hf fp32 cpu | 15.6 | 15.2-15.9 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 9.6 | 7.5-9.7 | 4.27e-12 [3.60e-12, 4.99e-12] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
