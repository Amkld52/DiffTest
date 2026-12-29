# Speed vs correctness: ibm-granite/granite-4.0-350m

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 7.27e-12.

Speed: median over 3 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q8 cpu | 57.4 | 56.1-57.8 | 5.54e-03 [3.98e-03, 7.79e-03] | 10^9x | 0.96 [0.92, 0.99] | 0.76 | yes |
| hf fp32 cpu | 15.8 | 15.8-16.5 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 10.3 | 10.3-10.5 | 7.27e-12 [6.25e-12, 8.44e-12] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
