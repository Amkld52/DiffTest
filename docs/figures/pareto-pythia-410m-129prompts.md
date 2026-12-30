# Speed vs correctness: EleutherAI/pythia-410m

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 1.49e-09.

Speed: median over 3 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q8 cpu | 35.4 | 34.9-36.0 | 1.62e-03 [1.41e-03, 1.86e-03] | 10^6x | 0.99 [0.98, 1.00] | 0.84 | yes |
| hf fp32 cpu | 13.0 | 13.0-13.0 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 8.3 | 8.2-8.3 | 1.49e-09 [1.23e-09, 1.79e-09] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
