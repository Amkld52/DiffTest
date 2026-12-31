# Speed vs correctness: EleutherAI/pythia-410m

Reference: hf fp32 cpu. Noise floor (largest mean KL of hf fp32 cuda, onnxruntime fp32 cpu): 1.49e-09.

Speed: median over 5 run(s), range = slowest to fastest run.

| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |
|---|---|---|---|---|---|---|---|
| llama.cpp q4_k_m cpu | 71.3 | 67.7-76.0 | 5.49e-02 [4.41e-02, 6.76e-02] | 10^8x | 0.84 [0.78, 0.91] | 0.37 | yes |
| llama.cpp q5_k_m cpu | 67.9 | 55.0-70.3 | 1.86e-02 [1.56e-02, 2.20e-02] | 10^7x | 0.88 [0.82, 0.94] | 0.54 | yes |
| llama.cpp q8 cpu | 51.6 | 35.7-56.6 | 1.62e-03 [1.41e-03, 1.86e-03] | 10^6x | 0.99 [0.98, 1.00] | 0.84 | yes |
| llama.cpp q6_k cpu | 38.9 | 36.6-61.9 | 1.12e-02 [9.50e-03, 1.34e-02] | 10^7x | 0.92 [0.88, 0.96] | 0.64 |  |
| llama.cpp f16 cpu | 37.4 | 35.0-41.1 | 1.16e-04 [9.89e-05, 1.36e-04] | 10^5x | 1.00 [1.00, 1.00] | 0.95 | yes |
| hf fp32 cpu | 16.7 | 16.4-17.0 | 0.00e+00 | reference | 1.00 | 1.00 | yes |
| onnxruntime fp32 cpu | 10.5 | 10.4-10.6 | 1.49e-09 [1.23e-09, 1.79e-09] | 1.0x | 1.00 [1.00, 1.00] | 1.00 |  |

Square brackets: 95% bootstrap confidence interval over prompts.

Best trade-off = no other setup is both at least as fast and at least as correct (by mean KL; KL at or below the noise floor counts as equal). Speeds whose ranges overlap cannot be told apart.
