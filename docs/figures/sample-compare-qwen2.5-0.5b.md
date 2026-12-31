# Sample size check: Qwen/Qwen2.5-0.5B-Instruct

Reference: hf fp32 cpu. 16 new tokens. Square brackets: 95% bootstrap confidence interval over prompts.

| config | prompts | mean KL | top-1 | token match |
|---|---|---|---|---|
| llama.cpp q8 cpu | first 21 | 0.0332 [0.0183, 0.0538] | 0.90 [0.76, 1.00] | 0.58 [0.42, 0.74] |
| llama.cpp q8 cpu | new 108 | 0.0291 [0.0237, 0.0352] | 0.90 [0.83, 0.95] | 0.50 [0.43, 0.57] |
| llama.cpp q8 cpu | all 129 | 0.0298 [0.0244, 0.0357] | 0.90 [0.84, 0.95] | 0.51 [0.45, 0.57] |
| onnxruntime fp32 cpu | first 21 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | new 108 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | all 129 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
