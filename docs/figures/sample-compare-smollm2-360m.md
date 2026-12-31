# Sample size check: HuggingFaceTB/SmolLM2-360M-Instruct

Reference: hf fp32 cpu. 16 new tokens. Square brackets: 95% bootstrap confidence interval over prompts.

| config | prompts | mean KL | top-1 | token match |
|---|---|---|---|---|
| llama.cpp q8 cpu | first 21 | 0.0041 [0.0016, 0.0073] | 0.95 [0.86, 1.00] | 0.85 [0.72, 0.96] |
| llama.cpp q8 cpu | new 108 | 0.0030 [0.0025, 0.0035] | 0.94 [0.89, 0.97] | 0.72 [0.66, 0.78] |
| llama.cpp q8 cpu | all 129 | 0.0032 [0.0026, 0.0039] | 0.94 [0.89, 0.98] | 0.74 [0.68, 0.80] |
| onnxruntime fp32 cpu | first 21 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | new 108 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | all 129 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
