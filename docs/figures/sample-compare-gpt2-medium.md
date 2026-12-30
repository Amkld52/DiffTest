# Sample size check: openai-community/gpt2-medium

Reference: hf fp32 cpu. 16 new tokens. Square brackets: 95% bootstrap confidence interval over prompts.

| config | prompts | mean KL | top-1 | token match |
|---|---|---|---|---|
| llama.cpp q8 cpu | first 21 | 0.0287 [0.0214, 0.0361] | 0.90 [0.76, 1.00] | 0.63 [0.46, 0.79] |
| llama.cpp q8 cpu | new 108 | 0.0246 [0.0213, 0.0282] | 0.77 [0.69, 0.84] | 0.39 [0.33, 0.46] |
| llama.cpp q8 cpu | all 129 | 0.0253 [0.0222, 0.0285] | 0.79 [0.72, 0.86] | 0.43 [0.37, 0.50] |
| onnxruntime fp32 cpu | first 21 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | new 108 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | all 129 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
