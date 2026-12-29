# Sample size check: ibm-granite/granite-4.0-350m

Reference: hf fp32 cpu. 16 new tokens. Square brackets: 95% bootstrap confidence interval over prompts.

| config | prompts | mean KL | top-1 | token match |
|---|---|---|---|---|
| llama.cpp q8 cpu | first 21 | 0.0041 [0.0025, 0.0060] | 0.95 [0.86, 1.00] | 0.80 [0.65, 0.94] |
| llama.cpp q8 cpu | new 108 | 0.0058 [0.0040, 0.0086] | 0.96 [0.93, 0.99] | 0.75 [0.69, 0.82] |
| llama.cpp q8 cpu | all 129 | 0.0055 [0.0040, 0.0078] | 0.96 [0.92, 0.99] | 0.76 [0.70, 0.82] |
| onnxruntime fp32 cpu | first 21 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | new 108 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | all 129 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
