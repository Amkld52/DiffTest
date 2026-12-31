# Sample size check: EleutherAI/pythia-410m

Reference: hf fp32 cpu. 16 new tokens. Square brackets: 95% bootstrap confidence interval over prompts.

| config | prompts | mean KL | top-1 | token match |
|---|---|---|---|---|
| llama.cpp q8 cpu | first 21 | 0.0017 [0.0013, 0.0022] | 1.00 [1.00, 1.00] | 0.90 [0.79, 0.98] |
| llama.cpp q8 cpu | new 108 | 0.0016 [0.0014, 0.0019] | 0.99 [0.97, 1.00] | 0.83 [0.77, 0.88] |
| llama.cpp q8 cpu | all 129 | 0.0016 [0.0014, 0.0019] | 0.99 [0.98, 1.00] | 0.84 [0.79, 0.89] |
| onnxruntime fp32 cpu | first 21 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | new 108 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| onnxruntime fp32 cpu | all 129 | 0.0000 [0.0000, 0.0000] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
