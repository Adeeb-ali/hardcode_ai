# Validation loss

131,072 tokens from the start of each validation file. Published loss of the float model: 1.2968.

| Model | TinyStories-valid.txt | TinyStoriesV2-GPT4-valid.txt |
|---|---|---|
| float | 1.3171 | 1.3635 |
| w4 rounded | 1.4845 | 1.5247 |
| w4a8 rounded | 1.4860 | 1.5263 |
| w5a8 rounded | 1.3545 | 1.4016 |
| w4a8 QAT | 1.4207 | 1.4251 |
| integer model (QAT) | 1.4210 | 1.4254 |
