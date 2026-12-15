# Token Usage and Cost Analysis

Run scope: **500** scored requests in `dataset/marketing_requests.csv` (including one-time multimodal creative indexing in `code/src/creative_indexer.py`).

## Per-Model Breakdown

| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Google Gemini (`google-genai`) | `gemini-2.5-flash` | 147 | 428,565 | 76,256 | 504,821 | $0.3192 |
| Google Gemini (`google-genai`) | `gemini-3.1-flash-lite` | 496 | 2,635,336 | 196,824 | 2,832,160 | $0.3423 |
| Google Gemini (`google-genai`) | `gemini-3.5-flash` | 17 | 88,979 | 5,414 | 94,393 | $0.0402 |
| Google Gemini (`google-genai`) | `gemini-3.5-flash-lite` | 199 | 1,202,663 | 95,218 | 1,297,881 | $0.1584 |
| Google Gemini (`google-genai`) | `gemini-3.7-flash` | 10 | 65,406 | 3,625 | 69,031 | $0.0287 |
| Google Gemini (`google-genai`) | `gemini-3.8-flash` | 3 | 20,838 | 440 | 21,278 | $0.0074 |
| Google Gemini (`google-genai`) | `gemini-4-hydrogen` | 12 | 98,481 | 7,272 | 105,753 | $0.0477 |
| OpenRouter | `meta/muse-ember-1.1:free` | 63 | 355,877 | 70,899 | 426,776 | $0.0000 |
| OpenRouter | `nvidia/nemotron-3-ultra-550b-a55b:free` | 6 | 34,974 | 476 | 35,450 | $0.0000 |
| Groq | `openai/gpt-oss-120b` | 21 | 102,318 | 6,924 | 109,242 | $0.0000 |
| Groq | `openai/gpt-oss-20b` | 46 | 171,620 | 12,344 | 183,964 | $0.0000 |
| Groq | `qwen/qwen3.8-27b` | 52 | 229,665 | 31,240 | 260,905 | $0.0000 |
| **Total** | **All Models** | **1,072** | **5,434,722** | **506,932** | **5,941,654** | **$0.9438** |

## Per-Request Averages

- **Scored Requests:** 500
- **Total Tokens:** 5,941,654
- **Average Tokens per Request:** 11,883.3
- **Estimated Total Cost:** $0.9438
- **Estimated Cost per Request:** $0.001888

## Pricing Basis

- `gemini-2.5-flash-lite`: $0.10 / 1M input tokens, $0.40 / 1M output tokens
- `gemini-2.5-flash`: $0.30 / 1M input tokens, $2.50 / 1M output tokens
