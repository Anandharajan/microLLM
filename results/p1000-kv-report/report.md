| Model | Context | f16 | q8_0 | q4_0 | Loss q8_0 / q4_0 | Joint choice |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen_Qwen3-4B-Q4_K_M | 4096 | 14.2 (14.2 to 14.2) | 12.7 (12.7 to 12.7) | 12.7 (12.7 to 12.7) | 0.0009 / 0.0339 | no clear difference (+0%) |
| Qwen_Qwen3-4B-Q4_K_M | 16384 | 2.3 (1.9 to 2.5) | 7.1 (7.1 to 7.1) | 7.4 (7.4 to 7.4) | 0.0009 / 0.0292 | helps (+201%) |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | 0.7 (0.7 to 0.7) | 2.4 (2.4 to 2.5) | 4.4 (4.3 to 4.4) | 0.0009 / 0.0292 | helps (+227%) |
| Qwen_Qwen3-8B-Q4_K_M | 8192 | 2.5 (2.5 to 2.5) | 4.0 (3.9 to 4.0) | 4.6 (4.6 to 4.6) | 0.0008 / 0.0280 | helps (+59%) |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | 1.2 (1.1 to 1.2) | 2.6 (2.6 to 2.6) | 3.4 (3.4 to 3.4) | 0.0008 / 0.0219 | helps (+112%) |

| Model | Context | Server setting | Tokens per second |
| --- | --- | --- | --- |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | joint | 2.3 (2.3 to 2.3) |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | f16 only | 0.7 (0.7 to 0.7) |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | auto-fit f16 | 0.6 (0.6 to 0.6) |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | auto-fit q8_0 | 2.1 (2.0 to 2.1) |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | joint | 2.5 (2.5 to 2.5) |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | f16 only | 1.2 (1.0 to 1.2) |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | auto-fit f16 | 1.0 (1.0 to 1.0) |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | auto-fit q8_0 | 2.3 (2.3 to 2.3) |

| Model | Context | Verdict | First run | Rounds differ by at most | Final |
| --- | --- | --- | --- | --- | --- |
| Qwen_Qwen3-4B-Q4_K_M | 4096 | no clear difference | no clear difference | 0% | no clear difference |
| Qwen_Qwen3-4B-Q4_K_M | 16384 | helps | helps | 11% | helps |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | helps | not repeated | 9% | helps |
| Qwen_Qwen3-8B-Q4_K_M | 8192 | helps | not repeated | 2% | helps |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | helps | not repeated | 8% | helps |

Rule 5, choosing the KV precision helps at long context: True

| Model | Context | Joint against f16 only | Joint against automatic fit, q8_0 |
| --- | --- | --- | --- |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | helps (+229%) | helps (+12%) |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | helps (+117%) | helps (+10%) |

Planner worth using over automatic fit with q8_0: True

| Model | Context | Median speed error | Worst |
| --- | --- | --- | --- |
| Qwen_Qwen3-4B-Q4_K_M | 4096 | 7% | 9% |
| Qwen_Qwen3-4B-Q4_K_M | 16384 | 26% | 136% |
| Qwen_Qwen3-4B-Q4_K_M | 32768 | 36% | 236% |
| Qwen_Qwen3-8B-Q4_K_M | 8192 | 34% | 38% |
| Qwen_Qwen3-8B-Q4_K_M | 16384 | 36% | 45% |
