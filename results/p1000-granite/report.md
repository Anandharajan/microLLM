## Every setting

| File | KV | Experts in RAM | GPU layers | Tokens/s | Range | Prompt t/s | Peak MiB | Estimated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| granite-4.0-h-tiny-Q4_K_M | f16 | 5 | 41 | 24.5 | 24.4 to 24.7 | 350 | 3923 | 3828 |
| granite-4.0-h-tiny-Q4_K_M | f16 | 6 | 41 | 23.8 | 23.6 to 24.0 | 349 | 3837 | 3747 |
| granite-4.0-h-tiny-Q4_K_M | f16 | 7 | 41 | 23.8 | 23.6 to 24.1 | 345 | 3761 | 3666 |
| granite-4.0-h-tiny-Q4_K_M | f16 | 23 | 41 | 18.7 | 18.2 to 19.6 | 290 | 2391 | 2296 |
| granite-4.0-h-tiny-Q4_K_M | f16 | 40 | 41 | 15.2 | 14.5 to 15.6 | 252 | 935 | 807 |
| granite-4.0-h-tiny-Q4_K_M | q8_0 | 5 | 41 | 24.5 | 24.4 to 24.8 | 350 | 3911 | 3815 |
| granite-4.0-h-tiny-Q4_K_M | q8_0 | 6 | 41 | 24.2 | 24.1 to 24.3 | 346 | 3825 | 3734 |
| granite-4.0-h-tiny-Q4_K_M | q8_0 | 7 | 41 | 23.4 | 23.1 to 23.8 | 341 | 3749 | 3653 |
| granite-4.0-h-tiny-Q4_K_M | q8_0 | 23 | 41 | 18.9 | 18.4 to 19.2 | 283 | 2379 | 2283 |
| granite-4.0-h-tiny-Q4_K_M | q8_0 | 40 | 41 | 15.1 | 14.3 to 15.7 | 251 | 923 | 794 |
| granite-4.0-h-tiny-Q4_K_M | q4_0 | 5 | 41 | 24.7 | 24.6 to 24.8 | 346 | 3903 | 3808 |
| granite-4.0-h-tiny-Q4_K_M | q4_0 | 6 | 41 | 24.4 | 24.2 to 24.6 | 343 | 3817 | 3727 |
| granite-4.0-h-tiny-Q4_K_M | q4_0 | 7 | 41 | 24.1 | 24.1 to 24.2 | 342 | 3741 | 3646 |
| granite-4.0-h-tiny-Q4_K_M | q4_0 | 23 | 41 | 17.9 | 16.7 to 19.0 | 284 | 2371 | 2275 |
| granite-4.0-h-tiny-Q4_K_M | q4_0 | 40 | 41 | 15.4 | 14.5 to 16.0 | 250 | 915 | 787 |

## Choices

| Margin MiB | Loss limit | Choice | File | KV | Experts in RAM | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| 200 | none | oracle | granite-4.0-h-tiny-Q4_K_M | q4_0 | 5 | 24.7 |
| 200 | none | planner | granite-4.0-h-tiny-Q4_K_M | q4_0 | 6 | 24.4 |
| 200 | none | weights 1st | granite-4.0-h-tiny-Q4_K_M | f16 | 6 | 23.8 |
| 200 | none | placement | granite-4.0-h-tiny-Q4_K_M | f16 | 6 | 23.8 |
| 100 | none | oracle | granite-4.0-h-tiny-Q4_K_M | q4_0 | 5 | 24.7 |
| 100 | none | planner | granite-4.0-h-tiny-Q4_K_M | q4_0 | 5 | 24.7 |
| 100 | none | weights 1st | granite-4.0-h-tiny-Q4_K_M | f16 | 5 | 24.5 |
| 100 | none | placement | granite-4.0-h-tiny-Q4_K_M | f16 | 5 | 24.5 |

## Blind speed error

| File | Settings | Median | Worst |
| --- | --- | --- | --- |
| granite-4.0-h-tiny-Q4_K_M | 15 | 68% | 80% |

Memory estimate minus measured peak, MiB: {'min': -128.870849609375, 'max': -89.886474609375}. Wrongly judged to fit: 0. Wrongly judged not to fit: 3.

## Other ways to run it

| Setup | Tokens/s | Range | Peak MiB |
| --- | --- | --- | --- |
| planner-pick | 23.8 | 23.5 to 23.9 | 3715 |
| auto-fit | 19.5 | 19.3 to 19.7 | 2373 |
| auto-fit-margin128 | 21.9 | 21.8 to 22.0 | 3287 |
