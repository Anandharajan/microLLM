Tokens/s while answering is one run: all tokens of the answers about the list, divided by
their total generation time.

| | Setup | Minutes to read the list | Tokens/s while answering | Tokens/s, by timing round | Peak GPU memory, MiB | Layers on the GPU | Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | llama.cpp defaults, f16 cache | 11.1 | 0.51 | not timed | 2299 | None | 0.4 of 5 |
| C | llama.cpp, 128 MiB margin, q8_0 cache | 11.8 | 2.23 | not timed | 3295 | None | 0.6 of 5 |
| D | microLLM's choice, q8_0 cache | 11.7 | 2.49 | not timed | 3667 | None | 0.6 of 5 |

### sky

> In two or three sentences, explain why the sky is blue.

Prompt: 25 tokens, written for this test.

**A, C, D**

~~~
The sky appears blue because molecules in the Earth's atmosphere scatter shorter wavelengths of light, like blue, more efficiently than longer wavelengths, such as red. This scattering, called Rayleigh scattering, causes blue light to spread throughout the sky. As a result, when we look up, we see the blue color of the sky.
~~~

### change

> A pen costs 12 rupees. Meena buys 7 pens and pays with a 100 rupee note. How much change does she get? Answer in one sentence.

Prompt: 51 tokens, written for this test.
Expected: 16.

**A, C, D**, score 0

~~~
Meena gets 64 rupees as change.
~~~

### early

> In which bay is item 7818? Answer with the bay only.

Prompt: 31,611 tokens, generated list, answer near the start.
Expected: X125.

**A**, score 0

~~~
V129
~~~

**C, D**, score 0

~~~
V144
~~~

### middle

> In which bay is item 7474? Answer with the bay only.

Prompt: 31,611 tokens, generated list, answer in the middle.
Expected: Z126.

**A, C, D**, score 0

~~~
V130
~~~

### late

> In which bay is item 8279? Answer with the bay only.

Prompt: 31,611 tokens, generated list, answer near the end.
Expected: Y198.

**A, C, D**, score 0

~~~
V198
~~~

### five

> Which items are in bays Y128, A119, B122, F176, W145? Answer with one line per bay: the bay, a colon and the item number.

Prompt: 31,642 tokens, generated list, five answers spread over it.
Expected: 6975, 9923, 1657, 4736, 9344.

**A**, score 0.4

~~~
Y128: 6975  
A119: 9921  
B122: 5152  
F176: 2032  
W145: 9344
~~~

**C, D**, score 0.6

~~~
Y128: 6975  
A119: 9923  
B122: 5152  
F176: 2032  
W145: 9344
~~~
