# FED (microsoft/DialoGPT-large), 8-turn conversations

Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.

## Conditional (main): NLL of the follow-up tokens only

| Quality | real (n=478) | B2 (n=474) |
|---|---|---|
| **turn/interesting** | -2.517 | -2.255 (+0.263 [+0.243, +0.282]) |
| **turn/relevant** | 8.254 | 8.544 (+0.290 [+0.244, +0.340]) |
| **turn/understandable** | 1.214 | 1.203 (-0.011 [-0.034, +0.012]) |
| **dialog/coherent** | 7.602 | 7.903 (+0.301 [+0.207, +0.389]) |
| **dialog/depth** | 8.706 | 8.976 (+0.270 [+0.179, +0.364]) |
| **dialog/diverse** | 10.035 | 10.236 (+0.201 [+0.101, +0.297]) |
| **dialog/flexible** | -0.612 | -0.902 (-0.290 [-0.331, -0.247]) |
| **dialog/error recovery** | 6.484 | 7.459 (+0.975 [+0.853, +1.098]) |
| turn/engaging | -3.372 | -3.145 (+0.227 [+0.203, +0.250]) |
| turn/specific | -1.119 | -1.324 (-0.205 [-0.222, -0.187]) |
| turn/correct | 8.662 | 9.017 (+0.355 [+0.297, +0.409]) |
| turn/semantically appropriate | 1.720 | 1.643 (-0.076 [-0.099, -0.054]) |
| turn/fluent | 1.408 | 1.421 (+0.013 [-0.009, +0.035]) |
| dialog/consistent | 10.235 | 10.461 (+0.226 [+0.132, +0.317]) |
| dialog/likeable | -2.280 | -1.987 (+0.293 [+0.247, +0.339]) |
| dialog/understand | 7.947 | 8.709 (+0.762 [+0.645, +0.874]) |
| dialog/informative | -1.510 | -1.297 (+0.213 [+0.163, +0.262]) |
| dialog/inquisitive | -2.624 | -2.034 (+0.590 [+0.531, +0.647]) |

## Reference implementation: loss of the whole string, context included

With an empty positive list the score is the loss of the whole string, so a conversation the LM finds
surprising scores higher on those qualities. Reported for comparison with the original code only.

| Quality | real (n=478) | B2 (n=474) |
|---|---|---|
| **turn/interesting** | -0.315 | -0.159 (+0.156 [+0.147, +0.165]) |
| **turn/relevant** | 7.202 | 8.575 (+1.373 [+1.271, +1.474]) |
| **turn/understandable** | 0.191 | 0.098 (-0.093 [-0.097, -0.089]) |
| **dialog/coherent** | 6.945 | 9.073 (+2.128 [+2.024, +2.226]) |
| **dialog/depth** | 7.007 | 9.110 (+2.102 [+1.997, +2.209]) |
| **dialog/diverse** | 7.061 | 9.144 (+2.083 [+1.983, +2.189]) |
| **dialog/flexible** | -0.045 | -0.045 (+0.000 [-0.003, +0.003]) |
| **dialog/error recovery** | 6.850 | 9.050 (+2.200 [+2.099, +2.306]) |
| turn/engaging | -0.411 | -0.222 (+0.189 [+0.176, +0.203]) |
| turn/specific | -0.181 | -0.112 (+0.069 [+0.063, +0.074]) |
| turn/correct | 7.271 | 8.622 (+1.351 [+1.248, +1.453]) |
| turn/semantically appropriate | 0.230 | 0.122 (-0.108 [-0.113, -0.102]) |
| turn/fluent | 0.214 | 0.113 (-0.100 [-0.105, -0.096]) |
| dialog/consistent | 7.101 | 9.161 (+2.060 [+1.958, +2.163]) |
| dialog/likeable | -0.124 | -0.062 (+0.063 [+0.057, +0.068]) |
| dialog/understand | 6.950 | 9.092 (+2.142 [+2.030, +2.252]) |
| dialog/informative | -0.098 | -0.041 (+0.057 [+0.054, +0.061]) |
| dialog/inquisitive | -0.192 | -0.079 (+0.113 [+0.105, +0.120]) |

Contexts cut to fit 1024 tokens: real 0.0%, B2 0.0%
