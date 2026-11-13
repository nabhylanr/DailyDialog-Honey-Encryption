# FED (microsoft/DialoGPT-large), 8-turn conversations

Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.

## Conditional (main): NLL of the follow-up tokens only

| Quality | real (n=478) | B2 (n=478) |
|---|---|---|
| **turn/interesting** | -2.517 | -2.062 (+0.455 [+0.431, +0.481]) |
| **turn/relevant** | 8.254 | 8.946 (+0.692 [+0.633, +0.749]) |
| **turn/understandable** | 1.214 | 1.469 (+0.256 [+0.226, +0.285]) |
| **dialog/coherent** | 7.602 | 8.370 (+0.768 [+0.671, +0.867]) |
| **dialog/depth** | 8.706 | 9.397 (+0.691 [+0.582, +0.795]) |
| **dialog/diverse** | 10.035 | 10.757 (+0.722 [+0.611, +0.837]) |
| **dialog/flexible** | -0.612 | -0.785 (-0.173 [-0.217, -0.130]) |
| **dialog/error recovery** | 6.484 | 7.945 (+1.461 [+1.339, +1.582]) |
| turn/engaging | -3.372 | -2.963 (+0.409 [+0.375, +0.442]) |
| turn/specific | -1.119 | -1.227 (-0.108 [-0.132, -0.082]) |
| turn/correct | 8.662 | 9.377 (+0.715 [+0.644, +0.787]) |
| turn/semantically appropriate | 1.720 | 1.880 (+0.160 [+0.132, +0.187]) |
| turn/fluent | 1.408 | 1.673 (+0.266 [+0.237, +0.293]) |
| dialog/consistent | 10.235 | 10.881 (+0.646 [+0.543, +0.747]) |
| dialog/likeable | -2.280 | -2.025 (+0.255 [+0.206, +0.303]) |
| dialog/understand | 7.947 | 9.238 (+1.291 [+1.180, +1.413]) |
| dialog/informative | -1.510 | -1.195 (+0.315 [+0.270, +0.359]) |
| dialog/inquisitive | -2.624 | -1.832 (+0.792 [+0.736, +0.849]) |

## Reference implementation: loss of the whole string, context included

With an empty positive list the score is the loss of the whole string, so a conversation the LM finds
surprising scores higher on those qualities. Reported for comparison with the original code only.

| Quality | real (n=478) | B2 (n=478) |
|---|---|---|
| **turn/interesting** | -0.315 | -0.102 (+0.213 [+0.202, +0.224]) |
| **turn/relevant** | 7.202 | 9.839 (+2.638 [+2.515, +2.762]) |
| **turn/understandable** | 0.191 | 0.061 (-0.130 [-0.134, -0.126]) |
| **dialog/coherent** | 6.945 | 10.342 (+3.397 [+3.278, +3.516]) |
| **dialog/depth** | 7.007 | 10.362 (+3.355 [+3.227, +3.480]) |
| **dialog/diverse** | 7.061 | 10.385 (+3.324 [+3.198, +3.451]) |
| **dialog/flexible** | -0.045 | -0.022 (+0.023 [+0.020, +0.025]) |
| **dialog/error recovery** | 6.850 | 10.331 (+3.481 [+3.359, +3.605]) |
| turn/engaging | -0.411 | -0.156 (+0.255 [+0.239, +0.270]) |
| turn/specific | -0.181 | -0.066 (+0.116 [+0.110, +0.121]) |
| turn/correct | 7.271 | 9.866 (+2.595 [+2.473, +2.720]) |
| turn/semantically appropriate | 0.230 | 0.085 (-0.145 [-0.152, -0.138]) |
| turn/fluent | 0.214 | 0.072 (-0.142 [-0.147, -0.137]) |
| dialog/consistent | 7.101 | 10.391 (+3.290 [+3.167, +3.418]) |
| dialog/likeable | -0.124 | -0.036 (+0.088 [+0.083, +0.094]) |
| dialog/understand | 6.950 | 10.354 (+3.404 [+3.282, +3.529]) |
| dialog/informative | -0.098 | -0.016 (+0.081 [+0.079, +0.084]) |
| dialog/inquisitive | -0.192 | -0.038 (+0.154 [+0.147, +0.161]) |

Contexts cut to fit 1024 tokens: real 0.0%, B2 0.3%
