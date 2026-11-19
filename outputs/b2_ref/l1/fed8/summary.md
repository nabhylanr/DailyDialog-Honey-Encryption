# FED (microsoft/DialoGPT-large), 8-turn conversations

Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.

## Conditional (main): NLL of the follow-up tokens only

| Quality | real (n=478) | B2 (n=478) |
|---|---|---|
| **turn/interesting** | -2.517 | -2.075 (+0.443 [+0.418, +0.468]) |
| **turn/relevant** | 8.254 | 9.030 (+0.775 [+0.716, +0.839]) |
| **turn/understandable** | 1.214 | 1.464 (+0.251 [+0.221, +0.281]) |
| **dialog/coherent** | 7.602 | 8.439 (+0.838 [+0.734, +0.939]) |
| **dialog/depth** | 8.706 | 9.487 (+0.781 [+0.680, +0.885]) |
| **dialog/diverse** | 10.035 | 10.846 (+0.810 [+0.699, +0.920]) |
| **dialog/flexible** | -0.612 | -0.781 (-0.168 [-0.212, -0.127]) |
| **dialog/error recovery** | 6.484 | 8.041 (+1.557 [+1.432, +1.684]) |
| turn/engaging | -3.372 | -2.971 (+0.401 [+0.372, +0.431]) |
| turn/specific | -1.119 | -1.238 (-0.119 [-0.143, -0.094]) |
| turn/correct | 8.662 | 9.473 (+0.810 [+0.738, +0.882]) |
| turn/semantically appropriate | 1.720 | 1.888 (+0.168 [+0.140, +0.199]) |
| turn/fluent | 1.408 | 1.664 (+0.257 [+0.226, +0.286]) |
| dialog/consistent | 10.235 | 10.951 (+0.716 [+0.615, +0.815]) |
| dialog/likeable | -2.280 | -2.014 (+0.266 [+0.215, +0.320]) |
| dialog/understand | 7.947 | 9.353 (+1.406 [+1.299, +1.516]) |
| dialog/informative | -1.510 | -1.172 (+0.338 [+0.290, +0.387]) |
| dialog/inquisitive | -2.624 | -1.793 (+0.831 [+0.770, +0.892]) |

## Reference implementation: loss of the whole string, context included

With an empty positive list the score is the loss of the whole string, so a conversation the LM finds
surprising scores higher on those qualities. Reported for comparison with the original code only.

| Quality | real (n=478) | B2 (n=478) |
|---|---|---|
| **turn/interesting** | -0.315 | -0.098 (+0.218 [+0.207, +0.228]) |
| **turn/relevant** | 7.202 | 9.770 (+2.569 [+2.449, +2.688]) |
| **turn/understandable** | 0.191 | 0.059 (-0.132 [-0.136, -0.128]) |
| **dialog/coherent** | 6.945 | 10.306 (+3.361 [+3.244, +3.485]) |
| **dialog/depth** | 7.007 | 10.326 (+3.318 [+3.201, +3.441]) |
| **dialog/diverse** | 7.061 | 10.347 (+3.286 [+3.164, +3.406]) |
| **dialog/flexible** | -0.045 | -0.021 (+0.024 [+0.021, +0.027]) |
| **dialog/error recovery** | 6.850 | 10.296 (+3.446 [+3.325, +3.569]) |
| turn/engaging | -0.411 | -0.147 (+0.264 [+0.248, +0.280]) |
| turn/specific | -0.181 | -0.063 (+0.118 [+0.112, +0.123]) |
| turn/correct | 7.271 | 9.796 (+2.525 [+2.410, +2.654]) |
| turn/semantically appropriate | 0.230 | 0.081 (-0.149 [-0.155, -0.142]) |
| turn/fluent | 0.214 | 0.069 (-0.144 [-0.149, -0.139]) |
| dialog/consistent | 7.101 | 10.353 (+3.252 [+3.134, +3.375]) |
| dialog/likeable | -0.124 | -0.034 (+0.090 [+0.085, +0.096]) |
| dialog/understand | 6.950 | 10.319 (+3.368 [+3.257, +3.488]) |
| dialog/informative | -0.098 | -0.016 (+0.082 [+0.079, +0.085]) |
| dialog/inquisitive | -0.192 | -0.036 (+0.156 [+0.149, +0.163]) |

Contexts cut to fit 1024 tokens: real 0.0%, B2 0.3%
