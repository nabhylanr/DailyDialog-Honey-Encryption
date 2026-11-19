# FED (microsoft/DialoGPT-large), 10-turn conversations

Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.

## Conditional (main): NLL of the follow-up tokens only

| Quality | real (n=322) | B2 (n=322) |
|---|---|---|
| **turn/interesting** | -2.508 | -2.103 (+0.405 [+0.380, +0.431]) |
| **turn/relevant** | 8.240 | 9.080 (+0.839 [+0.773, +0.909]) |
| **turn/understandable** | 1.296 | 1.574 (+0.278 [+0.245, +0.312]) |
| **dialog/coherent** | 7.707 | 8.560 (+0.853 [+0.714, +0.980]) |
| **dialog/depth** | 8.867 | 9.580 (+0.713 [+0.587, +0.851]) |
| **dialog/diverse** | 10.216 | 10.906 (+0.690 [+0.558, +0.819]) |
| **dialog/flexible** | -0.658 | -0.775 (-0.117 [-0.172, -0.063]) |
| **dialog/error recovery** | 6.724 | 8.142 (+1.418 [+1.253, +1.585]) |
| turn/engaging | -3.341 | -2.977 (+0.364 [+0.328, +0.400]) |
| turn/specific | -1.083 | -1.223 (-0.140 [-0.170, -0.113]) |
| turn/correct | 8.644 | 9.520 (+0.877 [+0.801, +0.958]) |
| turn/semantically appropriate | 1.788 | 1.942 (+0.154 [+0.120, +0.190]) |
| turn/fluent | 1.475 | 1.784 (+0.310 [+0.277, +0.343]) |
| dialog/consistent | 10.454 | 11.020 (+0.566 [+0.435, +0.691]) |
| dialog/likeable | -2.100 | -2.052 (+0.048 [-0.014, +0.108]) |
| dialog/understand | 8.171 | 9.444 (+1.273 [+1.120, +1.422]) |
| dialog/informative | -1.541 | -1.203 (+0.338 [+0.276, +0.398]) |
| dialog/inquisitive | -2.393 | -1.755 (+0.638 [+0.550, +0.724]) |

## Reference implementation: loss of the whole string, context included

With an empty positive list the score is the loss of the whole string, so a conversation the LM finds
surprising scores higher on those qualities. Reported for comparison with the original code only.

| Quality | real (n=322) | B2 (n=322) |
|---|---|---|
| **turn/interesting** | -0.281 | -0.086 (+0.195 [+0.183, +0.207]) |
| **turn/relevant** | 7.156 | 9.945 (+2.789 [+2.653, +2.931]) |
| **turn/understandable** | 0.174 | 0.053 (-0.120 [-0.125, -0.116]) |
| **dialog/coherent** | 6.956 | 10.535 (+3.579 [+3.446, +3.710]) |
| **dialog/depth** | 7.009 | 10.550 (+3.541 [+3.411, +3.675]) |
| **dialog/diverse** | 7.054 | 10.566 (+3.512 [+3.379, +3.643]) |
| **dialog/flexible** | -0.041 | -0.015 (+0.026 [+0.023, +0.029]) |
| **dialog/error recovery** | 6.884 | 10.528 (+3.643 [+3.505, +3.776]) |
| turn/engaging | -0.365 | -0.129 (+0.236 [+0.219, +0.252]) |
| turn/specific | -0.159 | -0.055 (+0.104 [+0.098, +0.111]) |
| turn/correct | 7.218 | 9.968 (+2.750 [+2.610, +2.882]) |
| turn/semantically appropriate | 0.207 | 0.072 (-0.136 [-0.143, -0.129]) |
| turn/fluent | 0.194 | 0.063 (-0.131 [-0.136, -0.126]) |
| dialog/consistent | 7.089 | 10.571 (+3.481 [+3.354, +3.605]) |
| dialog/likeable | -0.093 | -0.026 (+0.066 [+0.061, +0.072]) |
| dialog/understand | 6.965 | 10.545 (+3.581 [+3.449, +3.710]) |
| dialog/informative | -0.083 | -0.012 (+0.072 [+0.068, +0.075]) |
| dialog/inquisitive | -0.148 | -0.026 (+0.122 [+0.115, +0.130]) |

Contexts cut to fit 1024 tokens: real 0.0%, B2 1.6%
