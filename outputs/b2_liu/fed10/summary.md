# FED (microsoft/DialoGPT-large), 10-turn conversations

Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.

## Conditional (main): NLL of the follow-up tokens only

| Quality | real (n=322) | B2 (n=317) |
|---|---|---|
| **turn/interesting** | -2.508 | -2.217 (+0.291 [+0.268, +0.313]) |
| **turn/relevant** | 8.240 | 8.658 (+0.417 [+0.358, +0.481]) |
| **turn/understandable** | 1.296 | 1.344 (+0.048 [+0.019, +0.079]) |
| **dialog/coherent** | 7.707 | 8.145 (+0.438 [+0.312, +0.558]) |
| **dialog/depth** | 8.867 | 9.122 (+0.255 [+0.139, +0.381]) |
| **dialog/diverse** | 10.216 | 10.414 (+0.198 [+0.077, +0.318]) |
| **dialog/flexible** | -0.658 | -0.799 (-0.141 [-0.195, -0.088]) |
| **dialog/error recovery** | 6.724 | 7.885 (+1.161 [+1.011, +1.313]) |
| turn/engaging | -3.341 | -3.085 (+0.255 [+0.226, +0.283]) |
| turn/specific | -1.083 | -1.344 (-0.261 [-0.281, -0.241]) |
| turn/correct | 8.644 | 9.172 (+0.529 [+0.458, +0.597]) |
| turn/semantically appropriate | 1.788 | 1.707 (-0.080 [-0.107, -0.053]) |
| turn/fluent | 1.475 | 1.549 (+0.074 [+0.048, +0.102]) |
| dialog/consistent | 10.454 | 10.646 (+0.192 [+0.079, +0.307]) |
| dialog/likeable | -2.100 | -1.920 (+0.180 [+0.117, +0.241]) |
| dialog/understand | 8.171 | 9.146 (+0.975 [+0.828, +1.118]) |
| dialog/informative | -1.541 | -1.126 (+0.415 [+0.355, +0.475]) |
| dialog/inquisitive | -2.393 | -1.769 (+0.624 [+0.537, +0.712]) |

## Reference implementation: loss of the whole string, context included

With an empty positive list the score is the loss of the whole string, so a conversation the LM finds
surprising scores higher on those qualities. Reported for comparison with the original code only.

| Quality | real (n=322) | B2 (n=317) |
|---|---|---|
| **turn/interesting** | -0.281 | -0.140 (+0.141 [+0.130, +0.152]) |
| **turn/relevant** | 7.156 | 8.819 (+1.663 [+1.543, +1.781]) |
| **turn/understandable** | 0.174 | 0.089 (-0.084 [-0.088, -0.080]) |
| **dialog/coherent** | 6.956 | 9.405 (+2.450 [+2.335, +2.571]) |
| **dialog/depth** | 7.009 | 9.433 (+2.424 [+2.310, +2.548]) |
| **dialog/diverse** | 7.054 | 9.463 (+2.409 [+2.288, +2.537]) |
| **dialog/flexible** | -0.041 | -0.032 (+0.009 [+0.005, +0.013]) |
| **dialog/error recovery** | 6.884 | 9.394 (+2.510 [+2.393, +2.635]) |
| turn/engaging | -0.365 | -0.195 (+0.170 [+0.154, +0.185]) |
| turn/specific | -0.159 | -0.099 (+0.060 [+0.054, +0.065]) |
| turn/correct | 7.218 | 8.863 (+1.645 [+1.530, +1.764]) |
| turn/semantically appropriate | 0.207 | 0.110 (-0.098 [-0.104, -0.091]) |
| turn/fluent | 0.194 | 0.103 (-0.091 [-0.096, -0.085]) |
| dialog/consistent | 7.089 | 9.478 (+2.388 [+2.265, +2.517]) |
| dialog/likeable | -0.093 | -0.047 (+0.046 [+0.041, +0.052]) |
| dialog/understand | 6.965 | 9.429 (+2.465 [+2.343, +2.602]) |
| dialog/informative | -0.083 | -0.026 (+0.057 [+0.054, +0.061]) |
| dialog/inquisitive | -0.148 | -0.055 (+0.093 [+0.085, +0.101]) |

Contexts cut to fit 1024 tokens: real 0.0%, B2 0.0%
