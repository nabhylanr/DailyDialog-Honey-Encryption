# FED (microsoft/DialoGPT-large), 10-turn conversations

Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.

## Conditional (main): NLL of the follow-up tokens only

| Quality | real (n=322) | B2 (n=322) |
|---|---|---|
| **turn/interesting** | -2.508 | -2.064 (+0.444 [+0.415, +0.475]) |
| **turn/relevant** | 8.240 | 9.077 (+0.836 [+0.768, +0.913]) |
| **turn/understandable** | 1.296 | 1.558 (+0.262 [+0.227, +0.294]) |
| **dialog/coherent** | 7.707 | 8.597 (+0.890 [+0.759, +1.020]) |
| **dialog/depth** | 8.867 | 9.626 (+0.759 [+0.630, +0.894]) |
| **dialog/diverse** | 10.216 | 10.950 (+0.734 [+0.596, +0.875]) |
| **dialog/flexible** | -0.658 | -0.791 (-0.133 [-0.188, -0.079]) |
| **dialog/error recovery** | 6.724 | 8.190 (+1.466 [+1.304, +1.634]) |
| turn/engaging | -3.341 | -2.952 (+0.389 [+0.352, +0.427]) |
| turn/specific | -1.083 | -1.222 (-0.139 [-0.169, -0.112]) |
| turn/correct | 8.644 | 9.524 (+0.880 [+0.798, +0.966]) |
| turn/semantically appropriate | 1.788 | 1.925 (+0.137 [+0.104, +0.170]) |
| turn/fluent | 1.475 | 1.767 (+0.292 [+0.259, +0.326]) |
| dialog/consistent | 10.454 | 11.087 (+0.633 [+0.499, +0.767]) |
| dialog/likeable | -2.100 | -2.059 (+0.042 [-0.018, +0.103]) |
| dialog/understand | 8.171 | 9.468 (+1.297 [+1.143, +1.457]) |
| dialog/informative | -1.541 | -1.191 (+0.350 [+0.291, +0.407]) |
| dialog/inquisitive | -2.393 | -1.774 (+0.619 [+0.535, +0.706]) |

## Reference implementation: loss of the whole string, context included

With an empty positive list the score is the loss of the whole string, so a conversation the LM finds
surprising scores higher on those qualities. Reported for comparison with the original code only.

| Quality | real (n=322) | B2 (n=322) |
|---|---|---|
| **turn/interesting** | -0.281 | -0.086 (+0.196 [+0.185, +0.206]) |
| **turn/relevant** | 7.156 | 9.987 (+2.830 [+2.700, +2.957]) |
| **turn/understandable** | 0.174 | 0.054 (-0.120 [-0.124, -0.115]) |
| **dialog/coherent** | 6.956 | 10.648 (+3.693 [+3.547, +3.839]) |
| **dialog/depth** | 7.009 | 10.664 (+3.655 [+3.507, +3.809]) |
| **dialog/diverse** | 7.054 | 10.681 (+3.627 [+3.488, +3.777]) |
| **dialog/flexible** | -0.041 | -0.016 (+0.025 [+0.021, +0.028]) |
| **dialog/error recovery** | 6.884 | 10.641 (+3.757 [+3.620, +3.906]) |
| turn/engaging | -0.365 | -0.130 (+0.235 [+0.219, +0.251]) |
| turn/specific | -0.159 | -0.055 (+0.104 [+0.098, +0.110]) |
| turn/correct | 7.218 | 10.010 (+2.792 [+2.660, +2.927]) |
| turn/semantically appropriate | 0.207 | 0.072 (-0.135 [-0.142, -0.128]) |
| turn/fluent | 0.194 | 0.063 (-0.130 [-0.136, -0.125]) |
| dialog/consistent | 7.089 | 10.686 (+3.596 [+3.461, +3.748]) |
| dialog/likeable | -0.093 | -0.028 (+0.065 [+0.060, +0.071]) |
| dialog/understand | 6.965 | 10.659 (+3.694 [+3.554, +3.836]) |
| dialog/informative | -0.083 | -0.012 (+0.071 [+0.068, +0.075]) |
| dialog/inquisitive | -0.148 | -0.027 (+0.121 [+0.113, +0.129]) |

Contexts cut to fit 1024 tokens: real 0.0%, B2 1.0%
