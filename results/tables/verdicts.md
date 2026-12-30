| encoder   | question   | method   | axes passed                              | answer   | axes passed, word CI                     | answer, word CI   |
|:----------|:-----------|:---------|:-----------------------------------------|:---------|:-----------------------------------------|:------------------|
| laion     | RQ1        | G0       | brightness, attack, distortion           | yes      | brightness, attack, distortion           | yes               |
| laion     | RQ1        | G1       | brightness, attack, duration, distortion | yes      | brightness, attack, distortion           | yes               |
| laion     | RQ1        | G3       | brightness, attack, duration, distortion | yes      | attack, duration, distortion             | yes               |
| laion     | RQ2        | G1 vs G0 | -                                        | no       | -                                        | no                |
| laion     | RQ2        | G3 vs G0 | attack, duration                         | no       | -                                        | no                |
| msclap    | RQ1        | G0       | brightness, attack, duration, distortion | yes      | brightness, attack, duration             | yes               |
| msclap    | RQ1        | G1       | brightness, attack, duration, distortion | yes      | brightness, attack, duration, distortion | yes               |
| msclap    | RQ1        | G3       | brightness, attack, duration, distortion | yes      | brightness, attack, duration             | yes               |
| msclap    | RQ2        | G1 vs G0 | brightness, duration                     | no       | -                                        | no                |
| msclap    | RQ2        | G3 vs G0 | brightness, duration                     | no       | -                                        | no                |

RQ1: yes if the CI lower bound is above 0.50 on at least 3 of 4 axes. RQ2: yes if the CI of the gain over G0 is above 0 on at least 3 of 4 axes. "answer" is the pre-set verdict (pair bootstrap); "answer, word CI" applies the same rule with the CI that resamples descriptor words, a robustness check.
