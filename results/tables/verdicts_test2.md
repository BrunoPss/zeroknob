| encoder   | question   | method   | axes passed                              | answer   | axes passed, word CI             | answer, word CI   |
|:----------|:-----------|:---------|:-----------------------------------------|:---------|:---------------------------------|:------------------|
| laion     | RQ1        | G0       | brightness, attack, duration, distortion | yes      | attack                           | no                |
| laion     | RQ1        | G1       | brightness, attack, distortion           | yes      | attack                           | no                |
| laion     | RQ1        | G3       | brightness, attack, duration, distortion | yes      | attack                           | no                |
| laion     | RQ2        | G1 vs G0 | -                                        | no       | -                                | no                |
| laion     | RQ2        | G3 vs G0 | brightness, attack, distortion           | yes      | -                                | no                |
| msclap    | RQ1        | G0       | brightness, attack, duration, distortion | yes      | brightness, duration             | no                |
| msclap    | RQ1        | G1       | brightness, duration, distortion         | yes      | brightness, duration, distortion | yes               |
| msclap    | RQ1        | G3       | brightness, attack, duration, distortion | yes      | brightness, duration, distortion | yes               |
| msclap    | RQ2        | G1 vs G0 | duration, distortion                     | no       | distortion                       | no                |
| msclap    | RQ2        | G3 vs G0 | brightness                               | no       | -                                | no                |

The same rules on the TEST2 (replication) minimal pairs. RQ1: yes if the CI lower bound is above 0.50 on at least 3 of 4 axes. RQ2: yes if the CI of the gain over G0 is above 0 on at least 3 of 4 axes. "answer" is the pre-set verdict (pair bootstrap); "answer, word CI" applies the same rule with the CI that resamples descriptor words, a robustness check.
