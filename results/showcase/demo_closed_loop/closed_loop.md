# Closed-loop demo

Split `test_id`, 5 scenarios. Regret is (f* - best true value) / span; lower is better.
Measurements from round 1 count only if the protocol and the recovery both strict-pass.

| Scenario | Policy | design r1 reward / strict | protocol reward / strict | recovery reward / strict | QC | regret start -> r1 -> r2 |
|---|---|---|---|---|---|---|
| 0 | oracle | 1.000 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.275 -> 0.000 -> 0.000 |
| 0 | teacher | 0.970 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.275 -> 0.000 -> 0.000 |
| 0 | heuristic | 0.742 / 1 | 1.000 / 1 | 0.400 / 0 | recovery failed: plate rejected by QC | 0.275 -> 0.275 -> 0.000 |
| 1 | oracle | 1.000 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.829 -> 0.000 -> 0.000 |
| 1 | teacher | 0.908 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.829 -> 0.013 -> 0.000 |
| 1 | heuristic | 0.044 / 0 | 0.999 / 1 | 0.120 / 0 | recovery failed: plate rejected by QC | 0.829 -> 0.829 -> 0.746 |
| 2 | oracle | 1.000 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.526 -> 0.000 -> 0.000 |
| 2 | teacher | 0.983 / 1 | 0.999 / 1 | 0.700 / 0 | recovery failed: plate rejected by QC | 0.526 -> 0.526 -> 0.000 |
| 2 | heuristic | 0.693 / 0 | 0.999 / 1 | 0.120 / 0 | recovery failed: plate rejected by QC | 0.526 -> 0.526 -> 0.098 |
| 3 | oracle | 1.000 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.501 -> 0.000 -> 0.000 |
| 3 | teacher | 0.842 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.501 -> 0.005 -> 0.000 |
| 3 | heuristic | 0.512 / 0 | 0.999 / 1 | 0.804 / 0 | recovery failed: plate rejected by QC | 0.501 -> 0.501 -> 0.059 |
| 4 | oracle | 1.000 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.488 -> 0.000 -> 0.000 |
| 4 | teacher | 0.919 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.488 -> 0.000 -> 0.000 |
| 4 | heuristic | 0.793 / 1 | 1.000 / 1 | 0.000 / 0 | recovery failed: plate rejected by QC | 0.488 -> 0.488 -> 0.047 |

| Policy | mean final regret | accepted rounds | protocol strict | recovery strict | design r1 strict |
|---|---|---|---|---|---|
| oracle | 0.000 | 5/5 | 5/5 | 5/5 | 5/5 |
| teacher | 0.000 | 4/5 | 5/5 | 4/5 | 5/5 |
| heuristic | 0.190 | 0/5 | 5/5 | 0/5 | 2/5 |
