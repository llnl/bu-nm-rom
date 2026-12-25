# Low-cost POD DD-FEM for 1 × 4 Rayleigh–Taylor

The comparison uses the same 72 × 288 reference through $t=6$ and the same
61 saved frames. The fine FEM time remains 749.7449 s online. Error is the
space–time relative $L^2$ norm on the common finite-element overlay.

The table uses same-campaign medians for the repeated endpoints and witnesses.

| Endpoint or POD witness | Timing evidence | Online time | Velocity error | Vorticity error | Concentration error |
| --- | --- | ---: | ---: | ---: | ---: |
| `fem-n16-dt0.005` | archived | 2.5978 s | 44.7829% | 61.0124% | 29.4393% |
| `fem-n16-dt0.005@orbit-replayed` | same-campaign replay median | 1.4623 s | 44.7829% | 61.0124% | 29.4393% |
| `pod-low-n20-m05-r032-c10@degree5-replayed` | same-campaign replay median | 0.6478 s | 28.4684% | 42.4293% | 20.4644% |
| `fem-n20-dt0.005` | archived | 4.5005 s | 30.5829% | 44.4016% | 20.8412% |
| `fem-n20-dt0.005@orbit-replayed` | same-campaign replay median | 2.4100 s | 30.5829% | 44.4016% | 20.8412% |
| `pod-low-n20-m05-r032-c10@degree5-replayed` | same-campaign replay median | 0.6478 s | 28.4684% | 42.4293% | 20.4644% |

The full-front checker uses the archived records and new replay medians.
The curves also show newly screened configurations. The replay median is used
in the front whenever a screened configuration was repeated.

[Fronts](rt_1x4_pareto.png) · [Measured points and fronts](rt_1x4_pareto_all.png)
· [All cases](all_cases.csv) · [Preflight report](verification.json)
