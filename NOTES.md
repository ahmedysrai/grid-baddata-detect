# Notes

## 2026-11-18

First end-to-end run: pandapower's WLS on case14, 82 measurements (V, P, Q
at every bus, P, Q at the sending end of all 20 branches), n = 27, so 55
degrees of freedom and a 95% threshold of 73.3.

Noise-free measurements did not give back the power flow state at first:
0.005 pu and 0.23 degrees off with all 82, and 0.012 pu, 0.39 degrees with
only V and the bus injections. Dropping one bus at a time showed it was Q
at bus 9, where case14 has a 19 Mvar capacitor (21.2 Mvar at the 1.056 pu
it sits at). `res_bus.q_mvar`
includes the shunt, but the estimator puts the shunt in Y, so the injection
"measurement" has to leave it out. With that fixed the state matches to
1e-11 pu.

Gross error of k sd on one measurement, same noise (seed 1, clean J = 44.0;
experiments/gross_error.py):

```
P injection, bus 4    5 sd: J =    50.9    10 sd: J =    72.0    20 sd: J =   156.3*
Q flow, line 2-3      5 sd: J =    60.0    10 sd: J =   118.6*   20 sd: J =   363.6*
V magnitude, bus 14   5 sd: J =    64.5    10 sd: J =   126.2*   20 sd: J =   373.3*
```

The bus 4 injection hides much better: a 10 sd error still passes. Bus 4
has five branches (2-4, 3-4, 4-5 and the transformers to 7 and 9), each
with its flow measured at one end. Probably the estimate absorbs
most of an injection error into the bus 4 state instead of leaving it in
the residual.
Worth computing the residual sensitivity matrix S = I - H G^-1 H^T R^-1
next, so this can be read off as S_ii instead of guessed.

Seed 2 starts from J = 60.7 and flags more of the 5 sd cases, so one seed
says little about detection rate at small k. Needs a Monte Carlo sweep.

## 2026-11-19

Added S_ii and normalised residuals (src/gridbad/residuals.py), with H
taken at the estimate. On the full 82-measurement set the S_ii sum to 55
as they should, and range from 0.282 to 0.958.

The bus 4 P injection is the 0.282, the lowest of all 82, so yesterday's
guess holds: only 28% of an error on it stays in its own residual.
Same seed 1 noise, r_N of the measurement that carries the error
(experiments/gross_error.py):

```
                      S_ii   r_N at k = 5, 10, 20
P injection, bus 4   0.282     2.6     5.3*   10.6*
Q flow, line 2-3     0.854     4.0*    8.7*   17.9*
V magnitude, bus 14  0.822     4.5*    9.1*   18.1*
* largest r_N in the set and above 3
```

For a single error with no noise r_N = k sqrt(S_ii): 5.3 for bus 4 at
k = 10, which is what came out. The 10 sd bus 4 error that J missed (72.0
against 73.3) is caught by LNR, and in every case above 3 the flagged
measurement is the one with the error. With seed 2 the 5 sd bus 4 case
also flags (3.6), so small k still needs the Monte Carlo sweep.

lnr_identify drops the same Q flow as pandapower's perform_rn_max_test on
a 20 sd error, then stops with every r_N below 3.

A measurement set with m = n (V everywhere, P at the 13 non-slack buses)
has every S_ii below 2e-14: all critical, no residual test sees anything
(tests/test_residuals.py).

## 2026-11-20

Monte Carlo sweep over k, 200 noise draws (seed 0), same three targets,
common noise across tests and targets (experiments/detection_rate.py,
figures/detection_rate.png). Fraction of trials flagged:

```
                       k    0     4     6     8    10
P injection, bus 4  chi2  0.04  0.09  0.20  0.48  0.75
                    LNR   0.19  0.39  0.72  0.90  0.98
Q flow, line 2-3    chi2  0.04  0.30  0.75  0.97  1.00
                    LNR   0.19  0.77  0.99  1.00  1.00
V magnitude, bus 14 chi2  0.04  0.34  0.81  0.98  1.00
                    LNR   0.19  0.84  1.00  1.00  1.00
```

LNR looks better everywhere, but the k = 0 column says the comparison is
not fair yet. With no bad data at all, max r_N > 3 in 37 of 200 trials.
That is what 82 roughly independent N(0, 1) residuals give:
1 - (1 - 0.0027)^82 = 0.20. The chi-square test is at 0.035 here (0.05
expected, 7 of 200). So LNR at 3 runs at about four times the false alarm
rate, and part of its lead is just that.

On the bus 4 injection the gap is still large where the false alarms
cannot explain it: at k = 8, 0.83 of trials have LNR flag the right
measurement, against 0.48 for chi-square flagging anything. On the other
two the curves are a couple of sd apart.

To compare at the same false alarm rate, the LNR threshold for 5% overall
is about 3.42 if the 82 residuals were independent (per-measurement
two-sided alpha 0.05/82). They are correlated through S, so the real
value is a little lower; it should come from the k = 0 runs instead.

## 2026-11-21

Calibrated both thresholds on 1000 clean noise draws (separate stream from
the test trials) and reran the sweep at matched false alarm rates
(experiments/detection_rate.py, figures/detection_rate.png redrawn):

```
95% point of J(x)     74.1   (chi-square table, 55 dof: 73.3)
95% point of max r_N  3.45   (Sidak, 82 independent residuals: 3.42)
```

I expected the empirical LNR value to come out below 3.42, since the
correlation through S should make the maximum a bit smaller than for
independent residuals. It came out 0.03 above. With 1000 draws the 95%
point is not pinned down that finely, so all this says is that the
correlation effect is small here and the Sidak value is a fair default.
On the 200 test trials the false alarm rates were 0.030 (chi-square) and
0.020 (LNR), both a little under 0.05 but within about two binomial
standard deviations of it.

At matched rates, fraction of trials flagged:

```
                       k    2     4     6     8    10
P injection, bus 4  chi2  0.06  0.08  0.17  0.47  0.72
                    LNR   0.04  0.17  0.47  0.81  0.95
Q flow, line 2-3    chi2  0.06  0.29  0.73  0.96  1.00
                    LNR   0.07  0.56  0.97  1.00  1.00
V magnitude, bus 14 chi2  0.04  0.30  0.79  0.98  1.00
                    LNR   0.06  0.64  0.98  1.00  1.00
```

So the lead LNR had on 2026-11-20 holds after the false alarm correction;
the old numbers at k = 4-6 were inflated, the bus 4 gap is not. Reading the
0.5 crossing off by linear interpolation, LNR gets there about 1.2 sd
earlier than chi-square on the flow and voltage, and about 2 sd earlier
on the bus 4 injection. When LNR fires it nearly
always names the right measurement (0.79 of 0.81 at k = 8 on bus 4).

## 2026-11-22

Stealthy attack on the bus 14 angle (`experiments/stealthy_attack.py`,
50 draws, seed 0). The attacker adds c to the estimated angle of bus 14
and changes every meter that sees it. That is 10 meters: P and Q
injection at buses 9, 13 and 14, and P and Q at the from end of lines
9-14 and 13-14. Nothing else in z depends on that one angle.

The size of what it hides is large. At 10 degrees the exact attack moves
the bus 14 P injection by 105 MW and the flow on 9-14 by 56 MW, against a
real bus 14 load of 14.9 MW.

First draw, thresholds J 73.3 and max r_N 3.42, clean J 58.0 and max r_N
2.41:

```
shift  attack       J   max r_N  angle moved (deg)
    5  linear    74.7      4.67       4.98
    5  ac        58.0      2.41       4.99
    5  random  2843.7     42.16       2.20
   20  linear  2707.2     47.67      19.07
   20  ac        57.9      2.42      19.97
   20  random 50634.2    133.32       1.31
```

Fraction of draws flagged (chi-square / LNR):

```
shift      linear           ac       random
    0  0.02 / 0.02  0.02 / 0.02  0.02 / 0.02
    1  0.02 / 0.02  0.02 / 0.02  1.00 / 1.00
    2  0.02 / 0.02  0.02 / 0.02  1.00 / 1.00
    5  0.26 / 0.26  0.02 / 0.02  1.00 / 1.00
   10  1.00 / 1.00  0.02 / 0.02  1.00 / 1.00
   20  1.00 / 1.00  0.02 / 0.02  1.00 / 1.00
   30  1.00 / 1.00  0.02 / 0.02  1.00 / 1.00
```

The exact AC attack is invisible to both tests at every size tried, up to
30 degrees: J and the largest normalised residual stay at their clean
values to the second decimal and the false alarm rate stays at the clean
0.02. The DC-style a = H c only holds up to a few degrees on the AC model;
the second-order terms it leaves out start to show at 5 degrees and it is
caught every time at 10. The random attack uses the same 10 meters and
the same weighted size as the AC one, and both tests catch it at 1
degree. So stealth comes from matching the column space of H, not from
being small.

On the first try, with 100 draws and a 15 degree step, one attacked
estimate did not converge and the script stopped. I didn't record which
attack it was. A failure now counts as flagged, since the operator would
see it; none happened in the run above.

Next: a detector that does not rely on the residual. A PMU angle at bus
14 or 9 is the obvious one to try, since none of the 10 attacked meters
measures an angle directly.

## 2026-11-23

Added one PMU voltage angle to the 82 SCADA meters and reran the exact AC
attack on the bus 14 angle, with the PMU out of the attacker's reach (its
entry of a set to zero). PMU noise is 0.2 deg: C37.118.1-2011 says a 0.57
deg phase error alone uses up the 1% TVE limit, and I took that as about
3 sd. (experiments/pmu_check.py, 50 draws, about 3 minutes)

First draw, 2 deg shift, PMU at bus 14:

```
 shift  PMU owned  meters      J   max r_N
    2  no            10   144.7     9.31
    2  yes           11    58.6     2.37
```

Fraction of draws flagged (chi-square / LNR):

```
shift          no PMU    PMU at bus 9   PMU at bus 14
    0     0.04 / 0.02     0.04 / 0.04     0.04 / 0.04
 0.25     0.04 / 0.02     0.04 / 0.04     0.06 / 0.02
  0.5     0.04 / 0.02     0.04 / 0.04     0.12 / 0.10
    1     0.04 / 0.02     0.04 / 0.04     0.50 / 0.78
    2     0.04 / 0.02     0.04 / 0.04     1.00 / 1.00
    5     0.04 / 0.04     0.04 / 0.04     1.00 / 1.00
```

A PMU on the attacked bus works: caught every time from 2 deg, and LNR
does better than chi-square at 1 deg (0.78 vs 0.50), as expected when all
the inconsistency sits in one row. If the attacker also owns the PMU it
is one more meter to write (11 instead of 10) and J goes back to the clean
value.

A PMU at bus 9 does nothing, even though bus 9 is next to bus 14. The
attack only moves the bus 14 angle, so h for the bus 9 angle does not
change and the attacker never has to touch that PMU. So a PMU protects
the states it measures, not the area around it. (In the chi-square panel
of figures/pmu_check.png the bus 9 curve sits on top of the no-PMU one.)

The gap below 1 deg is not small in MW terms. On the noise-free estimate
the AC attack changes the bus 14 P injection by 5.1 MW at 0.5 deg and
10.1 MW at 1 deg, against a real load of 14.9 MW, and 0.5 deg is caught
in only about 1 draw in 10. A 1 deg shift is 5 PMU sd, but the
estimator spreads the conflict over the 10 SCADA meters too, so the PMU
residual is smaller than the shift.

Next: which buses need a PMU so that no attack on the SCADA meters alone
can move any state. One PMU per bus is the trivial answer; the question
is how few will do on case14.

## 2026-11-24

How few PMUs stop every SCADA-only attack on case14? The attacker owns
all 82 SCADA meters and none of the PMUs, so it can use any c with
H_pmu c = 0, where H_pmu is the PMU rows of the Jacobian. A state is
safe only if every such c leaves it alone (gridbad/placement.py; Bobba et
al., SCS 2010, show for the DC model that protecting a basic measurement
set is necessary and sufficient). Brute force over every placement, three
PMU models (experiments/pmu_placement.py, about 10 s):

```
PMUs   angle   phasor   currents   best with currents
   1       1        2         12   {4}
   2       2        4         20   {4, 6} {4, 13} {6, 9}
   3       3        6         25   {2, 6, 9}
   4       4        8         27   {2, 6, 7, 9} {2, 6, 8, 9} {2, 7, 10, 13} +2
```

(states pinned out of 27, IEEE bus numbers)

An angle-only PMU, like the one on 2026-11-23, pins one state, and a
voltage phasor two. So with those, protecting everything means a PMU on
every bus. The branch currents are what make placement worth doing: with
the line parameters known, the current phasor and the local voltage give
the voltage at the far end, so each PMU pins its bus and all its
neighbours. Four PMUs pin all 27 states, five placements do it, and no
three do.

The tests check that the pinned set from the null space is exactly the
buses covered by the PMUs and their neighbours, for every placement of
2 and 3, so the rank result and the graph picture agree here.

The best three, {2, 6, 9}, leave only bus 8 open (its angle and |V|).
Bus 8 hangs off bus 7 alone. A null direction scaled to 1 deg there has
|H_pmu c| = 5e-17 and needs 7 SCADA meters written.

This is first order: H_pmu is taken at the power flow state, and
pandapower's estimator has no current angle measurement (the "ia" rows
are commented out in its h(x)), so I could not run the AC attack against
current PMUs the way pmu_check.py does with angles. Bus 7 has no load
or generator; a zero injection constraint there is something the
attacker cannot write either, and might bring the count below 4. Not
tried.

## 2026-11-25

Tried the zero injection idea from yesterday. Bus 7 has nothing on it but
branches (zero_injection_buses finds only bus 7 in case14), so P_7 = Q_7 = 0
is known whatever the bus 7 meters say. An attacker who writes SCADA but
not the PMUs now also has to keep those two at zero, which adds two rows
dS_7/dx to H_pmu before the null space is taken. The rows are checked
against pandapower's own Jacobian rows for the bus 7 P and Q meters.

```
PMUs   currents   currents + bus 7 ZI
   1         12                    14
   2         20                    22
   3         25                    27   {2, 6, 9} only
   4         27
```

So three PMUs with branch currents are enough, and {2, 6, 9} is the only
placement of three that does it. The constraint adds exactly two states
each time, which fits: two equations, and with buses 4, 7 and 9 pinned the
only unknowns left in S_7 are the angle and |V| of bus 8, the bus that
hangs off bus 7 alone. The 1 deg direction that was left open yesterday
moves the bus 7 injection by -11.46 MW and -2.00 Mvar, which the attacker
cannot hide at a bus where it has to be zero.

Same limit as before: first order, at the power flow state, no AC attack
run through the estimator. pandapower can add zero injection as a virtual
measurement (zero_injection= in estimate(), which replaces the bus P and Q
with 0 and a very small std); gridbad.wls passes None so that every row of
z is a real meter. Running the bus 8 attack with that on is the obvious
check.

## 2026-11-26

Ran the bus 8 attack through the AC estimator, with and without the bus 7
zero injection. gridbad.wls.estimate now takes zero_injection=[6]; in
pandapower that does not add rows, it swaps the bus 7 P and Q meters for
virtual zeros at 0.001 pu. So m stays 82 and the degrees of freedom stay
55, which I had wrong yesterday (I expected two extra rows). The attacker
cannot write the virtual rows, so apply_attack skips them.

The attack is the exact AC one on bus 8 only, since with current PMUs on
{2, 6, 9} that is the only direction left (first order). The PMUs are not
in z, because pandapower has no current angle rows. 50 noise draws, seed 0,
thresholds J 73.3 and max r_N 3.42 (experiments/zero_injection_attack.py,
3 minutes):

```
shift          plain (chi2 / LNR)   bus 7 ZI (chi2 / LNR)
none           0.08 / 0.02          0.06 / 0.02
va 0.25 deg    0.08 / 0.02          0.10 / 0.12
va 0.5 deg     0.08 / 0.02          0.38 / 0.66
va 1 deg       0.08 / 0.02          1.00 / 1.00
vm 0.005 pu    0.08 / 0.02          0.10 / 0.22
vm 0.01 pu     0.08 / 0.02          0.54 / 0.86
vm 0.02 pu     0.08 / 0.02          1.00 / 1.00
```

Without the constraint the attack writes 6 meters (angle) or 7 (|V|) and
nothing changes. With it, both tests catch every draw from 1 deg or
0.02 pu. Below that it gets through: 0.25 deg moves the bus 7 injection by
about 3 MW, going by the 11.46 MW per degree from 11-25.

The J rise is much smaller than the 0.115 pu mismatch would suggest at a
0.001 pu std (115 sd). The estimator does not keep bus 8 where the
attacker put it and take the hit on the virtual rows; it moves bus 7 by
0.47 deg and bus 9 by 0.22 deg (noise-free run, 1 deg attack) to get S_7
back near zero, and the residual ends up mostly on the 4-7 and 7-9
transformer flows, then the bus 8 P meter and the 7-8 transformer flow.
Bus 8 itself goes to 1.21 deg, further than the attack. The virtual P row still has the largest r_N. With
the PMUs in z, buses 7 and 9 could not drift like that, so I think these
rates are a lower bound for the {2, 6, 9} placement, but I have not run
that.

The 0.001 pu virtual std is pandapower's constant, not something chosen
here.

## 2026-11-28

The placement counts from 11-24 and 11-25 come from H at the base power
flow state, so I repeated them with every load (P and Q) and every
generator set point scaled by the same factor, power flow solved again
each time (experiments/placement_load.py, about 11 s):

```
scale  load MW  best3  n   {2,6,9}  best4  n   smin plain  smin +ZI  bus 7 MW/deg
 0.50    129.5     27  1   yes         27  5     3.63e-16     0.460         11.61
 0.75    194.3     27  1   yes         27  5     2.88e-16     0.460         11.54
 1.00    259.0     27  1   yes         27  5     2.73e-16     0.460         11.46
 1.25    323.8     27  1   yes         27  5     2.25e-16     0.460         11.38
 1.50    388.5     27  1   yes         27  5     4.25e-16     0.459         11.29
 2.00    518.0     27  1   yes         27  5     5.31e-16     0.459         11.08
```

Nothing moves (best3 is with the zero injection rows, best4 without).
Three current PMUs plus the bus 7 zero injection pin all 27 states at
every scale, {2, 6, 9} stays the only such set, and the five four-PMU
placements are the same five (checked by listing them at 0.25, 1 and 1.75
too). The 11.46 MW per degree at scale 1 matches 11-25, which is a useful
check that the script builds the same direction.

The smallest singular value of the {2, 6, 9} rows alone is at machine
zero everywhere (the bus 8 direction), and with the zero injection rows it
stays at 0.46, so the constraint is not close to losing that direction at
any of these loads. I expected this: the rank of these rows depends on
which buses are connected, and the values only change it at special
points. Uniform scaling keeps the dispatch shape, so this does not rule
out a different answer under a very different dispatch.

At 3 times the load the power flow still converges (ext_grid takes 825
MW) but the lowest voltage is 0.89 pu, so the default range stops at 2
(0.97 pu lowest). The count was still the same at 3.

## 2026-11-29

Went back to the PMU placement literature. Xu and Abur, "Observability
Analysis and Measurement Placement for Systems with PMUs" (Texas A&M,
2004), solve the same case14 problem as an integer program with bus 7 as
the only zero injection and get three PMUs at buses 2, 6 and 9, the set
pmu_placement.py finds. So the 11-24 and 11-25 counts are the textbook
observability answer, which I should have checked for before calling them
results. They do not report a case without the zero injection, so the
four-PMU count has no outside number to compare with yet.

Reread the docs for claims the runs do not back. "The exact attack leaves
the residual unchanged at any size" was too strong: at $\hat x + c$ the
attacked data give back the clean residual vector, so the minimum J can
only be the same or lower, but $\hat x + c$ is not exactly the new
minimum and r_N uses H at the new point. The 30 deg runs show J and r_N
did not move; the argument only covers J. Also, 10 deg at bus 14 is about
105 MW on a 14.9 MW load, which a load plausibility check would catch, so
the large sizes say what the residual tests miss and no more. The README
and HOW_IT_WORKS now say "to first order" for the placement result.

Looked for a source for the SCADA standard deviations. Jovicic,
Jereminov, Pileggi and Hug (arXiv:1812.06723, Table II) use 0.4% for RTU
voltage, "based on the typical uncertainties of commercially available
equipment", which is the 0.004 pu here. Their RTUs report current and
power factor rather than P and Q, so nothing there for the 1 MW. The
pandapower tutorial also has 0.004 pu for V, but its power values are
written as kW in the text and passed as MW in the code, so I did not use
it for the powers. Another paper found on the way (Sangrody et al.,
arXiv:1703.07216) gives 0.01 / 0.08 / 0.04 for injection, flow and |V|
with no units, so not usable either. The power std stays an assumption.

## 2026-11-30

The attack experiments used the textbook thresholds (73.3 for J, 3.42
for the largest r_N) while detection_rate.py used calibrated ones, and
the zero injection run took chi-square(55) on trust although its two
virtual rows have a 0.001 pu std the data do not. Each of the three now
calibrates on 500 clean draws of its own setup, from a stream separate
from the trials, so the trial noise is the same as before.

95% points from those draws (textbook value in brackets):

| setup | J | max r_N |
|---|---|---|
| plain | 74.9 (73.3) | 3.36 (3.42) |
| PMU at bus 9 or 14 (m = 83) | 74.0 (74.5) | 3.37, 3.38 (3.42) |
| bus 7 zero injection | 74.9 (73.3) | 3.41 (3.42) |

So the zero injection rows do not change the null distribution in any
way I can see at 500 draws, and chi-square(55) was fine there. The plain
J point of 74.9 against 74.1 from 1000 draws on 11-21 is the sampling
spread of a 95% quantile from a few hundred draws.

Every rate now comes with a 95% Wilson interval. With 50 draws the
interval on a rate near zero runs to about 0.10, so:

- stealthy_attack: exact AC attack 0.02 (0.00-0.10) on both tests up to
  30 deg, LNR 0.04 at 20 and 30 deg; linear a = Hc at 5 deg 0.16
  (0.08-0.29) chi-square and 0.30 (0.19-0.44) LNR (the 0.26 on 11-22
  was with the Sidak threshold).
- pmu_check, PMU at bus 14: 0.5 deg 0.12 (0.06-0.24) on both, 1 deg
  0.52 (0.39-0.65) / 0.78 (0.65-0.87), 1.00 (0.93-1.00) from 2 deg.
  Clean 0.04 (0.01-0.13).
- zero_injection_attack with bus 7 ZI: 0.25 deg 0.08 / 0.14 (0.07-0.26)
  against clean 0.06 / 0.02 (0.00-0.10), which I can't separate; 0.5 deg
  0.32 / 0.66; 0.005 pu 0.08 / 0.22 (0.13-0.35), which is clearly above
  clean on LNR; 1.00 from 1 deg and 0.02 pu as before.

None of the conclusions changed. The one I had stated too firmly was
that 0.25 deg "gets through": with 50 draws it may be caught a little
more often than clean data, I can't tell.

## 2026-12-01

The load sweep on 11-28 could not really fail: scaling every load moves
the operating point but not the topology, and the rank of H_pmu follows
the topology. So this time each branch goes out in turn
(placement_n1.py). 19 of the 20 branches can go without islanding
anything; the 7-8 transformer is the only link to bus 8.

{2, 6, 9} with the bus 7 zero injection, states pinned of 27:

| outage | pinned | open |
|---|---|---|
| line 1-2 | 26 | 1 (magnitude only, its angle is the reference) |
| line 2-3 | 25 | 3 |
| lines 6-11, 6-12, 6-13 | 25 | 11, 12, 13 |
| lines 9-10, 9-14 | 25 | 10, 14 |
| trafo 7-9 | 23 | 7, 8 |
| the other 11 | 27 | |

The pattern is the plain coverage rule: a bus is pinned if it or a
neighbour over a live branch has a PMU, plus what the zero injection
adds. Every lost bus had exactly one branch to a PMU bus and that was the
one that opened. With 7-9 out, bus 7 touches only 4 and 8, neither has a
PMU, and two zero injection rows cannot pin four states.

The best three PMUs in each of those eight cases also stop at 26, so no
three-PMU set is N-1 safe here. Smallest placement that pins every state
in the base case and all 19 outages: seven current PMUs, 20 placements
with the zero injection (e.g. {1, 2, 4, 6, 9, 10, 13}) and 6 without (e.g.
{1, 3, 6, 7, 9, 10, 13}). The zero injection does not lower the count:
the cases that bind are the outages at the edge buses (1, 3, 10 to 14),
far from bus 7.

Most outages covered by one placement, with the zero injection: 3 PMUs
11, 4 PMUs 14, 5 PMUs 17, 6 PMUs 18, 7 PMUs 19. Adding a fourth PMU to
{2, 6, 9} covers at most 14, with it on bus 13; buses 4, 10, 11, 12
and 14 give 13.

New test: a current PMU on bus 1 with line 1-2 open pins buses 1 and 5
only, which checks that pandapower's ppc keeps the open branch with
status 0 and makeYbus drops it. The N-1 search test takes about 4 s.

Still single branch outages at one operating point each, and no PMU
failure cases. I have not compared the 7 with a published
contingency-constrained placement for case14 yet.

## 2026-12-02

placement.py used net.bus index values directly as rows of net._ppc for
the PMU sites and for the slack. That holds for case14 as loaded, but I
checked what happens with the buses renumbered 1..14
(pandapower.toolbox.reindex_buses): pmu_jacobian on bus 1, which is now
the slack, quietly returned the rows of the next bus, and bus 14 raised
an IndexError. It now raises ValueError unless net.bus is indexed 0..N-1
and pandapower's bus lookup maps it to the same ppc rows.

lnr_identify had only been tested with one bad measurement. Two at
20 sd, no noise, full measurement set:

| pair | removed |
|---|---|
| \|V\| bus 13 and Q flow line 2 (far apart) | both, nothing else |
| P flow line 3 and P injection bus 1 (conforming) | both, nothing else |

The second pair is what one extra 20 MW leaving bus 1 on line 3 would
look like: two errors that agree with each other, the kind LNR can mix
up. With noise added (seeds 0 to 4, both signs on the second error) it
still removed both every time; seed 3 also removed |V| at bus 3, which
at a threshold of 3 is the clean false alarm rate showing up, not a
missed pair. The full set has 82 meters for 27 states, so this is an
easy case. The test runs the two noise-free pairs. A thinner measurement
set, where a conforming pair could look like a single error, is the
place to look for a failure and has not been tried.

## 2026-12-03

The N-1 sweep on 12-01 only took branches out. This time the branches
stay and a PMU goes (experiments/placement_pmu_loss.py). Losing a PMU
means its rows leave H_pmu, which covers a unit that is offline and one
an attacker has taken over, since a PMU the attacker writes no longer
constrains anything.

{2, 6, 9} with the bus 7 zero injection, one PMU lost:

| lost | pinned (of 27) | open buses |
|---|---|---|
| bus 2 | 22 | 1, 2, 3 |
| bus 6 | 19 | 6, 11, 12, 13 |
| bus 9 | 17 | 7, 8, 9, 10, 14 |

Placements that still pin everything after any one PMU is lost:

| PMUs | with ZI | without |
|---|---|---|
| 3 to 6 | 0 | 0 |
| 7 | 4 | 0 |
| 8 | 40 | 0 |
| 9 | 146 | 8 |

The four seven-PMU sets are {2, 4, 6, 9, 13} plus 1 or 5 plus 10 or 11.
I expected them to differ from the 20 branch-outage sets of 12-01, but
all four are among those 20, so seven PMUs can cover a lost branch or a
lost PMU, one at a time. The same seven as on 12-01 then, chosen from 4
instead of 20.

Both at once (one branch out and one PMU lost in the same case) needs 13
PMUs with the zero injection and all 14 without. That is less a result
than the topology: each of the six two-link buses (1, 3, 10, 11, 12, 14)
with one link open can only be seen from itself or the far end of the
other link, so it and both neighbours need PMUs. That is 12 buses, and
bus 8 then needs 7 or 8. On case14 the joint criterion is too strict to
be useful.

pmu_loss_placements reuses robust_placements on the n-1 subsets and keeps
a placement when all its subsets pass. A test checks it against a direct
null space check of every 7-bus set with each PMU dropped; it fails if
only one subset is checked, and the joint test fails if the outage nets
are ignored. 60 tests.

## 2026-12-04

Compared the contingency counts of 12-01 and 12-03 with published ones.
Two papers I could open give case14 numbers for the same current PMU
model (a PMU sees its bus and every bus it has a branch to):

- Patel, Tailor, Shrivastava and Shah, "Contingency Constrained Optimal
  PMU Placement in Power System using Binary Sine Cosine Algorithm",
  Int. J. on Emerging Technologies 11(2), 231-236, 2020. Tables 4 and 5.
- Almunif and Fan, "Optimal PMU Placement for Modeling Power Grid
  Observability with Mathematical Programming Methods", University of
  South Florida, 2019 (power.eng.usf.edu/docs/papers/2019/PMU_placement.pdf).
  Section 4.4 and Table 7.

| case | Patel et al. | here |
|---|---|---|
| line outage, no ZI | 7, {1, 3, 6, 8, 9, 11, 13} | 7 (6 sets) |
| line outage, ZI | 7, {1, 3, 6, 8, 9, 10, 13} | 7 (20 sets) |
| PMU loss, no ZI | 9, {1, 2, 4, 6, 7, 8, 9, 10, 13} | 9 (8 sets) |
| PMU loss, ZI | 7, {2, 4, 5, 6, 9, 10, 13} | 7 (4 sets) |

Every count matches and every published set is one of the sets found
here. Their search is a heuristic and returns one set; the brute force
returns all of them, which is how I know, for instance, that the PMU loss
set with ZI is one of only four.

Almunif and Fan treat PMU loss differently: a main set of 4 ({2, 8, 10,
13}) plus a disjoint backup of 5 that observes the system on its own.
They list four backups, and main plus each one is 9 PMUs, all four among
the eight nine-PMU sets of 12-03. A disjoint backup asks more than
surviving any one loss, so it is a little surprising it costs nothing
extra here. For the base case their NLP finds 5 solutions, the same
number as the four-PMU placements of pmu_placement.py, and their main
set is one of those (they only list that one).

One difference in the line outage case: 12-01 skips the bus 7-8
transformer because bus 8 is then islanded. Both published line outage
sets have a PMU on bus 8 anyway, so this doesn't change the count, but
some of the 20 sets with ZI have no PMU on 7 or 8 at all.

None of this checks the null space test against an independent
implementation; it checks that the topology rule both papers use and
the rank of H_pmu here agree on case14. The test fails if
pmu_loss_placements keeps a set when any one subset passes instead of
all, and if robust_placements drops the zero injection rows. 68 tests.

## 2026-12-05

Security index, from the attacker's side of the placement question:
the fewest meters a stealthy a = H c has to write to change meter k.
Sources opened this run:

- Sandberg, Teixeira and Johansson, "On Security Indices for State
  Estimators in Power Networks", KTH copy at
  people.kth.se/~hsan/publications_files/SCS2010.pdf. The PDF I could read
  has no venue line, so it is cited as the KTH copy. Defines alpha_k,
  gives bounds only (sparsest column of H, and an l1 relaxation), Table I
  for a four-bus example, and a case14 plot with 54 meters.
- Hendrickx, Johansson, Jungers, Sandberg and Sou, arXiv:1204.6174: the
  index is NP-hard in general (reduction from one-in-three 3SAT), same
  four-bus values 2, 3, 3, 1, 2.
- Kosut, Jia, Thomas, Tong, IEEE Trans. Smart Grid 2(4) 645-658, 2011,
  doi:10.1109/TSG.2011.2163807. Kim and Poor, IEEE Trans. Smart Grid 2(2)
  326-333, 2011, doi:10.1109/TSG.2011.2119336. Hug and Giampapa, IEEE
  Trans. Smart Grid 3(3) 1362-1370, 2012, doi:10.1109/TSG.2012.2195338.
  Only abstracts and index records for these three, so HOW_IT_WORKS says
  what each does and claims nothing from inside them.

gridbad.security solves alpha_k as a MILP (binary y per meter,
|H_i c| <= M y_i on rows scaled to a largest entry of 1, H_k c = 1).
The four-bus Table I comes back as 2, 3, 3, 1, 2. On case14 DC:

| set | lowest | count at each index |
|---|---|---|
| Sandberg's 54 (P flow both ends, P inj) | 4 | 4: 4, 7: 38, 10: 2, 11: 4, 13: 6 |
| this repo's 34 P meters | 3 | 3: 3, 5: 25, 7: 1, 8: 2, 9: 3 |
| 34, bus 7 injection protected | 5 | 5: 23, 6: 4, 7: 1, 8: 2, 9: 3 |

The lowest meters are the bus 7-8 transformer flow(s) and the bus 7 and 8
injections: bus 8 hangs on that one branch. Brute force over all 3-meter
subsets of the 54 finds no attack, so 4 is the true minimum there. The
P injection at bus 14 has index 5 (flows 9-14, 13-14, injections 9, 13,
14), the P half of the 10 meters the AC attack of 11-22 touched.

The big-M value matters in two directions. Too small misses attacks that
need a large |H_i c| relative to |H_k c| (a two-state example in the
tests: M = 1e3 gives 3, 1e6 gives 2). Too large and HiGHS's integrality
tolerance lets a y sit at about 1e-8 while its row moves by up to M times
that, so the count is for an attack that does not exist. The first
version only compared the objective with a recount and raised "MILP count
10 but 11 meters move" at M = 1e5. Now the attack is solved again from the
null space of the rows the MILP left at zero; at M = 1e5 that raises, at
1e3 and 1e4 the DC indices agree, which the experiment checks.

The AC Jacobian (82 rows, 27 states) did not work. Solves took 10 to 95 s
for some meters, and for meters 14 and 18 the MILP's support has only a
near null direction (smallest singular value 6e-5), so the re-solve
raised. Before that, pandapower's H had 12 entries of 1e-14 to 1e-12 that
are rounding, not structure (the smallest real one, scaled, is 3.8e-3).
I stopped there and kept the experiment on DC. 74 tests.

## 2026-12-06

This run asks which meters to protect. The security index says where an
attacker needs the fewest meters; the operator's side is which meters to make
immune (authenticated, or a secure PMU) so that the lowest index goes up.
Kim and Poor (TSG 2011) treat that as a combinatorial problem and pick
greedily; I only have their abstract, so greedy_protection is my own
version, not theirs.

Score of a candidate = the lowest index after protecting it, then fewer
meters at that index. Only meters in the attacks returned for the
weakest meters can change the score (an attack that avoids the
candidate is still there afterwards), so only those are tried. On the
ring and four-bus tests the step matches trying every meter; in the
experiment, steps 1 and 2 on the 54 set match too (7/34, then 7/21).

The first version scored each candidate with all 54 indices and took
about five minutes for the third pick alone. Re-solving only the weakest
meters whose attack used the candidate fixed the early steps, but a candidate
that breaks every weakest meter still needed all 54 again, which is most
steps from pick 4 on. Re-solving only the meters whose attack uses the
candidate (any other meter keeps its index) gave the same picks in 408 s
instead of 708 s for eight picks on the 54 set, 166 s instead of 221 s on
the 34 set.

DC 54 (no meter protected at the start):

| picks | meter added | lowest | meters at it |
|---|---|---|---|
| 0 | | 4 | 4 |
| 1 | P inj 7 | 7 | 34 |
| 2 | P inj 2 | 7 | 21 |
| 3 | P inj 13 | 7 | 10 |
| 4 | P inj 10 | 9 | 17 |
| 5 | P inj 9 | 11 | 11 |
| 6 | P 6-12 | 12 | 12 |
| 7 | P inj 5 | 15 | 15 |
| 8 | P inj 4 | 18 | 18 |

DC 34 with the bus 7 injection already protected: 5 (23 meters), then
P inj 2, P inj 13, P 10-11, P inj 9, P 6-12, P inj 5, P inj 4, P inj 6,
ending at 14 after eight picks.

- The first pick on the 54 set is the bus 7 injection, the meter the
  zero injection already pins. It takes the lowest from 4 to 7, the same
  jump the 2026-12-05 run saw on the 34 set (3 to 5).
- Seven of eight picks are bus injections. An injection row ties a bus
  angle to all its neighbours, so holding one fixed blocks more attacks
  than holding a single branch flow.
- From pick 5 on, the lowest index equals the number of meters at it,
  which fits one attack per step touching all of them. I did not check
  that directly.
- No attack at all needs 13 protected rows of full rank (H_p c = 0 then
  forces c = 0). Eight picks are not there. A longer run before I capped
  it gave 25 at pick 9 (P inj 6) and 28 at pick 10 (P 4-7), about ten
  minutes per step, which is why the script stops at --picks 8.

Run time: about 7 min for the 54 set, 3 min for the 34 set, plus about
12 min for --check. 77 tests.

## 2026-12-07

Checked the reading from yesterday that, from pick 5 on, the lowest index
equals the number of meters at it because one attack touches all of them.
gridbad.security.weakest_attacks collects the attack the MILP returns for
each meter at the lowest index and drops repeats; protection.py now
prints how many there are at each step.

DC 54:

| picks | meter added | lowest | meters at it | attacks |
|---|---|---|---|---|
| 0 | | 4 | 4 | 1 |
| 1 | P inj 7 | 7 | 34 | 6 |
| 2 | P inj 2 | 7 | 21 | 4 |
| 3 | P inj 13 | 7 | 10 | 2 |
| 4 | P inj 10 | 9 | 17 | 2 |
| 5 | P inj 9 | 11 | 11 | 1 |
| 6 | P 6-12 | 12 | 12 | 1 |
| 7 | P inj 5 | 15 | 15 | 1 |
| 8 | P inj 4 | 18 | 18 | 1 |

DC 34 + ZI: 6 attacks over 23 meters at the start, then 4, 2, 2, and one
attack from pick 4 on except pick 7 (lowest 11, two attacks over 21
meters).

- The reading holds: from pick 5 on the 54 set there is a single weakest
  attack, and its support is exactly the meters at the lowest index. The
  same is true at the start, where the one attack is the bus 7-8
  transformer (both flow ends and both injections).
- Picks 1 to 3 hold the lowest at 7 because there are six attacks of
  size 7 and each pick breaks only the ones that use it. They overlap
  (six attacks of 7 over 34 meters), so the meter count drops faster
  than the attack count. The lowest only rises at pick 4, when the last
  two are gone at once.
- The MILP returns one attack per meter, so a second attack of the same
  size could be missed. A one-off check in a scratch script on the 54 set
  says it was not: at every step the attacks confined to the meters at
  the lowest index span a space whose dimension (null space of the other
  rows) equals the number of distinct attacks found.

Printing the attacks costs a second full pass per step: the run is now
about 13 min for the 54 set and 5.5 min for the 34 set. 79 tests.

## 2026-12-08

Cold read before the v1.0 tag: a fresh session with no context reviewed
the repo as a state estimation engineer would. Most of what it found was
wording, but one point was real. The security index MILP is only exact
among attacks within its big-M ratio, and agreement between M = 1e3 and
1e4 cannot rule out an attack that needs more (the test with the 1e5
ratio shows the failure). So the 7s on the 54 set were MILP values
written up as exact.

gridbad.security.brute_force_indices tries every set of up to N meters
with no bound: for each set, any c in the null space of the other rows
moves only meters in the set. Up to 4 meters:

| set | m | confirmed | rest |
|---|---|---|---|
| DC 54 | 54 | 4 (the 4s) | 50 at least 5 |
| DC 34 | 34 | 28 (3s and 5s) | 6 at least 5 |
| DC 34 + ZI | 33 | 23 (the 5s) | 10 at least 5 |

Every value it reaches matches the MILP. 4 meters takes about 30 s on the
54 set (340 000 null spaces); 5 would be about 3.5 million, so the 7s stay
MILP values. The greedy protection numbers past the first pick are also
MILP values only.

Reran stealthy_attack, pmu_check, zero_injection_attack and
security_index: each printed the numbers already here and wrote a figure
identical to the committed one. Run times in this container were 5, 7,
5 min and 1 min with the brute force; the README and HOW_IT_WORKS had
three different figures for some of these, now one. The stealthy run
also shows LNR at 0.04 for the exact AC attack at 20 and 30 deg, which
HOW_IT_WORKS had rounded into "the clean rate".

Also from the read: pyproject asked for setuptools 68, but the
`license = "MIT"` string form needs 77 (a build with 70 stops on
project.license). And two test comments named buses by 0-based index.
81 tests.

## 2026-12-11

The 12-02 two-error check was on the full set and left the thinner case
open. Thin set here: |V| at every bus and P, Q at one end of every
branch, no bus injections, 54 meters for 27 states, one critical (P on
transformer 7-8). residual_correlation gives
rho_ij = Omega_ij / sqrt(Omega_ii Omega_jj); the top non-critical pairs:

| a | b | rho thin | rho full |
|---|---|---|---|
| Q trafo 7-8 | \|V\| bus 8 | +1.0000 | +0.233 |
| P trafo 4-7 | P trafo 7-9 | +0.9987 | +0.054 |
| P line 1-2 | P line 1-5 | -0.9831 | -0.109 |
| P line 9-10 | P line 10-11 | +0.9471 | -0.031 |
| P line 6-11 | P line 10-11 | -0.9371 | -0.052 |

experiments/conforming_pair.py, 20 sd errors, no noise. Four cases per
pair: a alone, b alone, both with residuals adding, both cancelling.
Thin set: every single error is found except |V| bus 8, where the pair
has rho = 1, both r_N are equal and argmax picks the Q flow; the
estimate keeps 0.080 pu at bus 8. Both errors together: 8 of 10 cases
remove one bad meter and stop, final error 0.6 to 1.1 deg (or 0.08 pu
at bus 8). The line 6-11 / 10-11 pair with residuals adding removes
both. With residuals cancelling on that pair, LNR removes |V| bus 11
and leaves both bad ones in, 2.0 deg off. J passes the 95% chi-square
test on every final estimate, so neither test says anything is left.

Why one stays in: after the first removal the other meter is close to
critical. Checked by dropping each one in turn: S_ii of the one kept
goes from 0.08-0.74 to between 0.0002 (trafo 7-9) and 0.027 (line
9-10), so most of its error goes into the state.

Full set, same pairs: 18 of 20 cases clean. The two misses are both
"cancelling": +20 MW into bus 7 on trafo 4-7 and -20 MW on trafo 7-9
agrees with the bus 7 P injection meter (Kirchhoff's law holds at bus
7), so LNR takes out P at buses 7, 4 and 9 and one of the two
transformer flows, and leaves the other in, 1.1 deg off; line 6-11 / 10-11 removes four good meters (P bus 11, 10,
6, |V| bus 11) and keeps both bad ones, 2.0 deg off. rho there is only
0.05, so low pairwise correlation does not rule out this kind of miss.

With noise (seeds 0, 1, 2) the script counts 11, 11 and 15 misses out of
40 against 11 without noise. 2 tests for residual_correlation, one seen
failing on a deliberate break. 83 tests.

## 2026-12-12

Hypothesis testing identification as a second way to name bad meters,
for the pairs LNR got wrong on 12-11. residuals.estimated_errors solves
S_ss e = r_s on a suspect set; hti_identify takes r_N > 2 as suspects in
r_N order (skipping any that make S_ss singular), then clears the
suspect with the lowest |e_hat| / sd while it is under 3.

First version tested e_hat against the spread of e_hat - e
(S_ss^-1 R_s - R_s). On 200 clean full-set draws it flagged 0.975 of
them: e includes the meter's own noise, so with no bad data e_hat has
variance (S_ss^-1 R_s)_ii, not the difference. With that, one suspect
gives back r_N exactly (test checks it), and clean false alarms are
0.215, the same as LNR at 3 on the same draws. Second slip: removing
every suspect under 3 in one pass threw out the real ones when the set
was large; clearing one at a time fixed it.

conforming_pair.py now runs both on the same cases (20 sd, no noise):

| set | LNR clean | HTI clean |
|---|---|---|
| thin, 54 | 10 of 20 | 10 of 20 |
| full, 82 | 18 of 20 | 20 of 20 |

On the thin set HTI removes exactly what LNR removes in every case. The
joint estimate is right but too uncertain to pass the test:

| pair | rho | e_hat / sd (20, 20 put in) | ratio |
|---|---|---|---|
| P trafo 4-7, 7-9 | +0.9987 | 18.9, 22.2 | 0.72, 0.44 |
| P line 1-2, 1-5 | -0.9831 | 20.8, -19.8 | 0.85, 2.95 |
| P line 9-10, 10-11 | +0.9471 | 20.0, 20.1 | 1.37, 3.16 |
| P line 6-11, 10-11 | -0.9371 | 20.2, -19.8 | 3.74, 3.58 |

The last one is cleared by both. |V| bus 8 with Q trafo 7-8 (rho = 1)
can't be split by anything that works on residuals; HTI keeps only one
of the two as a suspect.

Full set: HTI clears both cancelling cases LNR missed. Correction to
12-11: those are not Kirchhoff-consistent. P trafo 4-7 is metered at bus
4 and P trafo 7-9 at bus 7 (hv side), so +20 on the first and -20 on the
second both put 20 MW more into bus 7, 40 MW against the zero injection
there. Same at bus 11 for lines 6-11 and 10-11. LNR removes the
injections around that bus instead of the two flows.

With noise, seeds 0, 1, 2, full set: LNR 18, 19, 18 of 20; HTI 16, 18,
16. 8 of HTI's 10 misses are at bus 8 (P trafo 7-8 is its only branch):
the flow, P bus 8 and P bus 7 all become suspects, their estimates are
coupled, and the bad flow has the lowest ratio and is cleared first; P
bus 7 and 8 are removed and the flow becomes critical. Thin set with
noise: identical counts (3 of 12, 5 of 15, 0 of 13). In the other 8, 5
and 7 cases the first WLS run on the bad data did not converge, for
both methods. The script printed that as "no estimate under the
threshold", which reads like LNR hitting its removal limit; it now
prints the error. Suspect threshold 2.5: 16, 18, 17. 3.0:
16, 18, 20. Kept at 2.

5 new tests (closed form for one suspect, joint estimate on the 1-2 /
1-5 pair, the bus 7 pair, the critical pair, clean data); swapping
argmin for argmax in the elimination fails two. 88 tests.

## 2026-12-13

Fixed miss probability version of HTI, the other strategy in Van Cutsem
et al. (1984). The comparison paper by Mili, Van Cutsem and
Ribbens-Pavella (IEEE Trans. PAS, 1985) names the two strategy alpha and
strategy beta. In beta each suspect gets its own threshold so that an
error of a chosen size b (in its own sd) is missed with probability
beta. With e_hat_i ~ N(b s_i, sd_i^2) that is

    nu_i = b s_i / sd_i - z(1 - beta),  clipped to [0, 3]

and the meter is cleared when |e_hat_i| / sd_i < nu_i. The scan I read
of the 1985 paper has eq. (15) garbled; it gives b = 40, beta = 1%,
N_beta = -2.32 and a cap of 3, and its table VI has nu between 0 and 3,
which fits the form above. Their loop drops every suspect that tests
valid at once; hti_identify still clears one at a time (12-12 showed
one-pass removal throws out real errors).

A loosely estimated suspect gets a low threshold and is removed, not
cleared. On the thin set that does what the fixed level could not: both
meters of P trafo 4-7 / 7-9 (rho 0.999) go when both are bad. The cost
is that when only one of a close pair is bad the good partner goes too.

First run, no other change (no noise, b = 20): thin set 6 of 18, full
set 17 of 17, and 5 cases where the last WLS run did not converge. The
full-set failures traced to bus 8 again: with +20 sd on P trafo 4-7 the
suspects include P bus 7, P bus 8 and P trafo 7-8, their e_hat have sd
about 200 s_i, so nu = 0 and all three are removed. Linearised H still
has rank 27 without them (bus 8's angle shows up weakly in its Q flow),
so S_ss was not singular enough for CRITICAL_TOL, but WLS stops
converging.

The 1985 paper's selection loop puts a meter on stand-by when its pivot
is too small. Pivot here: D_i = (s_i / sd_i)^2 when i is added to the
suspects before it, which is the S_ii it would have with them removed;
for the second of two suspects D_j = (1 - rho^2) S_jj (checked on the
thin-set pairs, equal to 3 digits). P trafo 7-8 above has D = 2.6e-5.
The paper's value for the tolerance did not survive the scan.

Tolerance, same cases (full set with noise is seeds 0, 1, 2 summed; HTI-b
at b = 20 unless marked; last column counts full-set noisy runs with no
result):

| tol | thin, no noise HTI-b | full, no noise HTI-b | full noisy HTI | full noisy HTI-b | full noisy HTI-b, b = 40 | full noisy, no result |
|---|---|---|---|---|---|---|
| none | 6 of 18 | 17 of 17 | 50 of 60 (12-12) | 30 of 36 | not run | 24 of 60 (HTI-b) |
| 1e-4 | 6 of 18 | 19 of 19 | 51 of 60 | 37 of 43 | 45 of 45 | 17 of 60 (HTI-b) |
| 1e-3 | 8 of 18 | 19 of 20 | 40 of 40 (seeds 0, 1) | 34 of 39 (seeds 0, 1) | not run | 1 of 40 (HTI-b) |
| 1e-2 | 10 of 20 | 20 of 20 | 58 of 60 | 56 of 60 | 60 of 60 | 0 |

1e-2 is the default (STANDBY_TOL). It removes every non-converged run
from HTI and HTI-b and fixes the bus 8 misses from 12-12 for the fixed
level as well (50 -> 58 of 60 against LNR's 55). It also stops HTI-b
from removing both meters of a very close pair (4-7 / 7-9 has D = 2e-4
for the second), so on the thin set without noise HTI-b equals HTI and
LNR, 10 of 20. The full set is the realistic one, so I kept 1e-2 and
the parameter is there for the thin case. 1e-3 rows are from two seeds
only, run while picking the value.

Remaining full-set noisy misses at 1e-2: HTI 2 (seed 2, the 1-2 / 1-5
pair, keeps one bad flow and removes P and Q bus 2, P bus 1), HTI-b at
b = 20 4 (removes two good injections next to the right flows; nothing
bad left in). b = 40 has none. b = 20 gives thresholds lower than 3
more often, so it removes more.

Clean data, 200 draws, full set, at 1e-2: any removal in 0.185 (LNR),
0.19 (HTI), 0.19 (HTI-b, b = 20 and 40). No failures.

Correction to 12-12: the thin-set "WLS did not converge" cases were
not the first run on the bad data. The first run converges in all 60
(checked today); LNR fails after removing meters, and HTI failed in the
last run after its removal. With the stand-by check HTI now returns a
result in all 60 thin noisy cases, LNR still in 40. Also with noise the
top five thin-set pairs change: two of them pair P trafo 7-8 with |V| or
Q at bus 8 at |rho| = 1, and an error on P trafo 7-8 there is not seen
by any of the three (nothing removed, 1.9 deg off).

3 new tests (threshold for one suspect, beta removes both of the close
pair only with a loose tolerance, the stand-by case raises without the
check). Swapping the sign of z fails two; turning off the check fails
one. 91 tests.

## 2026-12-14

Security index on the reactive side, the other half of the decoupled
model that the 12-05 limits line asked for. qv_jacobian gives dQ/d|V|
at a flat start for Q injection at every bus, Q at the from end of
every branch and |V| at every bus (48 rows, 14 states, slack |V|
included). At theta = 0 the G sin terms are zero, so the block is built
from Im(Ybus) and Im(Y_f) directly. A test compares it row by row with
pandapower's estimator Jacobian at the same flat state (all 48 rows
agree to 1e-9). My first version of the test flipped the sign of the
bus Q rows for load convention and failed: pandapower flips the
measured value, not h, so its rows are already in generator convention.
Dropping the diagonal term of dQ/dV, or the from bus term of the flow
rows, fails the test.

The MILP had none of the AC trouble from 12-05: about 0.1 s per meter,
big-M 1e3 and 1e4 agree, and the brute force to 4 meters agrees where
it reaches.

| set | lowest | count at each index |
|---|---|---|
| QV 34 (Q inj, Q flow from end) | 3 | 3: 3, 5: 25, 7: 1, 8: 2, 9: 3 |
| QV 48 (plus |V| at every bus) | 4 | 4: 4, 6: 29, 7: 3, 8: 2, 10: 9, 12: 1 |
| QV 48, bus 7 Q injection protected | 6 | 6: 29, 8: 8, 10: 7, 12: 2, 14: 1 |

QV 34 has the same index as DC 34 for every meter (checked meter for
meter in the script). The Q meters sit on the same buses and branches
as the P meters, so H has the same zero pattern, and at these values
nothing cancels. The |V| meters are what make the reactive side harder:
each state an attack moves has its own |V| meter, so every attack costs
one extra meter per state it moves. The weakest attack is bus 8 again
(Q inj 7, Q inj 8, Q 7-8, |V| 8), and with the bus 7 injection
protected the lowest is 6 against 5 on the P side.

What this says about the AC attack: the bus 14 attack of 11-22 touched
10 meters, P and Q at the same five places. In the decoupled model an
angle shift moves only P meters and a |V| shift only Q and |V| meters,
so the per-side counts (5 and 6) are a first order split of an AC
attack, not a bound on it: on the AC model an angle shift moves the Q
meters as well. The full AC index still has the conditioning problem
from 12-05. 93 tests.

## 2026-12-16

Greedy protection on the reactive side, the QV 48 set from 12-14 (Q
injection, Q at the from end, |V| at every bus). protection.py has a
--side option now; `--side qv --picks 6` runs QV 48 from nothing and
from the bus 7 Q injection protected, and writes
figures/protection_qv.png. The DC run is unchanged and stays the
default.

QV 48:

| picks | meter added | lowest | meters at it | attacks |
|---|---|---|---|---|
| 0 | | 4 | 4 | 1 |
| 1 | Q inj 7 | 6 | 29 | 6 |
| 2 | Q inj 2 | 6 | 18 | 4 |
| 3 | Q inj 13 | 6 | 9 | 2 |
| 4 | Q inj 10 | 8 | 15 | 2 |
| 5 | Q inj 9 | 9 | 9 | 1 |
| 6 | Q inj 6 | 10 | 10 | 1 |

QV 48 with the bus 7 Q injection protected starts at 6 (29 meters, 6
attacks) and takes the same picks in the same order from Q inj 2 on,
then Q inj 1 as its sixth, which reaches 12 (12 meters, 1 attack).

- The first pick is Q inj 7 again, and Q inj 8 scores the same (6 with
  29 meters); the tie keeps the lower row. A test checks the first
  pick, and fails when row 6 is left out of the candidates (it then
  picks row 7 with the same score).
- The first five picks are the same buses as on DC 54 (7, 2, 13, 10, 9),
  but on the Q side every pick is an injection; DC 54 took P 6-12 at
  pick 6 and DC 34 + ZI took P 10-11 at its third. After six picks the
  lowest is 10 here against 12 on DC 54; the sets differ (DC 54 has
  both flow ends and no |V|), and I have not looked at which meters
  account for the gap.
- The same pattern as 12-07: the lowest stays at 6 for three picks while
  six attacks overlap, and from pick 5 one attack covers every meter at
  the lowest index.
- Protecting the bus 7 Q injection at the start is greedy's own first
  pick, so the + ZI curve is the plain one moved one step left, with
  one more pick (Q inj 1) at the end.
- These are MILP values; past the first pick they are above what the
  brute force reaches.

Run time: 933 s for QV 48 and 2036 s for QV 48 + ZI, about 20 min of
that on the last pick (lowest 12, the attacks get large). 108 tests.

## 2026-12-17

lnr_identify and hti_identify now take zero_injection= and pass it to
estimate. The virtual P = Q = 0 rows come back with meas_index -1 and are
not meters, so neither loop may pick one. It matters: on the thin set
there are no injection meters, so zero_injection=[6] adds the two bus 7
rows (56 in z), and the virtual P bus 7 row then has rho -1 with P trafo
7-8. With a 20 sd error on that flow both get about the same r_N. With
no noise the flow came out on top, but with noise seeds 0 and 1 (and the
draw the test uses) the virtual row did, and LNR tried to drop label
-1. HTI did not hit it at the default stand-by tolerance, because the
virtual rows have a pivot of about 3e-3 (std 0.001 pu against 1 MW /
Mvar for the meters), but it does at 1e-4. Both are tested.

Then conforming_pair.py --zero-injection, same five pairs (ranked on the
plain thin set so the cases match), 20 sd errors.

Residual correlation of the pairs on the thin set:

| pair | plain | bus 7 ZI |
|---|---|---|
| Q trafo 7-8 / \|V\| bus 8 | +1.0000 | +0.4838 |
| P trafo 4-7 / P trafo 7-9 | +0.9987 | -0.3107 |
| P line 1-2 / P line 1-5 | -0.9831 | -0.9831 |
| P line 9-10 / P line 10-11 | +0.9471 | +0.9474 |
| P line 6-11 / P line 10-11 | -0.9371 | -0.9374 |

Only the two pairs around bus 7 move, as they should. Clean cases out of
20 (LNR / HTI / HTI-b at 20 sd):

| set, noise | plain | bus 7 ZI |
|---|---|---|
| thin, none | 10 / 10 / 10 | 12 / 14 / 14 |
| full, none | 18 / 20 / 20 | 19 / 20 / 20 |
| thin, seed 0 | 3 of 12 / 5 / 5 | 15 / 17 / 16 |
| thin, seed 1 | 5 of 15 / 5 / 3 | 14 / 16 / 13 |
| thin, seed 2 | 0 of 13 / 0 / 0 | 0 / 3 / 2 |
| full, seeds 0-2 | 55 / 58 / 56 of 60 | 59 / 58 / 55 of 60 |

("3 of 12": the other LNR cases ended with WLS not converging.)

- The 7-8 / bus 8 pair is no longer critical: with errors on both, LNR
  and HTI remove both and the estimate is exact. The one LNR miss there
  is the cancelling case, where it also takes Q trafo 7-9.
- The 4-7 / 7-9 pair is worse in one case. With errors that both put 20
  MW more into bus 7 (now the "adding" case, since rho changed sign), all
  three methods remove P trafo 7-8, the only other P meter at bus 7, and
  one bad flow stays in; the angle error is 3.7 deg against 1.1 deg
  without the zero injection, and J passes. Two consistent errors at a
  bus where the injection is pinned to zero look like a third branch
  being wrong.
- The three pairs away from bus 7 give the same results as before.
- With noise on the thin set no estimate failed to converge with the zero
  injection (8, 5 and 7 cases per seed without it). Seed 2 is useless on
  the thin set either way: with no added error, Q trafo 5-6 already has
  r_N above 3 from noise alone, so every case removes it.
- On the full set the zero injection only replaces the two bus 7 meters
  with exact zeros. LNR gains the bus 7 case and a few noisy ones, HTI-b
  loses one; its misses are on the line 1-2 / 1-5 pair, where it removes
  the bus 1 and bus 2 P injections along with the bad flows, as before.

Two tests run the 7-8 / bus 8 case from conforming_pair.py with the zero
injection, LNR and HTI, and fail when it is left off. 112 tests.

## 2026-12-18

The last limit line said only case14 had been run and that a larger case
would need an integer program for placement. Wrote ilp_placements: 0-1
variables x per bus, minimise sum(x) with A x >= 1, where A is the bus
adjacency (in-service lines and trafos) plus the identity. scipy's milp,
same solver security.py uses. To list every optimum, each one found is
cut off with sum(x over its buses) <= k - 1 and the program solved again
until the next answer is bigger.

This is the topological rule, not the rank test. For current PMUs on
case14 the two already agreed (test_current_pmus_pin_exactly_the_covered_buses
checks it for every 2 and 3 PMU set), so I used the rank test as the check
rather than the definition. Tests: on case14 the ILP lists exactly the
five 4-PMU sets best_placements finds; on case57 its placement pins all
113 states and no PMU can be dropped. Both seen failing with the trafos
left out of A, and the first with the cut at <= k (it keeps returning
the same set).

placement_ilp.py, about 2 min, nearly all of it the enumeration with
500 cuts on the big cases:

| case | buses | branches | PMUs | placements of that size |
|---|---|---|---|---|
| IEEE 14 | 14 | 20 | 4 | 5 |
| IEEE 30 | 30 | 41 | 10 | 500+ |
| IEEE 57 | 57 | 80 | 17 | 93 |
| IEEE 118 | 118 | 186 | 32 | 500+ |
| IEEE 300 | 300 | 411 | 87 | 500+ |

A single solve takes 0.01-0.02 s on each. Each first placement passes
the rank test, with every PMU needed.

Source for the counts: Theodorakatos, Manousakis and Korres, "Optimal
PMU Placement Using Nonlinear Programming" (arXiv:1507.05258, OPT-i
conference proceedings), Table 3 has 4, 10, 17, 32, 87 for both their ILP and
NLP, and Table 1 has the same branch counts as pandapower's cases (20,
41, 80, 186, 411), so the networks match. I copied their Table 4
bintprog placements into the script and checked the lists against the
scraped table; all five pass our rank test. Their 300 bus case is
renumbered 1..300, and since their set pins everything with our
0-based ppc order + 1, the orders agree. pandapower's case30 and
case_ieee30 give the same 10; the script uses
case_ieee30.

case57 having exactly 93 minimum placements was a surprise; the paper
only says there are several. Did not try to confirm it another way.

Not done: zero injections in the program. The usual linear forms for it
are not exact for the rank test (the 3-PMU case14 answer comes from the
rank search), so that wants checking against best_placements before
trusting it on larger cases.

## 2026-12-19

Zero injections in the placement integer program, the "not done" from
yesterday. Written as a matching: z_ki = 1 when zero injection bus k's
equation (Ybus_k V = 0, over k and its neighbours) is the one used for
V_i, each bus needs a PMU or some z_ki, each equation used at most
once. The unseen buses are solvable from those equations when their
block of Ybus has full column rank, which for generic admittances is
the same as such a matching existing (structural rank). So it should
agree with the rank test except at coincidences.

Checked against brute force on case14 first: {2, 6, 9} only, same as
best_placements(3, zero_injection=True). Taking out the "at most once"
row lets the program return extra 3-PMU sets ({2, 6, 9} plus others,
e.g. {2, 10, 13} 1-based) that the rank test rejects, and the case57
test fails as well. Taking the z columns out of the coverage rows
gives 4 PMUs. Two tests, 117 now.

placement_ilp.py with the zero injection buses pandapower finds
(nothing but branches on the bus):

| case | ZI buses | PMUs | placements | first 50 pass rank test |
|---|---|---|---|---|
| IEEE 14 | 1 | 3 | 1 | 1 of 1 |
| IEEE 30 | 6 | 7 | 110 | 50 |
| IEEE 57 | 15 | 11 | 12 | 12 of 12 |
| IEEE 118 | 8 | 29 | 359 | 50 |
| IEEE 300 | 61 | 70 | 500+ | 50 |

Every PMU needed in each first placement (rank test with ZI rows).
Solves 0.01-0.06 s. Brute force can't confirm the counts are minimal
past case14; the rank test only shows each placement works and can't
lose a PMU.

case118 has 8 here, not the 10 often listed (5, 9, 30, 37, 38, 63, 64,
68, 71, 81), because pandapower's case has shunts on 5 and 37 (40 and
25 Mvar). Passing all 10 gives 28. I haven't read a source that gives
the ZI counts for the bigger cases, so these are ours only.

Comparison: Gou's letter (IEEE TPWRS 23(3) 2008, 1525-1526, read on a
scribd copy) handles the case14 zero injection with one constraint
over the coverage counts at buses 4, 7, 8, 9. Read group by group on
the other cases (sum of A x over S_k >= |S_k| - 1, buses outside every
group need 1): 7, 13, 30, 72 PMUs on 30/57/118/300, and of the first 50
placements 47, 4, 39, 0 pass the rank test. Too many where groups
overlap (36, 37, 40 on case57, each group wants its own count), too few
where a bus covered twice stands in for an uncovered one. His letter
only shows case14, so this is my reading of it carried over, not a
claim about his method on those cases.

Run time 3.5 min, up from 2, mostly the rank checks on case300.

## 2026-12-20

Branch outages and a lost PMU in the placement integer program, the
last placement items that were case14 brute force only. Outages: each
outage net adds its own A x >= 1 rows, and with zero injections its
own z block, because which equation serves which bus can change once a
branch is open. Lost PMU: A x >= 2, which on the topological rule is
exactly "still covered with any one PMU gone". With zero injections
that isn't enough (a bus seen twice by PMUs still needs the matching
to hold with each PMU removed), so redundancy > 1 with ZI raises.

Checked against brute force on case14 first, all exact:

- outages, no ZI: 7 PMUs, the same 6 placements as robust_placements
- outages, ZI: 7 PMUs, the same 20
- lost PMU, no ZI: 9 PMUs, the same 8 as pmu_loss_placements
- both, no ZI: all 14 buses, the one placement brute force gives

Breaks tried: building only the base net's rows (3 tests fail), A x >=
1 in place of redundancy (loss test fails), z only for the base net
(ZI outage test fails, gives the 6 no-ZI sets). 4 new tests.

First run on all five cases died for memory on case300: 411 branches,
322 outages that keep it connected, each with about 280 z columns, as
dense rows. Switched the constraint matrices to scipy sparse. Also
outage_cases now takes solve=False: the program reads only
in_service, and 6 of the case57 outages have no power flow solution
at the base load, which raised LoadflowNotConverged. One more test
(same outage list and same program either way on case14), 123 now.

placement_ilp_n1.py, fewest current PMUs:

| case | outages | base | PMU loss | branch outage | with ZI | both |
|---|---|---|---|---|---|---|
| IEEE 14 | 19 | 4 | 9 | 7 | 7 | 14 |
| IEEE 30 | 38 | 10 | 21 | 15 | 10 | 30 |
| IEEE 57 | 79 | 17 | 33 | 27 | 18 | 55 |
| IEEE 118 | 177 | 32 | 68 | 55 | 52 | 111 |
| IEEE 300 | 322 | 87 | 202 | 120 | 94 | 272 |

Solves 0.01-0.8 s, 3.5 s for case300 outages with ZI. Rank test on
the AC Jacobian: each PMU loss placement still pins every state with
any one PMU dropped (base power flow), and each branch outage
placement pins every state in every outage that converges (73 of 79 on
case57, 306 of 322 on case300, all on the rest).

The ZI help with outages is uneven: none on case14, 15 -> 10 on
case30, 27 -> 18 on case57, only 55 -> 52 on case118 (8 ZI buses
there). Both at once is every bus on 14 and 30, for the two-link bus
reason in the case14 write-up.

Sources: Krishna and Rosalina (EJEE 19, 2017, 357-366, iieta copy)
use the same A x >= 2 for a lost PMU, but only report it with zero
injections, which this doesn't do, and their case57 list has 28 buses
under a count of 26. Aminifar et al. (TPWRS 25(1), 2010) have the full
table (Table IV) but the readable copy shows it as an image only, and
they use zero injections in every column. So the larger counts are
ours, backed by the rank checks above, not by a published table.

Run time about 2 min 45 s, mostly the rank checks on case300.

## 2026-12-21

A lost PMU with zero injections in the placement integer program, the
one placement case left as case14 brute force. A x >= 2 does not do
it: a bus seen by two PMUs is fine, but a bus that leans on a zero
injection equation needs the matching to still work once some PMU is
gone, and that is a different matching per lost PMU. So for each bus j
the program gets a copy of the coverage rows with column j zeroed, plus
its own z block and its own at-most-once rows. Written for every j, not
only chosen buses: with x_j = 0 that copy is the same as the base
block, so it costs nothing in the answer, only in size (n_buses copies
of z). Losing two PMUs with ZI would need a copy per pair, so
redundancy > 2 with ZI still raises.

case14 against brute force, both exact:

- lost PMU, ZI: 7 PMUs, the same 4 sets as pmu_loss_placements. Patel
  et al.'s published set (2, 4, 5, 6, 9, 10, 13) is one of them.
- lost PMU and branch outage, ZI: 13 PMUs, the same 2 sets (all but
  bus 7 or bus 8).

Breaks tried: no per-bus copies, so A x >= 2 with the base z: 8 PMUs,
test fails. Copies without column j zeroed: 3 PMUs, the base answer,
test fails. Test count 123 -> 124 (the old "refuses redundancy with
ZI" test is now one for redundancy 3).

placement_ilp_n1.py with the new column, fewest current PMUs for a lost
PMU:

| case | no ZI | ZI | ZI buses |
|---|---|---|---|
| IEEE 14 | 9 | 7 | 1 |
| IEEE 30 | 21 | 14 | 6 |
| IEEE 57 | 33 | 22 | 15 |
| IEEE 118 | 68 | 63 | 8 |
| IEEE 300 | 202 | 158 | 61 |

Rank test on the AC Jacobian with the ZI rows: each first placement
still pins every state with any one PMU dropped. As a check that the
test can say no, the base ZI placement on case14 (2, 6, 9 in IEEE
numbers) fails it, and the 7-PMU ZI set fails it without the ZI rows.

Solve times: case300 with ZI 11 s alone, 13 s inside the full script;
the rest under half a second. The script is now about 4 min 40 s (was
2 min 45 s); case300 outage-with-ZI solve went from 3.5 s to 7.5 s in
this run with nothing changed on that path, so that one moves with load
on the machine.

As with the outage counts, the larger numbers are ours only. Krishna
and Rosalina (2017) report a lost PMU with ZI but their case57 list
doesn't match their own count (noted 2026-12-20), so I haven't compared
against it.

Not done: outages and a lost PMU together with ZI on the larger cases.
That is outages x buses copies of z, about 21000 on case118 and 97000 on
case300, so it's left to case14.

## 2026-12-22

One lost current channel: the PMU keeps its voltage phasor and its other
currents. It was on the limits list as not modelled. No zero injections in
the integer program: 2 x_i + sum_j n_ij x_j >= 2, n_ij counting parallel
circuits.

experiments/placement_channel_loss.py, case14 placements that pin every
state after any one channel is lost:

```
PMUs         4    5    6    7    8    9
without ZI   0    0    0    2   44  161
with ZI      0    0    0   20  154  364
```

The two are {1, 3, 6, 8, 9, 10, 13} and {1, 3, 6, 8, 9, 11, 13}, the ones
with a PMU on bus 8 among the six that cover every branch outage. The
other four have it on bus 7 and see bus 8 through one current. The outage
sweep never tests that, because opening 7-8 islands bus 8. With ZI all 20
outage sets survive a lost channel too.

{2, 6, 9} + ZI loses states on 8 of its 12 channels: 1-2, 2-3, the three
from bus 6 to 11, 12 and 13, 9-10, 9-14 and 7-9. Same 8 branches as in the
outage sweep.

Fewest PMUs, no ZI:

| case | base | branch outage | lost channel | lost PMU | branches that split the network |
|---|---|---|---|---|---|
| IEEE 14 | 4 | 7 | 7 | 9 | 1 |
| IEEE 30 | 10 | 15 | 16 | 21 | 3 |
| IEEE 57 | 17 | 27 | 28 | 33 | 1 |
| IEEE 118 | 32 | 55 | 59 | 68 | 9 |
| IEEE 300 | 87 | 120 | 167 | 202 | 89 |

Solving the outage program with the splitting branches put back in gives
the lost channel count on all five, so those branches are the whole
difference.

First try at the rank check did a null space per channel, about 2 s each
on case118 with 210 channels. Now one QR: without rows D the matrix keeps
full column rank when I - Q_D Q_D' is nonsingular. Smallest eigenvalue on
the placements above and on the base ones: at most 2e-15 for a channel
that matters, at least 3.8e-7 (case300) for one that doesn't, so PIN_TOL =
1e-8 separates them, with less room on case300 than on the rest (9e-3 on
case14). A test checks it against the null space per channel on case14.

Breaks tried: no weight 2 on the own PMU, parallel circuits counted once
(only the doubled 7-8 transformer test sees that), and no channels
checked. All fail.

Not done: ZI in the integer program for a lost channel (a z block per
channel), and a lost voltage phasor with the currents kept.

## 2026-12-23

Detection rates at other loads, which was on the limits list as not run.
Before sweeping I wrote down what the linear model says (gridbad.rates).
With r = S e and an error of k sd on meter i:

- J is noncentral chi-square, m - n dof, noncentrality k^2 S_ii;
- the meter's own r_N moves by k sqrt(S_ii), variance still 1.

Against the 2026-11-21 table (base load, measured in brackets):

```
                           k = 2        k = 4        k = 6        k = 8       k = 10
P injection, bus 4   chi2  0.06 (0.06)  0.12 (0.08)  0.24 (0.17)  0.47 (0.47)  0.74 (0.72)
                     LNR   0.01 (0.04)  0.10 (0.17)  0.41 (0.47)  0.80 (0.81)  0.97 (0.95)
Q flow, line 2-3     chi2  0.10 (0.06)  0.34 (0.29)  0.79 (0.73)  0.99 (0.96)  1.00 (1.00)
                     LNR   0.06 (0.07)  0.61 (0.56)  0.98 (0.97)  1.00 (1.00)  1.00 (1.00)
V magnitude, bus 14  chi2  0.09 (0.04)  0.32 (0.30)  0.77 (0.79)  0.98 (0.98)  1.00 (1.00)
                     LNR   0.05 (0.06)  0.58 (0.64)  0.98 (0.98)  1.00 (1.00)  1.00 (1.00)
```

The LNR prediction only counts the bad meter's own residual, so it is low
on bus 4 at small k, where some other residual can fire first. The
measured chi-square rates used 74.1 as the threshold and the prediction
73.3, which is part of why they sit a bit under it.

The error flagged half the time goes as 1 / sqrt(S_ii) for both tests, so
chi-square needs 1.278 times what LNR needs on every meter. That explains
the lead from 2026-11-21: 0.278 x 3.70 = 1.0 sd on the flow and 0.278 x
6.44 = 1.8 sd on bus 4 (read off the sweep: 1.2 and 2).

experiments/detection_load.py, chi-square / LNR error in sd flagged half
the time, and the largest change over all 82 meters:

```
scale   P inj, bus 4   Q flow 2-3    |V| bus 14   largest change
 0.50    8.26 / 6.46   4.74 / 3.70   4.81 / 3.76   +1.5% P bus 3
 0.75    8.25 / 6.45   4.73 / 3.70   4.82 / 3.77   +0.8% P bus 3
 1.00    8.23 / 6.44   4.73 / 3.70   4.82 / 3.77   -
 1.25    8.22 / 6.43   4.73 / 3.70   4.83 / 3.78   -0.8% P bus 3
 1.50    8.21 / 6.42   4.73 / 3.70   4.84 / 3.79   +1.8% Q bus 3
 2.00    8.17 / 6.39   4.74 / 3.71   4.86 / 3.80   +4.2% Q bus 3
```

Hardest meters at the base load are all injections at well connected
buses: P 4 (S_ii 0.282), Q 4, P 6, P 2, Q 6, P 9 (0.318).

Estimator check with those errors, 200 draws, same noise at each scale.
Flagged, chi-square / LNR, 0.5 predicted (0.49 to 0.51 at scale 2):

```
scale   no error      P inj, bus 4   Q flow 2-3    |V| bus 14
 0.5    0.04 / 0.04   0.46 / 0.52    0.47 / 0.54   0.47 / 0.52
 1      0.04 / 0.04   0.47 / 0.56    0.48 / 0.56   0.47 / 0.52
 2      0.04 / 0.04   0.48 / 0.56    0.47 / 0.55   0.46 / 0.50
```

Every 95% interval (about +-0.07) contains the prediction.

A 40-draw run took 84 s, over half of it in create_measurement.
Loading the table once per scale and writing only the values in gives the
same counts in 42 s; the 200-draw run takes 2 min 25 s on four processes.

Not done: loads that change shape rather than scale, and meter noise that
grows with the reading.

## 2026-12-24

Meter noise that grows with the reading, left over from yesterday. P and Q
meters get a std dev of sqrt(1 + (p z)^2) MW, |V| stays at 0.004 pu. The
1 MW floor is there because case14 has injections that read zero. No
instrument spec found for p. Cooper, Bretas, Meyn and Bretas
(arXiv:2212.09987, section III) take 1% of the reading as the usual
practice, so p runs from 0 to 5%.

With the right weights nothing new happens. The interesting case is an
estimator that still assumes 1 MW. r = S e holds for any weights, so
cov(r) = S R_true S^T gives the mean of J and the spread of each r_N, and
the flag rates come from 50000 draws of S e
(experiments/detection_noise.py, flat weights, no bad data):

```
scale   p      mean J   chi-square     LNR   thresholds for 5%
  0.5  0.0%      55.0      0.050     0.048     73.3 / 3.41
  0.5  0.5%      55.4      0.054     0.050     73.8 / 3.42
  0.5  1.0%      56.7      0.070     0.066     75.5 / 3.51
  0.5  2.0%      61.8      0.175     0.198     84.4 / 4.34
  0.5  3.0%      70.3      0.370     0.403    101.9 / 5.88
  0.5  5.0%      97.6      0.764     0.754    166.8 / 9.32
  1.0  0.0%      55.0      0.050     0.050     73.3 / 3.42
  1.0  0.5%      56.7      0.072     0.069     75.6 / 3.52
  1.0  1.0%      61.9      0.176     0.203     84.6 / 4.38
  1.0  2.0%      82.7      0.589     0.612    131.3 / 7.75
  1.0  3.0%     117.4      0.869     0.858    217.6 / 11.35
  1.0  5.0%     228.3      0.992     0.986    488.8 / 18.58
  2.0  0.0%      55.0      0.050     0.049     73.3 / 3.42
  2.0  0.5%      63.1      0.204     0.233     86.8 / 4.63
  2.0  1.0%      87.4      0.648     0.653    142.2 / 8.30
  2.0  2.0%     184.7      0.981     0.967    386.7 / 16.28
  2.0  3.0%     346.8      0.999     0.998    793.8 / 24.19
  2.0  5.0%     865.6      1.000     1.000   2086.8 / 40.07
```

Std dev of r_N at p = 2%, base load: P bus 1 3.76, P line 1-2 3.53, P bus 2
1.99, P line 1-5 1.97, P bus 3 1.82. So it is the slack bus and the line
out of it that set the LNR threshold for everyone.

LNR error flagged half the time once both weightings give 5% false alarms,
flat / true weights, base load:

```
   p    P inj, bus 4 (MW)   Q flow 2-3 (Mvar)   |V| bus 14 (1e-3 pu)   median ratio
 0.5%       6.6 / 6.7           3.8 / 3.7            15.5 / 15.1           1.03
 1.0%       8.2 / 7.3           4.7 / 3.7            19.3 / 15.1           1.27
 2.0%      14.6 / 9.0           8.4 / 3.7            34.2 / 15.1           2.23
 3.0%      21.4 / 11.0         12.3 / 3.8            50.1 / 15.1           3.22
 5.0%      35.0 / 15.4         20.1 / 3.9            82.0 / 15.2           5.06
```

From 2% up only P bus 1 and P line 1-2 need less with flat weights
(ratio 0.65), because those weights trust them too much.

```
estimator, 200 clean draws, seed 0: flagged (95% interval)
p = 2%, scale 1.0; flat predicted 0.59 / 0.61
  flat     chi-square 0.63 (0.56-0.69), LNR 0.70 (0.63-0.76)
  true     chi-square 0.04 (0.02-0.08), LNR 0.04 (0.02-0.08)
  reading  chi-square 0.04 (0.02-0.07), LNR 0.04 (0.02-0.07)
p = 2%, scale 2.0; flat predicted 0.98 / 0.97
  flat     chi-square 0.97 (0.94-0.99), LNR 0.96 (0.93-0.98)
  true     chi-square 0.04 (0.02-0.08), LNR 0.04 (0.02-0.08)
  reading  chi-square 0.04 (0.02-0.08), LNR 0.04 (0.02-0.08)
p = 5%, scale 1.0; flat predicted 0.99 / 0.99
  flat     chi-square 0.99 (0.96-1.00), LNR 0.98 (0.95-0.99)
  true     chi-square 0.04 (0.02-0.07), LNR 0.04 (0.02-0.07)
  reading  chi-square 0.04 (0.02-0.07), LNR 0.03 (0.01-0.06)
```

Flat LNR at 2% and scale 1 came out at 0.70 with 0.61 predicted, outside
the interval. Reran that case with 1000 draws and seed 1: chi-square 0.58
(0.55-0.61), LNR 0.61 (0.58-0.64), so the first one was the draw and not
the linear model.

"reading" weights use the noisy value in the formula and do as well as the
true ones.

Not done: errors run through the estimator with this noise (only the clean
rates were), and loads that change shape.

## 2026-12-25

Gross errors with the noise that grows with the reading, the part that was
not done yesterday (experiments/detection_noise_errors.py). Four meters,
each with the error LNR flags half the time under the true weights and with
twice that, both signs. Flat weights use the raised thresholds (131.0 / 7.75
at p = 2%), so all three weightings give 5% false alarms on clean data.

LNR flag rate / LNR fires and points at the bad meter, from 20000 draws of
r = S e. "up" is the sign that makes |z| larger:

```
                                       flat         true       reading
p = 2%
P inj, bus 4     1 x (9.0 MW)   up   0.08 / 0.02  0.54 / 0.48  0.51 / 0.45
                                down 0.08 / 0.02  0.54 / 0.48  0.57 / 0.51
Q flow 2-3       2 x (7.5 Mvar) up   0.25 / 0.20  1.00 / 1.00  1.00 / 1.00
|V| bus 14       2 x (0.030 pu) up   0.22 / 0.18  1.00 / 1.00  1.00 / 1.00
P flow 1-2       1 x (12.4 MW)  up   0.78 / 0.75  0.53 / 0.48  0.46 / 0.40
                                down 0.78 / 0.75  0.54 / 0.48  0.62 / 0.57
p = 5%
P inj, bus 4     1 x (15.4 MW)  up   0.05 / 0.00  0.54 / 0.48  0.41 / 0.35
                                down 0.05 / 0.00  0.55 / 0.48  0.64 / 0.58
Q flow 2-3       2 x (7.8 Mvar) up   0.05 / 0.00  1.00 / 1.00  1.00 / 1.00
P flow 1-2       1 x (28.4 MW)  up   0.74 / 0.71  0.53 / 0.48  0.33 / 0.28
                                down 0.73 / 0.71  0.53 / 0.48  0.73 / 0.69
```

Flat weights with raised thresholds are no way out. At p = 5% an error of
7.8 Mvar on the line 2-3 flow, or 0.030 pu on |V| at bus 14, is flagged no
more often than clean data (0.05), and the true weights catch both every
time. The exception is the P flow on line 1-2, as yesterday's ratio of 0.65
said.

New: weights from the reading are not symmetric in the sign of the error.
An error that raises |z| also raises the std dev computed from it, so the
meter hides part of its own error; one that lowers |z| gets more weight.
The meter with the largest reading shows it most (line 1-2, 157 MW: 0.33 up
against 0.73 down at p = 5%), and |V| hardly at all, since its weight is
fixed. At twice the half-rate size LNR with these weights is back to 0.99
or more for all four meters, but chi-square is still at 0.72 for line 1-2 up at p = 5% (0.96 with
the true weights).

Estimator check at p = 2%, 200 draws, seed 0, all 16 errors and three
weightings: 8 of the 144 intervals (chi-square, LNR, LNR on the bad meter)
miss the predicted rate, about what 95% intervals should do. The sign
effect is small at 2%: line 1-2 with weights from the reading gave LNR 0.48
(0.42-0.55) up and 0.56 (0.49-0.62) down, which overlap, so for that the
evidence is the linear model. p = 5% was not run through the estimator with
errors.

Not done: weights from a filtered or forecast value instead of the raw
reading, which would take the error out of its own weight.

## 2026-12-26

Weights from something better than the raw reading, left over from
yesterday (experiments/detection_noise_weights.py). p = 5%, one meter with
the error LNR flags half the time under the true weights. "fitted" puts
h(x_hat) of a first estimate in the std dev formula and estimates again.
"forecast s" uses the values at s times the load and generation. Textbook
thresholds throughout, 73.3 / 3.42.

LNR flag rate up / down, 20000 draws of r = S e, and S_ii with the true
weights:

```
                          S_ii   true         reading      fitted       fc 0.9       fc 1.1
P flow 1-2    (28.4 MW)   0.91   0.54 / 0.53  0.33 / 0.73  0.52 / 0.57  0.67 / 0.67  0.38 / 0.39
P inj, bus 4  (15.4 MW)   0.33   0.55 / 0.54  0.42 / 0.64  0.47 / 0.64  0.65 / 0.65  0.44 / 0.44
Q flow 2-3    (3.9 Mvar)  0.79   0.53 / 0.53  0.48 / 0.55  0.52 / 0.54  0.56 / 0.56  0.51 / 0.50
|V| bus 14    (0.015 pu)  0.81   0.53 / 0.53  0.53 / 0.53  0.53 / 0.52  0.55 / 0.54  0.52 / 0.52
```

The fit keeps (1 - S_ii) of the error on its own meter, so the fitted value
is clean on line 1-2 and still two thirds wrong on the bus 4 injection. A
second and fifth pass give the same rates to within 0.01.

A forecast is blind to the error but pays for its own:

```
clean draws       chi-square   LNR
forecast 0.8         0.17      0.12
forecast 0.9         0.09      0.07
forecast 1.1         0.03      0.03
forecast 1.2         0.01      0.03
```

So the higher detection with forecast 0.9 is partly a lower threshold in
disguise. The forecast here is off by one factor everywhere, which no real
one is.

```
estimator, 200 draws, seed 0, LNR (95% interval)
                       up                 down
P flow 1-2   true      0.55 (0.48-0.61)   0.52 (0.45-0.58)
             reading   0.35 (0.29-0.42)   0.65 (0.58-0.71)
             fitted    0.55 (0.48-0.62)   0.54 (0.47-0.61)
P inj, bus 4 true      0.47 (0.40-0.54)   0.59 (0.52-0.66)
             reading   0.41 (0.34-0.48)   0.64 (0.57-0.70)
             fitted    0.42 (0.35-0.49)   0.64 (0.57-0.70)
```

3 of 70 intervals miss the prediction. Clean draws with fitted weights:
chi-square 0.04 (0.02-0.07), LNR 0.03 (0.01-0.06). This also covers
errors at p = 5% through the estimator, which yesterday only had at 2%.

First run had the fitted weights at 0.32 on bus 4 up, with 0.48 predicted.
z holds bus injections as generation and the measurement table as load, so
r has to change sign on those rows before it is taken off the reading. The
unit test only looked at line flows and |V|; it now checks every P
injection against the sum of the branch flows.

Not done: weights that leave each meter's own reading out (the value the
other meters predict, z_i - r_i / S_ii), which should fix bus 4 too.

## 2026-12-27

Weights from the value the other meters predict, z_i - r_i / S_ii, the item
left over from yesterday. Same script (detection_noise_weights.py), same
errors and p = 5%, one more row called "left out". It comes from the same
first estimate as the fitted value, so it costs nothing extra.

LNR flag rate up / down, 20000 draws of r = S e:

```
                          true         reading      fitted       left out
P flow 1-2    (28.4 MW)   0.53 / 0.53  0.33 / 0.73  0.51 / 0.56  0.54 / 0.53
P inj, bus 4  (15.4 MW)   0.54 / 0.54  0.42 / 0.64  0.48 / 0.63  0.55 / 0.55
Q flow 2-3    (3.9 Mvar)  0.53 / 0.54  0.48 / 0.55  0.53 / 0.54  0.53 / 0.53
|V| bus 14    (0.015 pu)  0.53 / 0.52  0.53 / 0.52  0.53 / 0.53  0.53 / 0.52
```

That fixes bus 4, which the fitted value could not. Clean draws stay at 0.05
for both tests, and a second or fifth pass changes nothing.

I expected trouble from the neighbours, because the bad meter helps predict
them. In a one-off check on the noise-free linear model the line 1-2 error
moves the std dev of the P injection at bus 2 by -22%, the most of any
meter, against about 1% at most with the fitted value. The meter
in error keeps its own weight right, and that seems to be what counts: the
rates stay within 0.01 of the true weights.

The predicted value is noisier than the reading where S_ii is low: 3.7 MW
against 2.6 MW on bus 4 (S_ii 0.33). Through sqrt(1 + (0.05 z)^2) that is
only about 7% on the std dev.

```
estimator, 200 draws, seed 0, LNR (95% interval)
                       up                 down
P flow 1-2   true      0.55 (0.48-0.61)   0.52 (0.45-0.58)
             left out  0.54 (0.47-0.61)   0.51 (0.44-0.58)
P inj, bus 4 true      0.47 (0.40-0.54)   0.59 (0.52-0.66)
             left out  0.47 (0.40-0.53)   0.56 (0.49-0.63)
```

Clean draws in the estimator: 0.03 (0.01-0.06) for both tests. 4 of 84
intervals miss the prediction.

Not done: two bad meters at once, where each error is in the prediction for
the other.

## 2026-12-28

Two bad meters at once (experiments/detection_noise_pairs.py), the item
left over from yesterday. All 3321 pairs of the 82 meters, four sign
combinations each, p = 5%. Each error is the one LNR flags half the time on
its own, then twice that. 1000 draws of r = S e per case, the same noise in
all of them.

LNR flag rate minus the rate with the true weights:

```
              1 to 99%         min     max     off by over 0.05
reading       -0.18 to +0.12   -0.26   +0.20   41.0%
left out      -0.04 to +0.04   -0.18   +0.18    1.0%
```

At twice the size nearly everything is flagged whatever the weights: 0.0%
and 0.1% of cases are off by over 0.05.

So the left-out weights hold for nearly all pairs. Four of the six worst
are injections at the two ends of one branch. With 20000 draws, and the meter the
largest residual sits on most:

```
                          true   reading   left out
P bus 4 up, P bus 5 down  0.51   0.47      0.33       P line 4-5
P bus 4 down, P bus 5 up  0.53   0.56      0.71       P line 4-5
Q bus 1, Q bus 2 up       0.55   0.45      0.39       Q line 1-2
Q bus 1, Q bus 2 down     0.54   0.62      0.69       Q line 1-2
```

The two errors together look like one error on the line between the buses,
and that good meter gets the largest residual, not either bad one. Both
errors are in its left-out value too. For P buses 4 and 5 (up, down) that
raises its std dev by 17% (one-off check), which hides the one residual that
would have fired. With the signs flipped it lowers it instead. A second pass
of the left-out weights gives 0.32, so repeating does not help.

LNR names one of the two bad meters in only 0.03 to 0.07 of draws there, and
in 0.04 to 0.06 with the true weights. That is the test, not the weights.

Estimator, 200 draws, seed 0: left out 0.34 (0.27-0.40) and 0.69 (0.62-0.75)
on the bus 4 and 5 pair, 0.35 (0.29-0.42) and 0.66 (0.59-0.72) on the Q pair.
3 of 36 intervals miss the prediction.

The first version of the scan ran for over 10 minutes without finishing: four
processes with four BLAS threads each. One thread per process takes it to 3.

Not done: removing the flagged meter and carrying on, so what this does to
identification is open.

## 2026-12-30

Carried on after the first flag with two bad meters
(experiments/detection_noise_identify.py), the item left over from the 28th:
remove the largest normalised residual, test again, stop below 3.42.
`lnr_identify` has a `weigh` argument for this, so the left-out weights can
be computed again from the meters still in. "Frozen" computes them once with
all 82 in.

p = 5%, 200 draws of the linear model per case. The pairs are the P or Q
injections at the two ends of each of the 20 branches (40 pairs, all signs)
and 100 other pairs drawn at random. Share of draws in which exactly the two
bad meters are removed, against the error in multiples of the half-rate one:

```
                       true   reading   frozen   left out
ends, same sign    2   0.93   0.91      0.93     0.93
                   4   0.95   0.94      0.94     0.95
                   8   0.95   0.94      0.94     0.95
ends, opposite     2   0.46   0.50      0.47     0.47
                   4   0.41   0.60      0.49     0.49
                   8   0.35   0.72      0.50     0.51
other pairs        2   0.96   0.95      0.96     0.96
                   4   0.96   0.95      0.96     0.96
                   8   0.96   0.95      0.95     0.96
```

The sign is that of the error in MW or Mvar as load, not up or down. An error
of +d at one end and -d at the other is what a wrong flow on the branch would
do to the two injections, so the flow meter between them takes the blame. The
average hides a split: at 4 times the size, 37 of the 80 opposite cases are
below one half with the left-out weights, and most of the rest are fine.

Computing the weights again after each removal hardly helps: frozen and left
out are within 0.02 of each other in all three outcomes. The true weights are
the worst on opposite signs, more so as the error grows, and the weights from
the reading are the best there, which surprised me. Probably a large error inflates its own std dev
(77 MW on a 5% meter adds 3.9 MW), so that meter pulls the estimate less and
the flow meter's residual stays smaller. I have not tested that separately.

It is not a rule for each pair. 5000 draws at 4 times the size, share with a
bad meter left in, and the same in the estimator (100 draws, seed 0):

```
                              linear   estimator (95% interval)
P bus 4 up, 5 down  true      0.84     0.79 (0.70-0.86)
                    reading   0.96     0.95 (0.89-0.98)
                    frozen    0.88     0.88 (0.80-0.93)
                    left out  0.91     0.88 (0.80-0.93)
Q bus 1, 2 up       true      0.57     0.57 (0.47-0.66)
                    reading   0.87     0.85 (0.77-0.91)
                    frozen    0.65     0.69 (0.59-0.77)
                    left out  0.76     0.72 (0.63-0.80)
```

On both the good line meter is removed in every draw, so none of the four
gets the pair right. With both errors up on buses 4 and 5 all four do, in
0.94 or more. 0 of 36 intervals miss the prediction.

That count was 6 at first. `wilson_interval` gave a lower limit of 3e-18 for
0 of 100, above a predicted rate of exactly 0. It returns 0 now. The older
scripts compare flag rates, which are never 0 here, so their counts stand.

Not done: hti_identify on the opposite-sign pairs. It estimates the suspect
errors together, so it may do better there.

## 2026-12-30, HTI on the same pairs

hti_identify on the pairs from this morning (experiments/detection_noise_hti.py).
Same p = 5%, left-out weights computed once, suspects from r_N > 2. Clearing at
3.42 ("HTI"), or with the threshold set per suspect for a 1% chance of missing
40 sd ("HTI-b"). On 1000 clean draws all three take out a meter in 0.04.

Share of draws in which exactly the two bad meters are removed, and in brackets
the share with a bad meter left in:

```
                       LNR           HTI           HTI-b
ends, same sign    2   0.90 (0.04)   0.74 (0.22)   0.79 (0.16)
                   4   0.94 (0.01)   0.79 (0.16)   0.91 (0.04)
                   8   0.95 (0.02)   0.79 (0.18)   0.96 (0.00)
ends, opposite     2   0.47 (0.44)   0.75 (0.21)   0.77 (0.19)
                   4   0.49 (0.24)   0.77 (0.19)   0.86 (0.09)
                   8   0.52 (0.10)   0.76 (0.20)   0.90 (0.06)
other pairs        2   0.95 (0.01)   0.87 (0.09)   0.89 (0.07)
                   4   0.95 (0.00)   0.86 (0.09)   0.93 (0.03)
                   8   0.95 (0.00)   0.85 (0.10)   0.95 (0.00)
```

So the joint estimate does fix the opposite-sign pairs, but not for free. The
fixed level is worse than LNR on everything else, and a bigger error does not
help it. HTI-b catches up with LNR there at 8 times the half-rate error and is
behind it at 2.

At the fixed level the misses are mostly from clearing. A bad meter was never
a suspect in 0.04 to 0.06 of draws on the opposite signs and in under 0.005
elsewhere. For HTI-b at 8 times the size that is all of what is left. One
draw through the estimator (seed 7, one-off, 60 MW up on bus 4 and down on bus
5) shows how: with 10 suspects the bus 5 error comes out as 18 MW with a std
dev of 19, ratio 0.9, so the fixed level clears it first and ends up removing
lines 4-5 and 2-5. Its 40 sd threshold is 0, so HTI-b keeps it, clears the
lines instead and removes the two bad meters. The suspects at r_N > 2 include
many good meters around the pair, and each one makes the estimates looser.

Estimator, 100 draws, 4 times the half-rate error, exactly the two removed:

```
                    HTI                HTI-b
P bus 4 up, 5 down  0.81 (0.72-0.87)   0.83 (0.74-0.89)
P bus 4 up, 5 up    0.73 (0.64-0.81)   0.92 (0.85-0.96)
Q bus 1, 2 up       0.84 (0.76-0.90)   0.86 (0.78-0.91)
```

LNR never gets the first and the last one right. The linear model removes the
same meters as the estimator in 98 to 100 of the 100 draws on three of the six
rows, but in 83 to 85 on both rows of the first pair and on HTI with both up.
The errors there are about 60 MW, so the linear model is a stretch, and a
suspect close to its threshold changes everything cleared after it. Have not
looked at which of the two it is.

The first run used the same 50 noise draws for every pair, as this morning's
script does with 200. That put LNR on the other pairs at 0.99 instead of 0.95:
averaging over 400 cases does nothing for noise they all share. Every case now
has its own draws, and the LNR column is within 0.03 of this morning's.

Not done: LNR first and HTI only when the first meter out is a flow between two
suspects, which might keep the best of both. Three bad meters.

## 2026-12-31

Looked at why the linear model and the estimator removed different meters in 15
to 17 of 100 draws on the bus 4 / bus 5 pair yesterday. The linear model was
linearised at the true state, and the errors are 62 and 59 MW.

Swapped the parts one at a time (one-off, same 100 draws, 4 times the half-rate
error). Draws in which the linear model removes the same meters as the
estimator:

```
                                      4 up, 5 down    4 up, 5 up
                                      HTI   HTI-b     HTI   HTI-b
H, residuals from the true state       83    85        85    100
std devs from the estimator            81    83        85    100
H from the estimator                   95    97        82     99
H and residuals at the shifted state   98    98        97    100
```

So the weights are not it, and with opposite signs it is nearly all H. At the
true state bus 5 or bus 4 is missing from the suspects in 22 draws, in the
estimator in 10. With both errors up a new H is not enough, and the part of h
that is not linear matters too: r_N is off by 1.2 on the worst meter (median
over draws), 0.17 with both corrected.

Closeness to a threshold is the other half. Adding noise of 0.05 sd to the
readings changes what the linear model removes at the fixed level in 9 of 100
draws with opposite signs and 7 with the same, so small differences do get
through.

"Shifted state" is where the estimate goes with the two errors and no noise.
detection_noise_hti.py now estimates that once per case and linearises there
(`shifted_model`). My first version read the units of H off the wrong std devs
and agreed in only 67 and 59 draws on this pair at the fixed level and 71 and
80 for HTI-b, which is how I found it.

The table from yesterday, HTI columns again, exactly the two removed and in
brackets a bad meter left in (LNR has not changed, it is still taken at the
true state because every removal moves the estimate):

```
                       LNR           HTI           HTI-b
ends, same sign    2   0.90 (0.04)   0.74 (0.21)   0.79 (0.16)
                   4   0.94 (0.01)   0.80 (0.16)   0.91 (0.03)
                   8   0.95 (0.02)   0.75 (0.19)   0.92 (0.00)
ends, opposite     2   0.47 (0.44)   0.75 (0.22)   0.77 (0.19)
                   4   0.49 (0.24)   0.77 (0.19)   0.86 (0.09)
                   8   0.52 (0.10)   0.72 (0.23)   0.87 (0.06)
other pairs        2   0.95 (0.01)   0.87 (0.09)   0.89 (0.07)
                   4   0.95 (0.00)   0.86 (0.10)   0.93 (0.02)
                   8   0.95 (0.00)   0.84 (0.11)   0.94 (0.00)
```

At 2 and 4 times nothing moves by more than 0.01. At 8 times HTI loses up to
0.04, so HTI-b stays a little behind LNR on the same signs there instead of
catching up.

Not done: 8 times the size in the estimator. The LNR column is only checked at
4 times.

## 2027-01-01

LNR first and HTI only when LNR removes a flow between two suspects, the idea
from 30 December (experiments/detection_noise_switch.py). If LNR takes out a P
or Q flow meter and the injections of the same kind at both of its ends have
r_N > 2 in the first estimate, its answer is thrown away and HTI-b starts from
all 82 meters. Any removed flow counts, whether it went first or later.

Same cases and noise as on the 30th. Added a group where this could do harm:
the flow meter itself is bad and so is the injection at one end, 80 pairs.
Exactly the two removed, in brackets a bad meter left in, and the share of
draws that switched:

```
                       LNR           HTI-b         switch        switched
ends, same sign    2   0.90 (0.04)   0.79 (0.16)   0.93 (0.01)   0.04
                   4   0.94 (0.01)   0.91 (0.03)   0.95 (0.00)   0.02
                   8   0.95 (0.02)   0.92 (0.00)   0.96 (0.00)   0.02
ends, opposite     2   0.47 (0.44)   0.77 (0.19)   0.82 (0.14)   0.45
                   4   0.49 (0.24)   0.86 (0.09)   0.89 (0.07)   0.44
                   8   0.52 (0.10)   0.87 (0.06)   0.89 (0.04)   0.41
other pairs        2   0.95 (0.01)   0.89 (0.07)   0.93 (0.03)   0.33
                   4   0.95 (0.00)   0.93 (0.02)   0.94 (0.01)   0.62
                   8   0.95 (0.00)   0.94 (0.00)   0.95 (0.00)   0.68
flow and one end   2   0.66 (0.29)   0.78 (0.18)   0.67 (0.29)   0.36
                   4   0.69 (0.19)   0.88 (0.07)   0.82 (0.14)   0.62
                   8   0.69 (0.15)   0.89 (0.05)   0.86 (0.08)   0.73
```

On the first two groups the switch beats both. On the random pairs it gives up
0.02 to LNR at the smallest size. A clean draw loses a meter in 0.04 for all
three. It switches a lot on the random pairs, because a large error on a flow
makes both of its ends suspects, but HTI-b usually agrees with LNR there.

The new group is where it falls short, and LNR was worse there than I expected.
Split by sign (one-off, 40 draws, 4 times the half-rate error), LNR gets
exactly the two in 0.93 or 0.94 of draws for one sign and 0.48 or 0.44 for the
other. The bad sign is when the two errors agree with each other, for example
more flow out of a bus and more generation at it. Then the injection at the far
end looks wrong, and LNR removes that good meter in about half the draws. If it
never touches the flow, the switch is not made.

Estimator, 100 draws, 4 times the half-rate error, exactly the two removed:

```
                         LNR                HTI-b              switch             switched
P bus 4 up, 5 down       0.00 (0.00-0.04)   0.83 (0.74-0.89)   0.83 (0.74-0.89)    91
P bus 4 up, 5 up         0.90 (0.83-0.94)   0.92 (0.85-0.96)   0.90 (0.83-0.94)     0
Q bus 1, 2 up            0.00 (0.00-0.04)   0.86 (0.78-0.91)   0.86 (0.78-0.91)   100
P line 4-5, bus 5 up     0.90 (0.83-0.94)   0.91 (0.84-0.95)   0.91 (0.84-0.95)    97
```

Not done: switching when LNR removes any one of the three meters (flow and both
ends) and the other two are suspects. That would catch the far-end case, and
probably lose a little on the same signs, where HTI-b is behind.

## 2027-01-02

Tried the wider rule from yesterday. detection_noise_switch.py now has two
rules next to LNR and HTI-b: "flow" is yesterday's, and "any" also switches
when LNR removed one of the two end injections and the flow and the other
injection are the suspects. Same cases and noise, so the other three columns
have not moved. Exactly the two removed, and the share of draws in which "any"
switched:

```
                       LNR    HTI-b   flow   any    any switched
ends, same sign    2   0.90   0.79    0.93   0.79   0.97
                   4   0.94   0.91    0.95   0.91   1.00
                   8   0.95   0.92    0.96   0.92   1.00
ends, opposite     2   0.47   0.77    0.82   0.77   0.93
                   4   0.49   0.86    0.89   0.86   0.99
                   8   0.52   0.87    0.89   0.87   0.99
other pairs        2   0.95   0.89    0.93   0.89   0.66
                   4   0.95   0.93    0.94   0.93   0.92
                   8   0.95   0.94    0.95   0.94   0.95
flow and one end   2   0.66   0.78    0.67   0.77   0.77
                   4   0.69   0.88    0.82   0.88   0.97
                   8   0.69   0.89    0.86   0.89   0.99
```

It does not hold up. "any" is HTI-b with an LNR run in front: the two columns
agree to 0.01 everywhere, and in the figure the lines lie on top of each
other. When both end injections are bad and LNR takes them out, which is
right, the first one out already has the flow and the other end as suspects,
so the rule throws a good answer away. I had expected a small loss on the same
signs and got all of it (0.93 to 0.79 at twice the half-rate error).

What it was meant to catch does get caught. A new estimator case, P line 9-10
and P bus 10 both up, 4 times the half-rate error, 100 draws:

```
          bad left in        good removed       exactly the two
LNR       1.00 (0.96-1.00)   1.00 (0.96-1.00)   0.00 (0.00-0.04)
HTI-b     0.19 (0.13-0.28)   0.24 (0.17-0.33)   0.76 (0.67-0.83)
flow      0.99 (0.95-1.00)   0.99 (0.95-1.00)   0.01 (0.00-0.05)
any       0.19 (0.13-0.28)   0.24 (0.17-0.33)   0.76 (0.67-0.83)
```

On this pair LNR removes the good injection at bus 9. So the flow rule stays
the better of the two, with this hole in it.

Not done: switching when LNR removed one end and left the other end in. With
both ends bad and both removed that stays with LNR, so it might tell the two
situations apart.
