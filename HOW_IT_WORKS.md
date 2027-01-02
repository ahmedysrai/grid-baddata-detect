# How it works

## The problem

A control centre estimates the voltage at every bus from a few hundred
noisy meter readings, and checks the fit to catch meters that are wrong.
The usual checks look at the residual, the part of the readings the
estimate cannot explain. Liu, Ning and Reiter (ACM CCS 2009,
doi:10.1145/1653662.1653666) showed that an attacker who knows the network
model can change a chosen set of meters so that the residual does not move
at all. This repo reproduces that on the IEEE 14-bus case, measures how
well the two standard tests do against ordinary gross errors and against
the stealthy attack, and works out how few protected PMUs close the gap.

## Data flow

```
pandapower case14 power flow (the true state)
  -> 82 SCADA meters: |V|, P, Q at every bus, P, Q at one end of each branch
  -> Gaussian noise, one draw per trial           (gridbad.measurements)
  -> attack or gross error added to chosen meters (gridbad.attack)
  -> WLS estimate x_hat, residual r, J, H         (gridbad.wls)
  -> chi-square test on J, largest normalised residual test (gridbad.chi2,
     gridbad.residuals)
  -> flagged or not, counted over many draws      (experiments/)
```

The state is the 14 voltage magnitudes and 13 angles (the slack angle is
the reference), so n = 27. With m = 82 meters the residual has
m - n = 55 degrees of freedom.

## Methods, and why these ones

Estimation is pandapower's WLS, which minimises

$$J(x) = \sum_i \frac{(z_i - h_i(x))^2}{\sigma_i^2}.$$

gridbad.wls wraps it and pulls out the residual, the Jacobian H at the
estimate and h(x) itself, which the attack code needs. Using pandapower's
solver rather than writing one means the estimator is one many people
already use and check; a test checks that the noise-free estimate gives back the
power flow state (to 1e-8 pu; it actually comes out near 1e-11).

Bad data tests and identification, all standard:

- Chi-square: flag when J exceeds the 95% point of $\chi^2_{55}$ (73.3).
- Largest normalised residual (LNR): with $S = I - H G^{-1} H^T R^{-1}$
  and $G = H^T R^{-1} H$, the normalised residual is
  $r_i / (\sigma_i \sqrt{S_{ii}})$. Flag when the largest exceeds a
  threshold, and remove that meter and re-estimate to identify it.
- Hypothesis testing identification (HTI, Van Cutsem, Ribbens-Pavella
  and Mili, IEEE Trans. PAS, 1984): take the meters with $r_N > 2$ as
  suspects $s$ and estimate their errors together,
  $\hat e_s = S_{ss}^{-1} r_s$. With no bad data $\hat e_i$ has
  variance $(S_{ss}^{-1} R_s)_{ii}$; clear the suspect whose ratio to
  that is lowest while it is below 3, re-estimate the rest, and remove
  what is left. A meter whose pivot $(\sigma_i / \mathrm{sd}_i)^2$ is
  below 0.01 when it would join the suspects is left out (on stand-by).
  The fixed miss probability version (`error_size`) gives each suspect
  its own threshold $\nu_i = b \sigma_i / \mathrm{sd}_i - 2.33$, clipped
  to 0..3, so an error of $b$ sd is missed 1% of the time (Mili, Van
  Cutsem and Ribbens-Pavella, IEEE Trans. PAS, 1985, use $b = 40$).

LNR is there because J is a single number for all 82 meters and dilutes
an error on a meter the estimate absorbs. The bus 4 P injection has the
lowest $S_{ii}$ of the set, 0.282: only 28% of an error on it stays in its
own residual. At a threshold of 3, LNR fires on about 0.19 of clean draws
(82 residuals), so the comparison in detection_rate.py first calibrates
both thresholds to 5% false alarms on 1000 clean draws. That gave 74.1 for
J and 3.45 for LNR, close to the table value and to the Sidak value of
3.42 for 82 independent residuals. The attack experiments do the same on
500 clean draws of their own setup (with a PMU row, or with the bus 7
zero injection), since the table values assume the plain set; they came
out between 74.0 and 74.9 for J and 3.36 and 3.41 for LNR. Every rate is
printed with a 95% Wilson interval: with 50 draws a clean rate of 0.04
has an interval of 0.01 to 0.13, so small differences between rates
mean nothing.

The attack is the exact AC version, $a = h(\hat x + c) - h(\hat x)$,
alongside the linear $a = Hc$ from the paper. The linear one is only
stealthy to first order on an AC estimator. With the exact one, the
shifted state $\hat x + c$ gives back the clean residual vector exactly,
so the minimum of J on the attacked data is at most the clean J. It is not
exactly the new minimum, since $H$ at $\hat x + c$ differs from $H$ at
$\hat x$, and the normalised residuals use that new $H$, so the LNR side
of the claim rests on the runs rather than on this argument.

The defence is protected PMUs: meters the attacker cannot write. The
attacker can still use any $c$ with $H_{pmu} c = 0$, so a state is safe
only if no vector in the null space of $H_{pmu}$ moves it
(gridbad.placement). Bobba et al. (Workshop on Secure Control Systems,
2010) show for the DC model that protecting a basic measurement set is
necessary and sufficient. The null space test carries that idea over to
the AC Jacobian at one operating point. It is a first order check: an
exact AC attack needs $h_{pmu}(\hat x + c) = h_{pmu}(\hat x)$, which the
rank test does not show. Placements are found by brute force,
which is cheap on 14 buses (under 10 s for the whole experiment) and gives
every optimal placement rather than one.

A zero injection bus adds two constraints the attacker cannot touch:
P = Q = 0 there whatever the meters say. Bus 7 is the only one in case14.

The attacker's side of placement is how many meters an attack needs.
Sandberg, Teixeira and Johansson ("On Security Indices for State
Estimators in Power Networks", KTH, 2010) define the security index of
meter k as the fewest nonzero entries of $a = Hc$ with $a_k \ne 0$: the
number of meters an attacker must write to change meter k unseen. They
report bounds only; Hendrickx et al. (arXiv:1204.6174) show the problem
is NP-hard in general. gridbad.security solves it as a mixed integer
program with one binary per meter and a big-M bound, which takes about
0.1 s per meter on the DC and Q-V case14 sets, then solves the attack
again from the null space of the rows the MILP left at zero so that the count
belongs to an attack that exists. The big-M bound means a count is only
exact among attacks whose largest meter change is at most M times the
change on meter k; agreement between M = 1e3 and 1e4 does not rule out an
attack that needs more. brute_force_indices tries every set of up to a
few meters instead, with no bound, and security_index.py checks the MILP
against it up to 4 meters. Their four-bus example (Table I) is a
test. Other work on the same question, which I have not reproduced and know
only from the abstracts:
Kosut, Jia, Thomas and Tong (IEEE Trans. Smart Grid 2(4), 645-658, 2011)
find the smallest meter set that makes the grid unobservable with a
graph method and propose a likelihood ratio detector for smaller attacks;
Kim and Poor (IEEE Trans. Smart Grid 2(2), 326-333, 2011) pick which
meters to protect and where to put secure PMUs with greedy algorithms
(protection.py has a greedy pick of its own, not theirs);
Hug and Giampapa (IEEE Trans. Smart Grid 3(3), 1362-1370, 2012) count the
meters an AC attack needs with a graph algorithm and note that zero
injection buses make it harder, which the bus 7 result here agrees with.

## What is simulated, and where that flatters the method

The whole project is simulation based. The estimation experiments use one
operating point of case14, with the case's standard loads. The gross error
rates and the placement count have been repeated at other loads, and the
placement count also with single branch outages.

- Meter noise is independent Gaussian with fixed standard deviations:
  0.004 pu for |V| and 1 MW or 1 Mvar for powers. The |V| value is the
  0.4% RTU voltage figure in Jovicic et al. (arXiv:1812.06723, Table II);
  the power value is an assumption with no source yet. Real SCADA errors include bias, time skew between
  meters and quantisation, none of which is modelled, and all of which
  would raise the false alarm rate at a fixed threshold.
- PMU angle noise is 0.2 deg, taken as about a third of the 0.57 deg phase
  error that uses up the 1% TVE limit in IEEE C37.118.1-2011. The 3 sd
  reading is mine.
- The measurement set is redundant everywhere (every bus has V, P and Q).
  Real systems have far fewer meters and some critical ones, where no
  residual test sees anything; the m = n test case shows that limit, the
  experiments do not explore it.
- The attacker knows H exactly and writes meters with no delay. That is
  the strong attacker from the paper, so the stealth results are a worst
  case for the operator, while the detection results for gross errors are
  a best case.
- Current PMUs are checked only to first order. pandapower's estimator has
  no current angle measurement, so the PMU placement result is a rank
  result at the power flow state, not an AC attack run through the
  estimator.

## Reproducing the numbers

```
pip install -e .[dev]
pytest                                        # 159 tests, about 2.5 min
python experiments/gross_error.py             # about 5 s
python experiments/detection_rate.py          # about 17 min
python experiments/detection_load.py          # about 2.5 min
python experiments/detection_noise.py         # about 50 s
python experiments/detection_noise_errors.py  # about 4 min
python experiments/detection_noise_weights.py # about 5 min
python experiments/detection_noise_pairs.py   # about 3 min
python experiments/detection_noise_identify.py # about 5 min
python experiments/detection_noise_hti.py     # about 5 min
python experiments/detection_noise_switch.py  # about 10 min
python experiments/stealthy_attack.py         # about 5 min
python experiments/pmu_check.py               # about 7 min
python experiments/pmu_placement.py           # about 10 s
python experiments/placement_load.py          # about 10 s
python experiments/placement_n1.py            # about 1 min
python experiments/placement_pmu_loss.py      # about 45 s
python experiments/placement_ilp.py           # about 3.5 min
python experiments/placement_ilp_n1.py        # about 5 min
python experiments/placement_channel_loss.py  # about 1.5 min
python experiments/zero_injection_attack.py   # about 5 min
python experiments/security_index.py          # about 2 min
python experiments/protection.py              # about 20 min
python experiments/protection.py --side qv --picks 6   # about 50 min
python experiments/conforming_pair.py         # about 1 min
```

CI (.github/workflows/ci.yml) runs ruff and the tests on Python 3.10 and
3.13 on every push. The experiments are not run in CI, but
tests/test_experiments.py imports every script, so a renamed function in
gridbad shows up there, and runs one case of conforming_pair.py: the
Q trafo 7-8 / |V| bus 8 pair (rho = 1 on the thin set) with both errors in,
where one removal is all the thin set gets and the full set removes both.

Each script prints the tables quoted in NOTES.md and writes its figure to
figures/. Each has a fixed default seed, which --seed changes.

## Results so far

Gross errors, at matched 5% false alarm rates, 200 noise draws
(detection_rate.py): LNR reaches a 0.5 detection rate about 1.2 sd sooner
than chi-square on a line flow and a |V| meter, and about 2 sd sooner on
the bus 4 injection. At 8 sd on bus 4, LNR flags 0.81 of draws and
chi-square 0.47.

Those rates follow from $S_{ii}$ (gridbad.rates). With $r = Se$, an error
of $k$ sd on meter $i$ makes J noncentral chi-square with noncentrality
$k^2 S_{ii}$ and moves the meter's own normalised residual by
$k \sqrt{S_{ii}}$. So the error a test flags half the time goes as
$1 / \sqrt{S_{ii}}$, and with these thresholds chi-square needs 1.28 times
the error LNR does on every meter: 4.73 against 3.70 sd on the line 2-3
flow, 8.23 against 6.44 on the bus 4 injection. That is why the gap in sd
is widest on bus 4. The LNR figure counts only the residual of the bad
meter, so it is a little low at small errors, where others also fire.

The load barely enters (detection_load.py). With every load and generator
scaled from 0.5 to 2 times the base case, the error flagged half the time
changes by at most 4.2% on any of the 82 meters (Q injection at bus 3, at
scale 2). Run through the estimator at scales 0.5, 1 and 2 with errors of
that size, 200 draws each, the tests flag 0.46 to 0.56 of draws and all 18
intervals contain the predicted rate. The meter noise is the same number
of MW at every load here.

Noise that grows with the reading does change things, through the weights
(detection_noise.py). There a P or Q meter reading z MW has a std dev of
$\sqrt{1 + (pz)^2}$ MW. If the estimator keeps assuming 1 MW, $r = Se$
still holds but J is a weighted sum of chi-squares and the normalised
residuals spread by more than 1. At p = 2% the chi-square and LNR tests
fire on 0.59 and 0.61 of clean draws at the base load, and on 0.98 and
0.97 at twice the load, where they were set for 0.05. At the base load
1% already gives 0.18 and 0.20. Most of it comes from two meters, the
bus 1 injection and the line 1-2 flow, which read 232 and 157 MW and
whose normalised residuals have a std dev of 3.8 and 3.5. Raising the
LNR threshold until the false alarms are back at 5% takes 7.75 instead
of 3.42, so every other meter pays for those two: at p = 2% the bus 14
|V| error flagged half the time goes from 0.015 to 0.034 pu, and the
median meter needs 2.2 times the error it would with the right weights.
With the weights computed from the noisy reading by the same formula,
which an operator can do, both tests fire on 0.03 to 0.04 of 200 clean
draws in all three cases run through the estimator, with 0.05 inside
every interval.

With a gross error on one meter (detection_noise_errors.py) the raised
thresholds turn out to cost most of the detection. At p = 5% an error of
7.8 Mvar on the line 2-3 flow or 0.030 pu on the bus 14 |V| makes LNR fire
on 0.05 of draws with flat weights, the same as clean data, and on every
draw with the true weights. The line 1-2 flow is the exception, since
flat weights trust it too much. Weights from the reading come close to the
true ones but depend on the sign of the error: one that raises |z| also
raises the std dev computed from it and so hides part of itself. On line
1-2 at p = 5% an error of 28.4 MW is flagged by LNR on 0.33 of draws when
it raises the reading and 0.73 when it lowers it, against 0.53 with the
true weights. These rates come from draws of $r = Se$. Run through the
estimator at p = 2%, 200 draws per case, 8 of 144 intervals miss the
predicted rate, about what 95% intervals should do.

The dependence on the sign goes away for that meter if the weights come
from the fitted value instead (detection_noise_weights.py): estimate once
with weights from the reading, put $h(\hat x)$ in the formula, estimate
again. On line 1-2 at p = 5% LNR then flags 0.52 of draws up and 0.57
down. It does not work everywhere, because the fit keeps $1 - S_{ii}$ of
the error on meter $i$. That is 0.09 on line 1-2 but 0.67 on the bus 4
injection, where 0.42 up and 0.64 down only become 0.47 and 0.64. More
passes change nothing.

The value the other meters predict for meter $i$ has none of the error in
it. No extra estimates are needed: in the linear model
$z_i - r_i / S_{ii}$ is exactly $h_i$ at the estimate made without meter
$i$ (`left_out_readings`). With the weights computed from that, bus 4 goes
to 0.55 up and down and line 1-2 to 0.54 and 0.53, the same as with the
true weights to within 0.01. The error does leak into the predictions for
the neighbouring meters and so into their weights, but the rates hardly
move. A critical meter has $S_{ii} = 0$ and no such prediction.

A forecast also has no part of the error in it, so it treats both signs
alike, but its own error moves the false alarm rate: with every load and
generator forecast 10% low, chi-square and LNR fire on 0.09 and 0.07 of
clean draws, at 20% low on 0.17 and 0.12. Forecast 10% high, they fire on
0.03 of clean draws and LNR flags the line 1-2 error on 0.39 instead of
0.53. I would use the left-out value: it needs no history, holds 5% on
clean data and costs the same second estimate as the fitted one. In the
estimator at p = 5% (200 draws, those two meters and clean data) 4 of 84
intervals miss the predicted rate.

With two bad meters each error is in the value predicted for the other
(detection_noise_pairs.py). Over all 3321 pairs and four sign combinations,
each error at the size LNR flags half the time on its own, the left-out
weights give a flag rate within 0.05 of the true weights in 99% of cases.
Weights from the reading manage that in 59%. The worst case is the P
injections at buses 4 and 5 with errors of 15 MW, one up and one down: 0.33
instead of 0.51, and 0.71 with the signs flipped. There the two errors look
like one on line 4-5, the good meter between them. It gets the largest
residual, and its own left-out value has both errors in it, so its weight
moves. LNR names one of the two bad meters in 0.04 of draws on that pair,
with the true weights too. At twice the size nearly every pair is flagged
under any of these weights. In the estimator (three pairs, 200 draws) 3 of
36 intervals miss the predicted rate.

Removing the flagged meter and testing again (detection_noise_identify.py)
finds both errors on most pairs. At 4 times the half-rate size, exactly the
two bad meters come out in 0.96 of draws on 100 random pairs and in 0.95 on
injections at the two ends of a branch when the errors have the same sign,
in MW as load. With opposite signs it is 0.49 with left-out weights: the
two errors look like one on the branch and its good flow meter often goes
first. In 0.25 of draws the test then passes with a bad meter still in.
Computing the left-out weights again after each removal changes these
averages by at most 0.02 against computing them once. The true weights do
worse on the opposite signs (0.41) and weights from the reading better
(0.60), probably because a large error then gives its own meter a small
weight and spreads less into the neighbours. That does not hold on every
pair: on buses 4 and 5 the reading weights leave a bad meter in more often
(0.96 of draws against 0.91), and no weighting finds exactly those two.
In the estimator (three cases, 100 draws) all 36 intervals cover the
predicted rate.

HTI on the same pairs (detection_noise_hti.py) estimates the suspect errors
together, so the good flow meter can be cleared instead of removed. At 4
times the half-rate size, with left-out weights and a threshold per suspect
($b = 40$), exactly the two bad meters come out in 0.86 of draws on the
opposite signs, against 0.49 for repeated LNR removal. On the other pairs it
is 0.93 against 0.95, and at twice the half-rate size it is behind LNR on
everything but the opposite signs (0.89 against 0.95 on random pairs). At a
fixed level it is behind LNR on those at every size, because it clears bad
meters whose error estimate is loose: with ten suspects around buses 4 and 5,
an error of 60 MW came out as 18 MW with a std dev of 19 in one draw. All
three remove a meter from clean data in 0.04 of draws. In the estimator (100
draws, three cases) the $b = 40$ version gets 0.83 to 0.92.

The HTI rates come from a linear model taken at the state the two errors
alone pull the estimate to, not at the true state. Two 60 MW errors move the
estimate far enough that $H$ and the residuals change, and a suspect that
crosses the $r_N = 2$ line changes everything cleared after it. On buses 4 and
5 the model at the true state removed the same meters as the estimator in 83
to 85 of 100 draws in three of four rows, and the shifted one does in 97 or
98 of 100. It costs two extra estimates per case.

The two can be combined (detection_noise_switch.py). LNR runs first, and its
answer stands unless it removed a flow meter whose two end injections both have
$r_N > 2$ in the first estimate. Then HTI with $b = 40$ starts again from all
the meters. At 4 times the half-rate size that finds exactly the two bad meters
in 0.89 of draws on the opposite signs, 0.95 on the same signs and 0.94 on
random pairs. On those three groups it is never more than 0.02 behind the
better of the two methods, at any of the sizes. It is weaker when the flow
meter is bad together with the injection at one end: 0.82, against 0.88 for HTI
alone and 0.69 for LNR. If those two errors agree, say more flow out of a bus
and more generation at it, the good injection at the far end looks wrong. LNR
often removes that one and leaves the flow in, and then nothing switches. With
P line 9-10 and P bus 10 both up it found exactly the two in 1 of 100 draws in
the estimator, where HTI alone got 76.

Switching on a removed end injection as well, when the flow and the other end
are suspects, closes that hole but gives up what LNR is good at. Two bad end
injections that LNR removes correctly leave the same trace, so the rule goes
over to HTI in nearly every draw and ends within 0.01 of HTI alone in every
group. I kept the rule on flows.

Stealthy attack on the bus 14 angle, 50 draws (stealthy_attack.py): it
touches 10 meters. The exact AC attack is flagged at the clean rate (0.02,
interval 0.00 to 0.10) at every size up to 30 deg, apart from LNR at
0.04 (0.01 to 0.13) at 20 and 30 deg, where 10 deg alone moves the bus 14 P
injection by about 105 MW against a real load of 14.9 MW. A shift that
size would fail any check of the estimate against expected load, so the
large sizes only show what the residual tests miss. The linear
$a = Hc$ is caught every time from 10 deg. A random error on the same 10
meters with the same weighted size is caught at 1 deg.

One protected PMU angle (pmu_check.py): on bus 14 it catches the attack in
every draw from 2 deg (LNR 0.78, interval 0.65 to 0.87, at 1 deg); on
neighbouring bus 9 it never does, because the attack does not change h for
that angle.

Placement (pmu_placement.py): angle-only and phasor PMUs pin one and two
states each, so they would need one per bus. PMUs that also report branch
currents pin their bus and its neighbours. Four of them pin all 27 states
(five placements, for example IEEE buses {2, 6, 7, 9}). With the bus 7
zero injection three are enough, and {2, 6, 9} is the only such set.
That is the known observability answer for case14, not a new one: Xu and
Abur ("Observability Analysis and Measurement Placement for Systems with
PMUs", Texas A&M, 2004) place PMUs on the same three buses, with bus 7 as
the zero injection, by integer programming. Getting their set back from
the null space test is a check on gridbad.placement. What the experiments
here add is reading that set as protection against SCADA-only attacks,
which is the Bobba et al. view of it.
The same counts and the same placements come out with every load and
generator scaled from 0.5 to 2 times the base case (placement_load.py),
and the open bus 8 direction moves the bus 7 injection by 11.6 to 11.1 MW
per degree over that range, so the result does not hang on the base load.

A change of topology is a harder test. With one branch out at a time
(placement_n1.py, the 19 outages that leave case14 connected), {2, 6, 9}
with the bus 7 zero injection still pins every state in 11 cases. In
seven it loses one bus that hung on a PMU bus by the branch that went:
bus 1 when line 1-2 opens, bus 3 for 2-3, and buses 10, 11, 12, 13 and
14 for their lines to 6 or 9. Losing the 7-9 transformer costs buses 7
and 8, because bus 7 then reaches no PMU and its zero injection alone
cannot fix two buses. No three PMUs do better than 26 states in any of
those eight cases. Covering every single outage takes seven current
PMUs, with or without the zero injection (20 placements with it, 6
without); the best four cover 14 of the 19 outages, five 17, six 18. A
fourth PMU added to {2, 6, 9} covers at most 14, on bus 13.

Losing a PMU instead of a branch (placement_pmu_loss.py) is worse for
{2, 6, 9}: without bus 2 it pins 22 states (buses 1, 2, 3 open), without
bus 6 19 (6, 11, 12, 13), without bus 9 17 (7, 8, 9, 10, 14). A lost PMU
here is one whose rows drop out of H_pmu, whether it went offline or the
attacker took it over. Surviving any single loss takes seven current
PMUs with the zero injection (4 placements, all on 2, 4, 6, 9 and 13,
plus 1 or 5 and 10 or 11) and nine without (8 placements). All four
seven-PMU sets are among the 20 that cover every branch outage, so one
set of seven handles either failure on its own. Both at once, one branch
out and one PMU lost, takes 13 PMUs with the zero injection and all 14
without: a bus with two links, such as bus 1, that loses one link can
only be seen from itself or the far end of the other, so both need a
PMU. case14 has six such buses (1, 3, 10, 11, 12, 14), which forces
PMUs on them and all their neighbours, 12 buses in all; bus 8, on its
single transformer, then needs one of 7 or 8.

These contingency counts agree with published ones. Patel et al. (Int.
J. on Emerging Technologies 11(2), 2020, Tables 4 and 5) give 7 PMUs for
line outages with and without the zero injection, and 9 without / 7 with
it for a lost PMU, each with one placement found by a heuristic search;
each of their four sets is among those found here. Almunif and Fan
(University of South Florida, 2019, section 4.4) cover a lost PMU with a
main set of four and a disjoint backup of five; all four of their
nine-PMU unions are among the eight found here. The tests check both.

Past case14 the brute force search is out of reach (C(57, 17) subsets on
case57), so placement_ilp.py solves the topological version as a 0-1
integer program: minimise the number of PMUs subject to every bus having
a PMU on itself or a neighbour, which is what the rank test reduces to
for current PMUs on case14. scipy's milp solves each case in a few
hundredths of a second. The fewest PMUs are 4, 10, 17, 32 and 87 on the
IEEE 14, 30, 57, 118 and 300 bus cases, the counts in Theodorakatos,
Manousakis and Korres (arXiv:1507.05258, Table 3). On case14 the
program lists the same five four-PMU sets as the brute force; on case57
it finds 93 of size 17, and more than 500 on the other three. The first
placement in each case pins every state in the rank test on the AC
Jacobian, and dropping any one of its PMUs leaves a state open. The
bintprog placements in the paper's Table 4 pass the same rank test on
pandapower's cases, which also shows that their 1..N bus numbering of
the 300 bus case is pandapower's order.

Zero injections go into the program as a matching. Each zero injection
bus k gives one complex equation, Ybus_k V = 0, over k and its
neighbours. A 0-1 variable z_ki says that equation is used to find
V_i; a bus is seen when a PMU covers it or some z_ki = 1, and each
equation is used for at most one bus. A set of buses no PMU sees can be
solved from the zero injection equations exactly when their block of
Ybus has full column rank, and for all but special admittance values
that is the same as a matching between those buses and the equations,
so this stays the rank test rather than a rule of thumb. On case14 it
gives {2, 6, 9} and nothing else, as the brute force does. With
pandapower's zero injection buses (6, 15, 8 and 61 on IEEE 30, 57, 118
and 300) the counts drop to 7, 11, 29 and 70, and the first 50
placements on each pass the rank test with the zero injection rows
added, every PMU needed. pandapower's case118 has shunts on buses 5 and
37, so it does not list them as zero injection; counting them too gives
28. Summing the coverage counts over each zero injection group instead
(at least |S_k| - 1 per group, the way Gou, IEEE Trans. Power Syst.
23(3), 2008, writes his one case14 constraint, applied group by group)
is exact on case14 but not past it. It asks 7, 13, 30 and 72 PMUs on
IEEE 30, 57, 118 and 300, and of the first 50 placements on each only
47, 4, 39 and none pin every state: a bus seen twice makes up for a
neighbour seen not at all, and overlapping groups each ask for their
own count, which is why it can be both too many and not enough.

Branch outages and a lost PMU go into the same program
(placement_ilp_n1.py). Each outage that keeps the network connected
adds its own coverage rows, from the network with that branch open, and
with zero injections its own z, since the matching can change with the
topology. Losing any one PMU asks for every bus to be seen twice, A x
>= 2. With zero injections that is not enough, as the matching has to
hold with each PMU taken out in turn, so there every bus j gets a copy
of the rows with column j of A zeroed and its own z (with x_j = 0 the
copy is the base case again, so it can be written for every bus). On
case14 it lists exactly the placements the brute force searches above
find: the 6 and 20 seven-PMU sets for branch outages without and with
bus 7, the 8 nine-PMU sets for a lost PMU and the 4 seven-PMU sets with
bus 7, and all 14 buses, or 13 with bus 7, for both at once. On the
larger cases:

| case | base | PMU loss | with ZI | branch outage | with ZI | both |
|---|---|---|---|---|---|---|
| IEEE 14 | 4 | 9 | 7 | 7 | 7 | 14 |
| IEEE 30 | 10 | 21 | 14 | 15 | 10 | 30 |
| IEEE 57 | 17 | 33 | 22 | 27 | 18 | 55 |
| IEEE 118 | 32 | 68 | 63 | 55 | 52 | 111 |
| IEEE 300 | 87 | 202 | 158 | 120 | 94 | 272 |

Each solve takes under a second except on case300 with zero
injections: 13 s for PMU loss (300 copies of z) and 3.5 to 7.5 s for
outages (322 outages, each with its own z), depending on the run. The
first PMU loss placement in each case, with and without zero injections,
still pins every state in the rank test with any one PMU dropped, and the first branch outage placement pins every state
in every outage whose power flow converges (6 of 79 on case57 and 16 of
322 on case300 have no solution at the base load, so those are only
covered by the topological rule). Both at once needs nearly every bus,
for the reason given above for case14. These counts are ours only: the
published contingency tables I found either use zero injections
throughout or give the tables as images I could not read.

A PMU can also lose one branch current and keep its voltage phasor and
its other currents (placement_channel_loss.py). A bus with a PMU of its
own is then still measured, and any other bus needs two channels that
reach it, from two neighbours or over two parallel circuits:
$2 x_i + \sum_j n_{ij} x_j \ge 2$, with $n_{ij}$ the number of branches
between i and j. Without zero injections that is the rule for losing the
branch itself, with one difference: a branch whose loss splits the
network is left out of the outage sweep, but its current channel can
still fail. So a bus on a single branch needs a PMU of its own. On
case14 only two of the six seven-PMU sets that cover every branch outage
pass, the two with a PMU on bus 8. With the bus 7 zero injection all 20
of the outage sets also survive a lost channel, as bus 7's equation
stands in for the 7-8 current. The counts are 7, 16, 28, 59 and 167 on
IEEE 14, 30, 57, 118 and 300, against 7, 15, 27, 55 and 120 for a branch
outage and 9, 21, 33, 68 and 202 for a lost PMU. The gap on case300 comes
from the 89 of its 411 branches that split the network; with those put
back in, the outage program gives the lost channel count on all five
cases. The first placement on each passes the rank test with every
channel taken out in turn.

The bus 8 direction that {2, 6, 9} leaves open without the constraint,
run through the AC estimator (zero_injection_attack.py, 50 draws): with
the bus 7 zero injection both tests catch every draw from 1 deg or 0.02
pu. Smaller shifts get through; at 0.25 deg, which moves the bus 7
injection by about 3 MW, LNR flags 0.14 (0.07 to 0.26) against 0.02
(0.00 to 0.10) on clean data, too close to tell apart with 50 draws. The
PMUs are not in z in that run, so these rates are for the zero injection
alone; how the {2, 6, 9} rows would change them has not been run.

Security index (security_index.py), P meters on the DC model first. On the
54-meter set Sandberg et al. use for case14 (P flow at both ends of every
branch, P injection at every bus) the lowest index is 4, for the four
meters around the bus 7-8 transformer: bus 8 hangs on that one branch, so
moving its angle touches only those. The MILP gives 7 for 38 of the 54
meters. Their paper asks whether that much redundancy makes the case
secure; 4 meters are enough to change one meter unseen, and the brute
force over every set of up to 4 meters confirms that none of 3 or fewer
exists. It cannot reach the 7s, so for those the brute force only shows
at least 5. On the 34 P meters of this repo's set the lowest is 3 (the
same place) and 25 of 34 have index 5; the brute force confirms all 28
of those values. The bus 14 angle attack of stealthy_attack.py has
index 5 here, the P half of the 10 meters it touched on the AC model.
Protecting the bus 7 injection, as the zero injection does, lifts the
lowest index to 5 and leaves no meter that three or four can reach.

The reactive side (qv_jacobian: dQ/d|V| at a flat start, the Q-V half
of the fast decoupled model, checked row by row against pandapower's
estimator Jacobian). The 34 Q meters give the same index as the
matching P meter, meter for meter, since they sit on the same buses and
branches. Adding |V| at every bus (48 meters) raises the lowest to 4,
again at bus 8, and most meters to 6: every state an attack moves has
its own |V| meter to write. With the bus 7 Q injection protected the
lowest is 6, against 5 on the P side (figures/security_index_qv.png).

Protection (protection.py). gridbad.security.greedy_protection adds one
protected meter at a time, choosing the one that leaves the highest
lowest index and then the fewest meters at it. On the 54-meter set its
first pick is the bus 7 injection, which takes the lowest index from 4
to 7; eight picks reach 18, and seven of the eight are bus injections,
since an injection row ties a bus angle to all its neighbours. On the 34
P meters with the zero injection already protected, eight more picks
take the lowest from 5 to 14. These are MILP values; past the first pick
they are above what the brute force can check. Removing every attack
needs 13 protected rows of full rank; the script stops at eight because
each later step takes about ten minutes. On the 54 set, trying every
meter at the first two steps gives the same score as the greedy pick.
The script also lists the distinct attacks at the lowest index
(gridbad.security.weakest_attacks). The lowest only rises once a pick
has broken all of them: on the 54 set there are six attacks of size 7
after the first pick, and it takes three more picks to clear them. From
pick 5 on there is a single weakest attack, so the lowest index equals
the number of meters at it.

On the Q-V side (`--side qv`, figures/protection_qv.png) the first
pick is the bus 7 Q injection again, 4 to 6, and six picks reach 10,
all of them Q injections; the first five are the same buses as on the
54 set (7, 2, 13, 10, 9). Starting with the bus 7 Q injection protected
gives the rest of those picks in the same order, then Q inj 1, and 12
after six.

Two bad meters on a thinner set (conforming_pair.py, no noise, 20 sd
errors). With |V| and branch flows only, 54 meters, several pairs have a
residual correlation $|\rho_{ij}|$ above 0.93 (`residual_correlation` in
gridbad.residuals). Q on transformer 7-8 and |V| at bus 8 have
$\rho = 1$, a critical pair: an error on |V| bus 8 alone gives both the same
normalised residual, LNR removes the Q flow instead, and the estimate
keeps a 0.08 pu error at bus 8. For the four next pairs a single error
is found every time. With errors on both, over all five pairs, LNR
removes one and stops in 8 of 10 cases: the other is left close to
critical ($S_{ii}$ between 0.0002 and 0.03 on three pairs checked) and
stays in, and the estimate is 0.6 to 1.1 deg off (0.08 pu at bus 8) with
the chi-square and LNR tests both passing. One case clears both, and one
removes a good meter and keeps both bad ones, 2.0 deg off. On the full
set of 82 the same pairs have $|\rho|$ below 0.24 and LNR clears both in
most cases, but two flow errors that both push 20 MW into the same bus
(bus 7 through transformers 4-7 and 7-9, or bus 11 through lines 6-11
and 10-11) still make it remove three or four good injection meters
around that bus and leave one or both bad ones in. A small $|\rho|$ does
not rule that out.

The same cases with hypothesis testing identification (`hti_identify`,
see Methods) in place of LNR. Without noise it clears both of those full-set
cases, 20 of 20, and does exactly what LNR does on the thin set, 10 of
20. Its joint estimate of the two errors on a thin-set pair is close
(18.9 and 22.2 sd for the 4-7 / 7-9 pair, 20 sd put in), but at
$|\rho| = 0.999$ the spread of that estimate is so wide that the test
ratios are 0.7 and 0.4, and at 0.98 and 0.95 one of the two is still
below 3. Telling such a pair apart needs a bigger error or another
meter, not a different test. With noise (seeds 0, 1, 2) on the full set
HTI is clean in 58 of 60 cases against 55 of 60 for LNR. Before the
stand-by check it was 50 of 60, most misses at bus 8, which hangs off
transformer 7-8 alone: an error on a nearby P flow made the flow, the
bus 8 injection and the bus 7 injection suspects together, their
estimates were so loose that clearing went wrong or the last estimate
did not converge. With the check the third of them stays out.

The fixed miss probability version at $b = 40$ is clean in 60 of 60 of
those noisy full-set cases, and 56 of 60 at $b = 20$, where the four
misses each remove two good injections next to the right flows and leave
nothing bad in. A lower threshold for a loosely estimated meter is what
would let it remove both meters of a thin-set pair like 4-7 / 7-9, and
with a stand-by tolerance of 1e-4 it does, but the second meter of that
pair has a pivot of 2e-4, so at the default 0.01 it stays on stand-by
and the thin-set result is the same 10 of 20. A tolerance low enough
for the thin pairs brings back the bus 8 failures on the full set
(NOTES 2026-12-13 has the table).

With bus 7 as a zero injection (`zero_injection=[6]`, which on the thin
set adds virtual P and Q rows at bus 7) the two pairs around bus 7 stop
being close: 7-8 / bus 8 goes from $\rho = 1$ to 0.48 and 4-7 / 7-9 from
0.999 to -0.31. The thin set then has 12 clean cases of 20 for LNR and 14
for both HTI versions, and with noise no estimate fails to converge. It
is not all gain: two flow errors that both put 20 MW into bus 7 now get
blamed on transformer 7-8, the third P meter at that bus, and the
estimate ends 3.7 deg off with J passing. The virtual rows are never
removed (NOTES 2026-12-17).

## Limits and next steps

- The SCADA power noise level needs a source before the detection rates mean
  anything outside this setup. That goes for the share that grows with
  the reading too: detection_noise.py sweeps it from 0 to 5%. Weights from
  the value the other meters predict were tried with one and two bad
  meters, not more. The forecasts tried are off by one factor everywhere.
- One operating point for the attack and identification runs. The gross
  error rates and the placement counts hold from 0.5 to 2 times the base
  load, but that is uniform scaling only, so no change in the shape of the
  dispatch.
- Current PMUs in the estimator need current angle rows in h(x), which
  pandapower does not have. With them the {2, 6, 9} result could be run as
  an AC attack instead of a rank test.
- lnr_identify removes one meter at a time, so two errors on a highly
  correlated pair can leave one in (see conforming_pair.py).
  hti_identify, which estimates them jointly, fixes the full-set
  misses but not the thin-set ones, and with noise that grows with the
  reading it finds small errors less often than LNR on most pairs. Using
  it only after LNR removes a flow between two suspects gets most of both,
  but not when the flow and one end are bad and agree. The stand-by
  tolerance (0.01) was picked from these 20-case runs on case14 only; one
  value does not suit both the bus 8 leaf and the closest thin-set pairs.
- placement.py takes bus numbers as rows of pandapower's internal ppc
  tables, so it needs net.bus indexed 0..N-1 in ppc order. It raises
  ValueError for any other net rather than guess a mapping.
- The N-1 sweeps use one operating point per outage and treat a lost PMU
  as losing all its rows. A lost current channel is run with zero
  injections on case14 only, by brute force; a PMU that loses its voltage
  phasor but keeps its currents is not modelled.
- The security index runs on the decoupled model, DC for P and Q-V at
  a flat start for Q and |V|, one side at a time. In that model an
  angle shift moves no Q meter, which is not true on the AC model, so
  the two counts split an AC attack to first order and do not bound
  it. On the AC Jacobian at the estimate (82 rows, 27 states) some
  MILPs took 10 to 95 s, and for two meters the MILP settled on a
  direction that is only nearly in the null space of the untouched rows
  (smallest singular value 6e-5), which gridbad.security rejects. A
  formulation that does not rely on big-M might get through.
- Estimation, attacks and the security index run on case14 only. PMU
  placement also runs on the IEEE 30, 57, 118 and 300 bus cases through
  the integer program, with or without zero injections, and with branch
  outages or a lost PMU. Branch outages and a lost PMU together with zero
  injections are only solved on case14 (about 21000 copies of z on
  case118, 97000 on case300), and losing two or more PMUs with zero
  injections is not covered.
