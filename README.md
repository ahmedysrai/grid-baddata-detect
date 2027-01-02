# grid-baddata-detect

Bad data and false data injection detection for power system state
estimation, on the IEEE 14-bus test case.

The project is simulation based: measurements come from a pandapower power
flow on the 14-bus case with Gaussian noise added. It runs
pandapower's WLS estimator on that measurement set and applies two bad
data tests: the chi-square test on J(x) and the largest normalised
residual test. To see both react to one gross error:

```
pip install -e .[dev]
python experiments/gross_error.py
```

`python experiments/detection_rate.py` repeats this over 200 noise draws
for a range of error sizes and plots how often each test fires, with both
thresholds set to 5% false alarms on a separate set of clean draws
(figures/detection_rate.png, about 17 minutes).
`python experiments/detection_load.py` predicts those rates from the
residual sensitivity of each meter and repeats them with all loads and
generation scaled from 0.5 to 2 times the base case. The error a test
catches half the time changes by at most 4.2% on any meter
(figures/detection_load.png, about 2.5 minutes).
`python experiments/detection_noise.py` lets the meter noise grow with
the reading. If the estimator still assumes 1 MW everywhere, noise that
grows by 2% of the reading makes both tests fire on about 60% of clean
data; weights computed from the readings bring that back to about 5%
(figures/detection_noise.png, about 50 seconds).
`python experiments/detection_noise_errors.py` adds a gross error to that:
raising the thresholds instead of fixing the weights hides errors that the
residual test catches every time with the right weights, and weights
taken from the reading miss more errors that push the reading up than
errors that pull it down
(figures/detection_noise_errors.png, about 4 minutes).
`python experiments/detection_noise_weights.py` computes the weights from
the fitted value of a first estimate instead, which removes that
difference on the line 1-2 flow but hardly changes it on the bus 4
injection. Weights from the value the other meters predict for each one
remove it on both, and so does a load forecast, but that moves the false
alarm rate when the forecast is off
(figures/detection_noise_weights.png, about 5 minutes).
`python experiments/detection_noise_pairs.py` tries those weights on every
pair of bad meters. The flag rate stays within 0.05 of the one with the
true weights in 99% of cases. The worst pair is the P injections at the
two ends of line 4-5, where the largest residual lands on the good meter
between them (figures/detection_noise_pairs.png, about 3 minutes).
`python experiments/detection_noise_identify.py` keeps removing the meter
with the largest residual until the test passes. That takes out exactly
the two bad meters in about 95% of draws, except on injections at the two
ends of a branch with errors of opposite sign, where it is about half and
the good flow meter between them often goes too
(figures/detection_noise_identify.png, about 5 minutes).
`python experiments/detection_noise_hti.py` runs hypothesis testing
identification on the same pairs, which estimates all suspect errors at once.
With a threshold per suspect it finds exactly the two bad meters in 86% of
draws on those opposite-sign pairs, against 49% for errors of the same size,
but it misses more of the small errors on the other pairs
(figures/detection_noise_hti.png, about 5 minutes).
`python experiments/detection_noise_switch.py` runs the residual test first
and that identification only when the test removed a flow meter with
suspects at both ends. At the same error size it finds exactly the two in
89% of draws on the opposite-sign pairs and in 94 to 95% on the other two
groups. With a bad flow meter and a bad injection at one of its ends it gets
82%, and the second method alone is better there, at 88%. Switching when
the test removed one of those end injections as well gives the same rates
as the second method alone
(figures/detection_noise_switch.png, about 10 minutes).

`python experiments/stealthy_attack.py` shifts the estimated angle of bus
14 through 10 meters without either test noticing, and compares that with
the linear a = Hc version and a random error of the same size
(figures/stealthy_attack.png, about 5 minutes).

`python experiments/pmu_check.py` adds one PMU voltage angle, out of the
attacker's reach, and shows it catches that attack only when it sits on
bus 14 itself (figures/pmu_check.png, about 7 minutes).

`python experiments/pmu_placement.py` finds how few protected PMUs leave
no state an attacker can move, to first order, through the SCADA meters
alone. It is a rank test on the Jacobian at the power flow state, not an
attack run through the estimator. With branch currents it takes four,
for example on buses 2, 6, 7 and 9, or three (buses 2, 6 and 9, the set
Xu and Abur give for this case) once the estimator knows that bus 7 has
zero injection (figures/pmu_placement.png, about 10 seconds). `python
experiments/placement_load.py` repeats the count with all loads and
generation scaled from 0.5 to 2 times the base case and gets the same
placements every time (figures/placement_load.png, about 10 seconds).
`python experiments/placement_n1.py` takes each line or transformer out
in turn. {2, 6, 9} loses a bus in 8 of the 19 outages that keep the
network connected, and it takes seven PMUs to cover all of them
(figures/placement_n1.png, about 1 minute). `python
experiments/placement_pmu_loss.py` keeps the branches and drops one PMU
instead. Losing any one of {2, 6, 9} opens three to five buses; seven
PMUs with the bus 7 zero injection (nine without) still pin every state
after any single loss, and those four seven-PMU sets also cover every
branch outage (figures/placement_pmu_loss.png, about 45 seconds).
`python experiments/placement_ilp.py` solves the placement as an integer
program, which runs on larger cases: 4, 10, 17, 32 and 87 current PMUs
for the IEEE 14, 30, 57, 118 and 300 bus cases, matching the published
counts, each placement checked with the rank test. With the zero injection
buses as a matching constraint the counts drop to 3, 7, 11, 29 and 70
(figures/placement_ilp.png, about 3.5 minutes).
`python experiments/placement_ilp_n1.py` adds branch outages and a lost
PMU to the same program: surviving any one lost PMU takes 9, 21, 33, 68
and 202 PMUs on those cases (7, 14, 22, 63 and 158 with the zero
injection buses), any single branch outage 7, 15, 27, 55 and 120, each
first placement checked with the rank test (figures/placement_ilp_n1.png,
about 5 minutes). `python experiments/placement_channel_loss.py` does the
same for a PMU that loses one branch current and keeps the rest, which
takes 7, 16, 28, 59 and 167 (figures/placement_channel_loss.png, about
1.5 minutes).

`python experiments/zero_injection_attack.py` runs the one attack those
three PMUs leave open, on the angle and |V| of bus 8, through the
estimator with and without the bus 7 zero injection. Without it the tests
fire no more often than on clean data; with it both catch every draw from
a 1 degree or 0.02 pu shift (figures/zero_injection_attack.png, about 5
minutes). These three set their thresholds on clean draws of their own
setup and print each rate with a 95% interval.

`python experiments/security_index.py` counts, for every meter, the
fewest meters a stealthy attack on it has to write (the security index of
Sandberg, Teixeira and Johansson), on the DC model, as a mixed integer
program checked against a brute force over every set of up to 4 meters.
On the 54-meter set from their paper the program gives 4 at the bus 7-8
transformer and 7 for most meters (the brute force confirms the 4s and
that the rest are at least 5); on the 34 P meters here it is 3 and 5,
both confirmed, and protecting the bus 7 zero injection raises the
lowest to 5 (figures/security_index.png). The same script runs the Q
and |V| meters on the Q-V half of the decoupled model: the Q meters alone
give the same index as the P meters, and the |V| meter at every bus
lifts the lowest to 4 and most meters to 6, or the lowest to 6 with bus 7
protected (figures/security_index_qv.png, about 2 minutes for both).

`python experiments/protection.py` turns that around: it protects one
meter at a time, each time the one that raises the lowest index most. On
the 54-meter set the first pick is the bus 7 injection (4 to 7) and eight
picks reach 18, nearly all of them bus injections. It also prints how
many distinct attacks sit at the lowest index, which is why some picks
do not raise it (figures/protection.png, about 20 minutes). With
`--side qv --picks 6` it does the same on the Q and |V| meters: the bus 7
Q injection first (4 to 6), six Q injections to reach 10
(figures/protection_qv.png, about 50 minutes).

`python experiments/conforming_pair.py` puts two bad meters on pairs
whose residuals are strongly correlated. With |V| and branch flows only
(54 meters), LNR finds every single error but one, and with two errors it
usually removes one and leaves the other in, with the estimate up to
2 deg off and both tests passing. On the full set the same pairs are
mostly cleared. The script runs hypothesis testing identification next
to LNR on the same cases, at a fixed level and with a fixed miss
probability: it estimates the suspect errors jointly, which on the full
set with noise is clean in 58 of 60 cases (60 of 60 with the second
version at 40 sd) against 55 for LNR, but it does no better on the thin
set (about a minute). With `--zero-injection` bus 7 is a zero injection,
which breaks up the two thin-set pairs around it.

HOW_IT_WORKS.md explains the method, what the simulation assumes and
where that flatters the results. NOTES.md has the dated log behind every
number.
