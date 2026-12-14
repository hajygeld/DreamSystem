# Where did the diary corrections go?

Post-hoc engineering diagnostic, December 13. The two natural runs are
closed. This reads saved scores from module 74 and writes a separate
diagnostic. It cannot choose a model, change a forecast or count as a
release result. The score audit showed that four home forecasts changed
from the mean diary and one helped.

Consider the five allowed fields. Write a score as the log odds of a
smoothed personal mean plus an EEG adjustment. Is the adjustment pointing
in a useful direction, even if its strength is wrong? For a missed report,
test whether any supported field could overtake all competitors with a
single positive multiplier on that recording's adjustments. Intersect the
linear inequalities exactly, without a grid search. Credit a tie to the
supported choice. Treat relative slopes or intercepts within 1e-10 as equal
to avoid amplifying roundoff. Permit the diary alone on every correct
report. This gives the method hindsight about both the report and how
much to trust the evidence on each recording. It is deliberately generous.
No scale is estimated for use.

Separate diary misses that have no supported option, those with at least
one supported option and those with a supported option also present in the
earlier diary (rating >=2). Show how often the strict earlier mean can be
corrected in principle overall and at home. Compute the same hindsight
counts on all 99 whole-recording shuffles, 99 order shifts and 99 within-
recording timing controls. Use unconditional totals of attainable rescues
and one-sided plus-one comparisons. If the actual recording cannot produce
more reachable answers than the controls, this test provides no evidence
that calibrating trust alone is the solution. It cannot exclude a method
that knows which subset to trust, or changes the ranking of the evidence.
The existing synthetic and natural thresholds, models and release stay fixed.
