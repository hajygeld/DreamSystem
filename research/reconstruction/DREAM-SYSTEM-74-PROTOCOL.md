# Dream System 74 · retain time on both sides

Exploratory follow-up after 71–73. The first simulation recovered 13/60
known cues and 27/60 after timing was scrambled. Both natural and planted
results motivate checking for information loss when averaging over earlier
time and normalizing each comparison to have the same variance. The
simulation used batches balanced across details, giving the running diary
an artificially low success rate. Also test independent query draws.

Preserve the same masks, cohorts, five fields, one-claim scoring, controls
and thresholds as 71–73. Keep the original results. Do not sign-flip the
failed learner. Replace temporal pooling and learned population coefficients
together with one symmetric, fixed estimator.

For each pair of recordings keep the full matrix of interval cosine
similarities. Remove row and column means and restore the grand mean
over available comparisons. Divide by the robust standard deviation of
the uncentred point similarities (median absolute deviation times 1.4826,
floor .02). For an event of d bins (3 or 6), evaluate every fully observed
d by d rectangle. Divide the rectangle sum by d, cap at ±20 and take log
mean exponential over the joint possible positions. A persistent local
match must be present in both recordings for the entire rectangle.
Use equal weight for each path and each duration. For missing channels
or durations, omit unavailable comparisons at regression time.

Use the prior log odds and partial regression from module 72 on earlier
recordings only. Apply each duration and modality separately and average
the signed adjustments in score units. This is a fixed hypothesis with
no natural-label fit outside the permitted diary. No trainable polarity
or gain. Record native and decoder diagnostics and the donor-order
scramble moving both axes consistently for all pairs of each participant.
Use the existing 99+99 whole-recording controls and 99 time scrambles.

Before natural scoring, require at least 80% planted detection and a
20-point advantage over the median of 19 time shuffles both on the
exact original simulation and on independent later cue draws. Check
that constant input reduces to the diary. Include a no-cue control.
If either gate fails, do not evaluate this version on natural labels.
If eligible, evaluate once, keep all attempts, verify the results and
close this comparison. These synthetic checks test the implementation
for the specified repeated motif. They cannot show the biological code.
