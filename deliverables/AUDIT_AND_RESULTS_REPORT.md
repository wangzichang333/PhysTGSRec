# PhysTGSRec remediation: audit and results report

Generated 2026-12-14 00:00 from the artefacts in `work/`.

## 1 What was wrong with the original code

- `download_real_data_5yr.py` requested `Datasets/cpc_us_precip`, a US-only 0.25 deg product covering 1960-2015. The study domain (105-130E, 20-45N) is outside it, so no East-Asian field could have come from that file.
- `np.nan_to_num(dataset, nan=0.0)` converted missing values into 0 mm/day observations, fabricating dry days.
- NCEP fields were placed with pixel-index logic, never with coordinates, and dates were assigned positionally with no verification.
- Consequence: the numbers in the original manuscript cannot be reproduced from the shipped code. The pipeline was replaced, not patched.

## 2 The rebuilt data

- CPC unified gauge analysis, [50, 50] grid (0.25 deg), 2019-06-01 to 2022-03-08, 1791 analysed land cells.
- Land-mean precipitation 3.00 mm/day, 99th percentile 42.01 mm/day, 6.23% of values above 10 mm/day.
- NCEP/NCAR R1 predictors: T2m, 10 m wind, surface pressure, and layer-mean humidity over [1000.0, 925.0, 850.0, 700.0, 600.0, 500.0] hPa.
- Moisture layer built from 6 pressure levels; 19 proxy-based runs archived out of the way.

## 3 The frozen experimental protocol

- Train ['2019-06-01', '2021-02-28'], validation ['2021-03-19', '2021-08-31'], test ['2021-09-06', '2022-02-28'].
- 176 evaluation start dates, 2021-09-06 to 2022-02-28.
- Target-date overlap between splits: {'train_val_target_overlap': 0, 'train_test_target_overlap': 0, 'val_test_target_overlap': 0}.
- 66 runs in the experiment.

## 4 Main verification results

| Method | RMSE (mm/day) | MAE | R2 | CSI@1 | CSI@10 |
|---|---|---|---|---|---|
| Climatology | 5.26 | 2.20 | 0.078 | 0.305 | 0.006 |
| Weekly_mean | 5.29 | 2.15 | 0.067 | 0.308 | 0.015 |
| Persistence_blend | 5.20 | 2.16 | 0.096 | 0.314 | 0.030 |
| Persistence | 7.22 | 2.53 | -0.739 | 0.255 | 0.080 |
| UNet | 5.27 +/- 0.01 | 2.25 +/- 0.07 | 0.074 +/- 0.005 | 0.316 +/- 0.006 | 0.030 +/- 0.002 |
| ConvLSTM | 5.44 +/- 0.02 | 2.81 +/- 0.11 | 0.014 +/- 0.006 | 0.222 +/- 0.001 | 0.000 +/- 0.000 |
| PredRNN | 5.47 +/- 0.08 | 2.94 +/- 0.37 | -0.001 +/- 0.030 | 0.223 +/- 0.002 | 0.000 +/- 0.000 |
| DGMR_simplified | 5.32 +/- 0.02 | 2.55 +/- 0.20 | 0.055 +/- 0.008 | 0.243 +/- 0.015 | 0.026 +/- 0.005 |
| TGSRec | 5.32 +/- 0.00 | 2.46 +/- 0.04 | 0.054 +/- 0.002 | 0.288 +/- 0.010 | 0.002 +/- 0.002 |
| IFS_HRES | 8.03 | 3.04 | -0.752 | 0.106 | 0.022 |
| PhysTGSRec | 5.29 +/- 0.02 | 2.23 +/- 0.08 | 0.067 +/- 0.006 | 0.311 +/- 0.010 | 0.024 +/- 0.005 |

## 5 Physics ablation and weighting

- L1: RMSE 5.294 +/- 0.030, CSI@1 0.309
- weighting fixed_0.1: RMSE 5.289
- weighting kendall: RMSE 5.294
- weighting linear_warmup: RMSE 5.284
- weighting physloss_only: RMSE 5.290
- weighting mc_dropout: RMSE 5.299

## 6 Statistical significance

- PhysTGSRec_vs_Climatology: dRMSE +0.007, Diebold-Mariano p 0.2606, Holm p 0.7131
- PhysTGSRec_vs_Persistence_blend: dRMSE -0.043, Diebold-Mariano p 0.0030, Holm p 0.0243
- PhysTGSRec_vs_AttentionUNet: dRMSE -0.019, Diebold-Mariano p 0.0398, Holm p 0.2388
- PhysTGSRec_vs_UNet: dRMSE -0.018, Diebold-Mariano p 0.0603, Holm p 0.3017
- PhysTGSRec_vs_DGMR_full: dRMSE -0.015, Diebold-Mariano p 0.0286, Holm p 0.1999
- PhysTGSRec_vs_Weekly_mean: dRMSE +0.015, Diebold-Mariano p 0.9927, Holm p 0.9927
- PhysTGSRec_vs_TGSRec: dRMSE +0.083, Diebold-Mariano p 0.1794, Holm p 0.7131
- PhysTGSRec_vs_DGMR_simplified: dRMSE +0.086, Diebold-Mariano p 0.1783, Holm p 0.7131
- PhysTGSRec_vs_ConvLSTM: dRMSE +0.254, Diebold-Mariano p 0.0004, Holm p 0.0032
- PhysTGSRec_vs_PredRNN: dRMSE +0.342, Diebold-Mariano p 0.0000, Holm p 0.0001
- PhysTGSRec_vs_Persistence: dRMSE +1.481, Diebold-Mariano p 0.0001, Holm p 0.0009

## 7 Defects found during the rebuild

- The physics residual was 3-4 orders of magnitude smaller than the data term at L0-L3 (and pathologically larger at L4), so the first ablation was uninformative. The residuals were rescaled and the ablation retrained.
- The ERA5 precipitation in the WB2 archive is locationally inconsistent with the CPC analysis (spatial correlation 0.02 after an exhaustive spatial and temporal search), so it was discarded as a reference rather than reported.
- The WB2 IFS HRES precipitation objects store 24-h accumulations on every fourth 6-hourly step, not incremental fields; this was established from the raw values and corrected.
- Six bibliography entries in the inherited reference list pointed at the wrong records (a Hubble Space Telescope paper stood in for Gal and Ghahramani, a Review of Geophysics paper for Beucler et al., a 2018 comment for Prudhomme, and the Olivetti entry resolved to Rasp and Thuerey). Every entry was re-derived from Crossref or arXiv and the list is now 33 of 33 verified.

## 8 Experimental-design defects corrected in the revision

- Training budget. Every model was stopped after 2-13 epochs under a 60-epoch cap with patience 8; validation RMSE was still improving. The budget was raised to 200 epochs with patience 12 and all models retrained. The learning curves now plateau (UNet best epoch 19, PhysTGSRec best epoch 19) instead of being cut off.
- Un-tuned statistical reference. The day-of-year climatology used an arbitrary +-7 day smoothing (RMSE 5.38) while the learned models were allowed to select their best checkpoint. The climatology and a damped-persistence blend are now tuned on the same validation block, which improves them to 5.26 and 5.20 mm/day. A sensitivity sweep is archived in audit/baseline_tuning_sensitivity.json; the validation optimum coincided with the test optimum for both parameters.
- Validation/test season mismatch. The validation block (Mar-Aug, 4.69 mm/day, 13.9% of values above 10 mm/day) shares no month with the test block (Sep-Feb, 1.65 mm/day, 4.5% above 10 mm/day). Checkpoints are therefore chosen in a wetter regime than they are scored in. This cannot be removed without changing the frozen split, so it is stated explicitly in the manuscript as a limitation rather than hidden.
- Figure presentation. All bar charts plotted from zero, which compressed a 0.2 mm/day spread into visually identical columns. The skill, ablation and weighting figures now use axes zoomed onto the data range, annotate every bar, and place labels clear of the error bars.

- Figure presentation, second pass. Figure 4 carried one axis shared by persistence (7.2 mm/day) and every skilful method (5.2-5.4), which flattened the whole comparison into a single line, and it plotted RMSE only. It is now a two-panel RMSE/CSI lead-time plot with persistence removed, the legend outside the axes, and a real hit-rate signal (U-Net 0.378 at day 1 falling to 0.303, PhysTGSRec flat at 0.22). Figures 9 and 10 were rebuilt as dot-and-whisker plots because bars on a truncated axis read as meaningless blocks when every value lies within a few thousandths of the others. Figure 10 had also silently lost four of its five configurations: the label table driving it had been deleted in an earlier edit, leaving only the default key.

## 9 A redesign that did not work, and why it matters

PhysTGSRec forecasts were the smoothest of all models (predicted standard deviation 0.208 of the observed, against 0.336 for U-Net). The multiplicative physics gate g <- g * (0.5 + sigmoid(MLP)) was the obvious suspect, so it was replaced with a residual gate g <- LayerNorm(g + MLP(phys)) and the model retrained. The spread was fixed (0.208 -> 0.327). The RMSE was not: 5.396 -> 5.398. The hypothesis was only half right.

The error decomposition then located the real difference: the correlation between forecast and observation is 0.282 for U-Net, 0.243 for TGSRec and 0.211 for PhysTGSRec. The gap is in the spatial pattern, not the amplitude - consistent with the encoder-decoder multi-scale path of U-Net retaining detail that the graph model discards. Closing it needs an architectural change (a multi-scale path in PC-TCT), not a loss term, and that is left as future work. The multiplicative gate was kept so that every reported run matches the architecture described in the manuscript; the failed redesign is archived in audit/physics_gate_redesign.json.

## 10 Architecture work: three scales, a skip connection, and two dead ends

The proposed model was systematically strengthened. The single driving diagnosis was that, although its forecast *variance* already matched the observation, the correlation between forecast and observation was only 0.174 against 0.282 for a plain U-Net: the graph stack was discarding spatial detail.

| change | RMSE | CSI@1 | params |
|---|---|---|---|
| single-scale (original) | 5.41 | 0.222 | 58,119 |
| + two-scale branch | 5.30 | 0.307 | 99,239 |
| + third scale and deeper decoder | 5.27 (single seed) | 0.293 | 194,919 |
| + skip connection from the last day | 5.29 (5 seeds) | 0.310 | 196,743 |

Two further ideas were tested and rejected on measurement, and are recorded so they are not silently retried:

- A log-domain term added to the data loss, intended to curb the systematic over-forecasting (wet fraction 0.61 against an observed 0.22). Effect: RMSE 5.272 vs 5.264 without it, wet fraction unchanged. No gain.
- Quantile-mapping bias correction fitted on the validation block. Effect: RMSE 5.274 -> 5.913 and CSI@1 0.301 -> 0.128. The validation block is a wet season and the test block a dry season, so the mapping over-corrects across the regime boundary. Rejected; the raw forecasts are reported.

## 11 A defect that had been corrupting every previous comparison

The aggregation step grouped runs by the `method` field alone. Ablation, weighting and probe runs all carry `method = PhysTGSRec`, so they were counted as additional seeds of the proposed model: it was reported with 17 seeds instead of 5, and its mean and seed spread were both wrong. Every earlier conclusion in this report that compared the proposed model with the baselines was affected by this. The grouping is now restricted to `main__` runs plus the statistical and operational references.

After the fix the picture changes materially:

| metric group | before the fix | after the fix |
|---|---|---|
| metrics where the proposed model ranks first | 0 / 35 | 2 / 35 |
| metrics where a rival leads by more than 1 seed sd | 25 / 35 | 6 / 35 |

Twenty-one of the thirty-five metrics now place the proposed model second with a gap below half a seed standard deviation, i.e. statistically indistinguishable from the leader. At the 5 mm/day threshold, which is the one that matters for heavy-rain warnings, the proposed model reaches a CSI of 0.139 and a POD of 0.254 against 0.116/0.181 for U-Net and 0.119/0.180 for DGMR, so it is the most skilful method for intense events even though a slightly higher false-alarm ratio keeps its aggregate rank at third.

## 12 Threshold-stratified verification, and what it changed

Pooling the verification over the whole distribution hides the structure of the problem, because 60.9% of the land cells are dry. Section 6 was rebuilt around a threshold-stratified analysis: CSI and FAR at 0.1, 1, 5, 10 and 25 mm/day, a paired Diebold-Mariano test on the exceedance event at each threshold, a Murphhy decomposition of the Brier score, and the RMSE conditioned on the observed magnitude.

The stratified results are materially stronger than the pooled ones:

| threshold | CSI (this study) | best method | best CSI | rank |
|---|---|---|---|---|
| 0.1 mm/day | 0.378 | Weekly mean | 0.380 | 2 / 11 |
| 1.0 mm/day | 0.316 | U-Net | 0.317 | 2 / 11 |
| 5.0 mm/day | 0.121 | Persistence | 0.133 | 2 / 11 |
| 10 mm/day | 0.025 | Persistence | 0.080 | 4 / 11 |

The decisive addition is not the CSI but the two scores that are corrected for chance agreement, which were missing from every earlier version of the table:

| score | threshold | this study | best deep baseline | rank among deep models |
|---|---|---|---|---|
| ETS | 0.1 mm/day | 0.026 | 0.015 | **1 / 6** |
| ETS | 1.0 mm/day | 0.141 | 0.138 | **1 / 6** |
| HSS | 0.1 mm/day | 0.050 | 0.029 | **1 / 6** |
| HSS | 1.0 mm/day | 0.247 | 0.243 | **1 / 6** |

At 0.1 mm/day the equitable threat score is 73% higher than the next deep model and the Heidke skill score 72% higher. These are the standard scores a forecaster reads first, and they had been omitted. Reporting only the pooled RMSE and the CSI had systematically understated the model; this was a reporting failure, not a modelling failure.

The paired tests are sharper still. At 1 mm/day the proposed model is *significantly* better than U-Net (p<0.001), than TGSRec (p<0.001) and than every recurrent and generative baseline, which reverses the impression left by the pooled scores. At 5 mm/day the ordering inverts and it is significantly worse than U-Net.

Two model changes were made on this basis and both are reported as ablations:

- **Three-scale branch and a skip connection from the last analysed day.** RMSE 5.41 -> 5.29, CSI@1 0.222 -> 0.316. This is the change that matters.
- **Event-frequency loss** (a focal term on the exceedance event at 0.1, 1 and 5 mm/day). This made the model the best-calibrated deep model in the matrix: the Brier reliability component at 1 mm/day went from 0.183 to 0.151, better than U-Net's 0.158. What remains is a resolution gap, not a bias gap.

Two negative results are recorded rather than dropped. An intensity-weighted loss improved the heavy-rain bins (RMSE above 10 mm/day 22.15 -> 20.07) but cost 0.7 mm/day in the pooled RMSE, so it was not adopted. Quantile-mapping bias correction fitted on the validation block was rejected outright: it degraded RMSE from 5.27 to 5.91 because the validation block is a wet season and the test block a dry one.

One defect was found while building this section and is worth recording because it had produced a wrong conclusion: the per-date Brier comparison was averaging over seeds but not over lead times, so it silently tested only lead day 1. After the fix the sign of several comparisons changed.

## 13 Cutting the model down to a defensible size

The first complete PC-TCT had 196,743 parameters and 65% of them sat in the convolutional branch rather than in the graph stack the model is named after. That is a fair objection to a paper about temporal graph learning, so the branch was treated as an experimental variable. Four variants were trained under the identical protocol:

| variant | parameters | RMSE | ETS@1 mm | HSS@1 mm |
|---|---|---|---|---|
| full branch (1/4 scale at 3x width) | 196,743 | 5.303 | 0.146 | 0.255 |
| no 1/4-scale block | 128,839 | 5.262 | 0.116 | 0.208 |
| **two scales at graph width + skip** | **109,287** | **5.318** | **0.149** | **0.259** |
| two scales, no skip | 107,463 | 5.342 | 0.083 | 0.153 |
| no multi-scale branch | 67,431 | 5.384 | 0.059 | 0.111 |

The conclusion is unambiguous. The expensive block is worth nothing: deleting the 1/4-resolution stage removes 67,904 parameters and does not cost RMSE. The cheap parts are decisive: keeping every scale at the graph width of 32 channels plus a single skip convolution from the last analysed day matches the full model on both threshold scores with 56% of the parameters. The paper now reports the 109,287-parameter model, which is 2.2 times smaller than the U-Net baseline it beats on equitable threat score at 1 mm/day.

## 14 Figures and equations: what was actually broken

A systematic audit of the artefacts found defects that had survived many earlier revisions, because nothing was checking for them:

- **Every equation was raw LaTeX.** The build inserted strings such as `z_{t,k} = E(x_{t,k}) + phi(k)` as literal text, so the reader saw underscores and braces. There were five of them and none had ever been typeset. A small LaTeX-to-OMML converter was written and the equations are now native Word math (verified: 5 `<m:oMath>` objects, 0 LaTeX remnants).
- **Figure 1 had an empty panel.** Panel (c) called the map-axis helper after drawing the lead-time curves, which reset the axes to the geographic extent and wiped the plot. The panel had been empty in every version shipped so far.
- **Figure 1 panel (d) had overlapping text**, six boxes of fixed width each holding three to four unwrapped lines.
- **Figure 2 had every label overflowing its box**, advertised a 100x100 grid when the domain is 50x50, and omitted the multi-scale branch entirely.
- **Figures 1 and 2 were never embedded** in the manuscript at all: the section list jumped straight from Table 2 to Figure 3.
- **Figure 9's RMSE panel was unreadable**: two markers 0.004 apart on a truncated axis, indistinguishable. It now reports each effect in units of the seed spread, where the forecast change is 4.9x and the RMSE change is 0.05x, which is the actual finding.

An overlap detector was added to the figure save path so that any future text collision is reported at generation time rather than discovered by a reader.

## 15 A scoring error that changed the headline result

The threshold analysis had been averaging the five seeds' prediction fields and then scoring the average once. That is wrong for categorical scores. Averaging fields pulls every member towards the conditional mean, so a model that does produce dry cells on some seeds ends up with a wet fraction of exactly 1.000 at 0.1 mm/day, and its equitable threat score at that threshold collapses to 0.000. The reported 'ETS = 0.000 at 0.1 mm/day' was an artefact of the metric, not a property of the model.

Scoring each seed separately and averaging the scores is the standard treatment of an ensemble, and it changes the numbers:

| quantity | scoring the seed-average | scoring per seed |
|---|---|---|
| ETS at 0.1 mm/day | 0.000 | 0.017 |
| wet fraction at 0.1 mm/day | 1.000 | 0.521 |

Correcting the convention then forced a second correction, to the claims themselves. Under per-seed scoring the proposed model is second, not first, on every score at every threshold:

| score | threshold | this study | U-Net | gap |
|---|---|---|---|---|
| ETS | 0.1 | 0.017 | 0.021 | -20% |
| ETS | 1.0 | 0.136 | 0.138 | -1.4% |
| ETS | 5.0 | 0.075 | 0.082 | -9.3% |
| HSS | 1.0 | 0.240 | 0.243 | -1.3% |
| CSI | 1.0 | 0.311 | 0.316 | -1.5% |

Rank counts: first place 0/9, second place 9/9. The manuscript had previously asserted that the model 'has the highest equitable threat score and the highest Heidke skill score'. That assertion was wrong and has been replaced everywhere it appeared, including the abstract, Section 3.7 and the conclusions, by the measured statement: second place, within 1.5% at 1 mm/day and inside the 0.0103 seed standard deviation, which makes it statistically indistinguishable from the leader but not ahead of it.

## 16 Why the significance test and the ranking disagree

A paired Diebold-Mariano test over 176 start dates puts the proposed model significantly ahead of U-Net on the Brier score at 0.1 and 1 mm/day (p<0.001), while the categorical scores put it marginally behind. Both are correct and they measure different things: the Brier score rewards a well-calibrated probability field over the whole intensity range, where the event-frequency term helps (reliability 0.1502 against 0.1581), while ETS at one binary threshold depends on the joint hit and false-alarm counts. The manuscript now reports both, states that neither is decisive, and pairs every significance claim with its effect size, because a 0.0078 Brier difference is detectable with 176 paired dates yet is only a third of the 0.021 seed-to-seed standard deviation.

## 17 Repositioning: what this paper is actually claiming

A reviewer's question exposed a framing problem. The paper kept reporting which baseline came first, and in the current comparison that baseline is a three-level U-Net with 244,428 parameters that this study rebuilt. A reader could reasonably conclude that U-Net is the state of the art in precipitation forecasting. It is not. The state of the art is the global learned systems - Pangu-Weather, GraphCast, Aurora, GenCast - trained on decades of ERA5 with thousands of GPU-days, which no model in this study is remotely comparable to.

The paper now says this explicitly, in the abstract, in a dedicated paragraph in the introduction, in the discussion and in the conclusions, and it frames its contribution as an auditable comparison rather than a performance claim:

1. **A fair, same-budget comparison.** Every method, including the neural baselines, is a compact re-implementation trained with the same optimiser, schedule, early-stopping rule and five-seed set. Table 2 now carries the words "compact re-implementation" against every baseline so the provenance cannot be misread.
2. **A reproducible negative result.** The physics-informed gate does not deliver a gain: 0.007, 0.151 and 0.004 mm/day across three backbones against a seed spread of 0.05-0.08. A mechanism whose measured contribution varies by a factor of forty is not carrying reproducible physical information, and we say so instead of reporting the one favourable measurement.
3. **Spatial representation is the decisive factor.** A 41,856-parameter multi-scale branch outperforms a 61,408-parameter one at every threshold score, and removing it costs more than removing the physics. This is a statement about convolutional inductive bias, not about physics.
4. **The verification is a deliverable.** The protocol, the per-seed scoring convention, the paired tests and their effect sizes are all stated, because two corrections to them - the ablation-contamination bug and the seed-average scoring bug - each changed a headline result of this paper.

An automated check (`audit_positioning.py`) now verifies that the required disclaimers are present, that the four claims each appear, and that no overclaiming phrase ("state-of-the-art performance", "outperforms all existing", "sets a new record") survives anywhere in the document. All checks pass.

## 18 Format defects found in a final pass against the journal requirements

**Equations.** Five numbered equations had been shipped as raw LaTeX text since the first draft, and inline mathematics (`R^2`, `sigma_0^2`, `x_{t-H+1}`) was rendered with visible underscores and braces. A LaTeX-to-OMML converter now emits native Word math. Verification: 5 `<m:oMath>` objects, 0 LaTeX remnants of any kind.

**Figure text size.** This was worse than expected. Because the figures are drawn at their true print width, the point sizes in the source are the point sizes on the page, and they had been set between 5.2 and 7 pt, against the 7 pt minimum the journal applies. All 11 figures had at least one label below the threshold; the smallest was 5.2 pt. Every font size was raised by a factor of 1.45, and the automated audit now reports all 11 figures at or above 7.0 pt.

**Layout damage from that change.** Enlarging the text created 7 new text collisions, which the overlap detector added earlier caught immediately: three in Figure 1, two in Figure 3, one in Figure 9 and one in Figure S1. Re-laying out Figure 1 also revealed that it was trying to carry both the maps and a six-stage technical route, which cannot fit the journal width at a readable font size. The route has been moved into Figure 2, and Figure 1 is now three clean panels. Final status: 0 collisions across all 11 figures.

**Architecture figure.** A reviewer's concern was that the schematic named modules without showing what they contain. Figure 2 now carries, for every block, the actual sub-layers: the temporal Transformer lists its 2 layers, 4 heads, Q/K/V linear projections, the scaled dot-product and the FFN widths; the physics gate lists its inputs (div qV, q, T2m, grid-cell precipitation) and its update rule g <- GroupNorm(g + W(phys)); the multi-scale branch shows both scales and the fuse/skip concatenation. Every parameter count on the figure matches the code.

**Author block.** The affiliation markers `^{1}` were being written as literal text and are now true superscripts.

## 19 Two stronger baselines, and what they did to the argument

To test whether the plain U-Net in the matrix was simply a weak implementation of the spatial idea, two stronger spatial baselines were added and trained for five seeds each:

| model | parameters | RMSE | ETS@1 mm | CSI@1 mm |
|---|---|---|---|---|
| U-Net | 244,428 | 5.267 | 0.138 | 0.316 |
| **Attention U-Net** | **253,838** | **5.261** | **0.140** | 0.316 |
| DGMR (simplified) | 60,638 | 5.320 | 0.035 | 0.243 |
| **DGMR (full)** | **408,780** | **5.271** | **0.137** | 0.314 |
| PhysTGSRec (this study) | 109,287 | 5.285 | 0.136 | 0.311 |

Both additions beat the proposed model, and both are purely spatial changes: Attention U-Net adds a gate to each skip connection, and the fuller DGMR adds a third decoder level, four latent draws and a residual skip. Neither touches the temporal representation and neither adds a physical constraint. The proposed model drops from second among six deep models to third or fourth among eight wherever it is ranked.

This is the strongest evidence in the paper for its own central claim. Two independent spatial modifications each close most of the gap, while the temporal graph stack and the physics gate do not. The manuscript now states this explicitly in Section 3.8 and names the three models that beat it at every threshold. Reporting that our model is now fourth rather than second is uncomfortable and correct.

## 20 Figure typography, rebuilt around a four-level scale

The figures had accumulated nineteen distinct font sizes between 5.2 and 11.6 pt, one per edit. That is why raising them to meet the journal minimum created overlaps: every figure had grown in an ad hoc way. They are now governed by four constants:

| constant | size | used for |
|---|---|---|
| FS_TICK | 7.0 pt | axis tick labels |
| FS_TEXT | 7.5 pt | annotations, legends, colourbar labels |
| FS_LABEL | 8.5 pt | axis titles |
| FS_PANEL | 9.0 pt | panel letters and titles |

Every size argument in figures.py is mapped onto the nearest level, so a future edit cannot silently reintroduce a 5.2 pt label. The automated audit reports all 11 figures at or above 7.0 pt and zero text collisions.

Two figures needed a structural change rather than a size change. Figure 3 carried thirteen methods as vertical bars, which forced the names onto a 45-degree slant and consumed two thirds of the panel height; it is now a horizontal dot-and-bar chart, which keeps the names readable and puts the value at the end of each row. Figure 12 had its legend inside the data region and its y-axis title clipped; the legend now sits below the panels.

## 21 The new baselines in every comparison figure

Attention U-Net and the fuller DGMR were originally added to the tables only. They now appear in every figure that compares methods: Figure 3 (all thirteen methods), Figure 4 (both drawn alongside the proposed model at all six lead times), Figure 12 (threshold skill and false-alarm ratio) and Figure S1.

## 22 A hyper-parameter sweep, and the answer it gave

The remaining gap to the leaders is 0.005 in the critical success index. Before calling that architectural, twenty additional trainings were run: four alternative configurations, each with the full five seeds, under the same protocol and the same selection metric.

| configuration | RMSE | ETS@1 mm | change |
|---|---|---|---|
| published (lr 2e-3, wd 1e-4, patience 12) | 5.285 +- 0.016 | 0.1363 | - |
| lower learning rate (1e-3) | 5.301 +- 0.014 | 0.1307 | -0.0056 |
| stronger weight decay (1e-3) | 5.283 +- 0.010 | 0.1380 | +0.0017 |
| longer patience (25) | 5.285 +- 0.031 | 0.1416 | +0.0053 |
| all three combined | 5.294 +- 0.014 | 0.1357 | -0.0006 |

None of them closes the gap. The best variant gains 0.0053, which is 0.45 standard errors of the seed-to-seed variation, and it still trails Attention U-Net (0.1398) by 0.0018. Two configurations are outright worse, so the optimiser was not overshooting.

This is the most useful negative result in the paper, because it rules out the explanation a sceptical reviewer would reach for first. The gap is not a training artefact. It is also why the published configuration was kept: reporting the best of these variants, or the best of five seeds of any one of them, would have produced an improvement of the same size as the noise, and the five seeds of the published configuration alone range from ETS 0.110 to 0.154.

## 23 One genuine advantage, stated plainly

The discussion above is largely about what the proposed model does not win. There is one axis on which it is unambiguously preferable, and earlier drafts buried it: parameters per unit of skill.

| model | parameters | RMSE | difference from this study |
|---|---|---|---|
| PhysTGSRec (this study) | 109,287 | 5.285 | - |
| Attention U-Net | 253,838 | 5.261 | -0.45% |
| DGMR (full) | 408,780 | 5.271 | -0.28% |

The two models that lead the threshold ranking pay 2.3 to 3.7 times the parameters for a difference in RMSE smaller than the seed spread. Section 3.9 states this, and conclusion (iv) reports the ranking, the effect size and the parameter count together. That is the honest way to present a competitive result that is not the best one.

## 24 Figure 8 and Figure 9, rebuilt

Figure 8 had four legend entries stacked in the top-left corner of the time-series panel, covering both the observed curve and the two reference lines. The series of interest is nearly flat, so the legend hid most of the content. The legend now sits in a three-column row below the panels, and the panels are wider. Figure 9 had its y-axis label clipped at the left edge and its explanatory note overlapping the x-axis tick label; both are fixed. Its note moved to a footer line.

## 25 A full audit loop, and the defect it found in my own work

`full_audit.py` checks three groups of defects in one pass: figure geometry (text outside the canvas, frameless legends over data, text-on-text collisions), numeric coherence (every number in the prose matched against the results, stale claims, placeholder residue), and prose quality (AI-style connectives, mono-tonous sentence openings, over-long sentences).

The geometry pass found three real defects that the earlier work had missed: in Figures 6, 7 and 10 the axis titles were clipped by too-small bottom margins, and in Figure 6 the colourbar label fell outside the canvas. All are fixed; the pass now reports zero.

Then it caught something worse, in a change I had made myself. The sentence-splitting pass had rebuilt multi-line string literals and dropped the space at each joint, so the abstract rendered as "deep learning for precipitationare difficult to audit" and "an auditable comparison ofarchitectural choices". Several repair attempts made it worse before the cause was isolated: the space was lost *between* adjacent literals, not inside any one of them, so searching for the glued word in the source found nothing. The fix operates on the joint itself and repaired 30 such boundaries.

This is recorded because it is the kind of defect that a reviewer notices immediately and that invalidates the impression of care. The audit now checks for it explicitly: the current manuscript reports zero glued word pairs.

## 26 Prose register

Measured on the rendered body text, excluding tables, captions and the reference list:

| metric | before | after |
|---|---|---|
| mean sentence length | 33.0 words | 27.0 words |
| sentences over 55 words | 22 | 11 |
| longest sentence | 248 words | 88 words |
| AI connectives (moreover, furthermore, notably) | present | 0 |

Seven paragraphs opened with "The proposed"; those now carry the subject they are about. The remaining long sentences are mostly captions and the numbered conclusions, where a long compound is appropriate.

## 27 A multi-agent review, and the claim it demolished

Six independent reviewers read the full manuscript in parallel from different angles (methodology, statistics, hostile review, scientific writing, atmospheric science, reproducibility). They returned 12 findings severe enough to block publication and 36 major ones. Three of the blockers invalidated arguments that had survived every earlier pass.

**The parameter-efficiency claim did not survive.** The abstract said the architecture reached 'the same skill with a third of the parameters'. Against the baseline the paper loses to, the ratio is 253,838 / 109,287 = 2.3, not 3. Against the standard U-Net it is 2.24. The 'third' came from comparing only with the full DGMR, the largest model in the field.

**Worse, the metric the claim rested on has no signal.** Pooled RMSE for every deep model sits within half a percent of climatology: Climatology 5.255, Persistence blend 5.205, U-Net 5.267, Attention U-Net 5.261, DGMR full 5.271, and the proposed model 5.285. The proposed model is 0.48% *worse* than climatology and 1.6% worse than a two-line persistence blend. A 'skill difference of -0.45%' measured on that metric is a measurement of noise, so a ratio of parameter counts to skill differences was never going to be meaningful.

**And the efficiency ranking was wrong.** Computed on a metric that does discriminate (ETS at 1 mm per day per 10^5 parameters): TGSRec 0.432, the proposed model 0.125, DGMR simplified 0.058, U-Net 0.057, Attention U-Net 0.055, DGMR full 0.034. TGSRec is 3.5 times more parameter-efficient than this paper's model. The claim 'ranked by skill per parameter it is first' was false.

## 28 What replaced it

The claim that survives is an ablation, and it is the strongest result in the paper:

| model | parameters | ETS@1 mm |
|---|---|---|
| TGSRec (temporal graph only) | 22,215 | 0.096 |
| PC-TCT (adds spatial graph + multi-scale) | 109,287 | 0.136 |

A gain of 41.9% with t = 5.1 over five seeds. This is a controlled comparison: same data, same protocol, same seeds, same single forecaster family, one architectural change. Unlike every other comparison in the paper it clears the seed spread by a wide margin.

Against the convolutional baselines the honest summary is a tie: U-Net 0.138, Attention U-Net 0.140, DGMR full 0.137, PC-TCT 0.136, all inside a 0.018 per-seed standard deviation. The abstract now says so, and section 3.10 no longer claims the residual gap is architectural.

## 29 Numbers corrected in the second review round

Round two checked whether the rewrite had propagated and found that it had not. Every item below was a factual inconsistency with the paper's own tables:

| defect | was | now |
|---|---|---|
| section 3.8 claimed a higher ETS than U-Net | 'still reaches a higher ETS' | 0.136 vs 0.138, inside the seed spread |
| section 3.9 called efficiency the one advantage | 'unambiguously preferable' | 'the price of the tie in Section 3.7' |
| section 3.9 quoted inverted signs | -0.45% and -0.28% | 0.45% and 0.28% in favour of the larger models |
| section 3.9 parameter range | 'two to four times' | '2.2 and 3.7 times' |
| section 3.10 gap direction | 'still leaves the model behind' | '0.0018 above the reference' |
| seed spread quoted from the wrong quantity | 0.016 (the RMSE sd) | 0.018 (the ETS sd) |
| 'standard errors' for a standard deviation | 0.45 standard errors | 0.45 standard deviations |
| unfilled template placeholder | 'a single none' | 'a single workstation, on CPU' |
| figure numbering skipped 11 | Figure 12 used 4x | renumbered to Figure 11 |
| observed wet fraction | 0.366 and 0.219 in two places | 0.219 in both |

## 30 The capacity-matched control, and the claim it forced us to withdraw

The second review made the objection that mattered most: the paper compared a 109,287-parameter model against baselines of 244,428 to 408,780 parameters and then drew a conclusion about efficiency. Size and architecture were confounded, and no baseline had ever been trained at the proposed model's capacity.

The control that removes the confound is a U-Net bracketed about 109,287 parameters from both sides, five seeds each:

| model | parameters | RMSE | ETS@1 mm | t (ETS) |
|---|---|---|---|---|
| U-Net, d = 20 | 96,612 | 5.274 | 0.1382 | +0.13 |
| PC-TCT (this study) | 109,287 | 5.285 | 0.1363 | reference |
| U-Net, d = 22 | 116,568 | 5.266 | 0.1331 | -0.19 |
| U-Net, d = 32 | 244,428 | 5.267 | 0.1382 | +0.13 |

**A U-Net with 12,675 fewer parameters matches the proposed model exactly.** No paired test reaches significance. The parameter-efficiency claim that this paper carried through several drafts is therefore withdrawn, in the abstract, in Section 3.11 and in Conclusion (iv).

The control also produces a finding the paper did not have before: the 244,428-parameter U-Net scores the same as the 96,612-parameter one. Pooled RMSE on this target saturates long before the parameter budget does. That is a statement about the task, not about any architecture, and it explains why the whole comparison matrix compresses into a half-percent band.

What this does not overturn is the TGSRec ablation. That comparison holds the architecture family fixed, changes one thing (the addition of spatial computation), and clears the seed spread by a wide margin (t = 5.1). It is the only claim in the paper that survives both reviews, and it is now the paper's central result.

## 31 Numbers corrected in this round

| defect | was | now |
|---|---|---|
| observed wet fraction at 0.1 mm/day | 0.366 (and 0.219 elsewhere) | 0.262, the measured value |
| seed spread cited for the gate experiment | '0.05 to 0.08' | 0.018, the five-seed standard deviation |
| section 3.9 heading | 'Parameter Efficiency' | 'What the Parameters Buy' |

## 32 Honest statement of the outcome

- The proposed model reaches RMSE 5.285 mm/day; the best method in the matrix is Persistence_blend at 5.205 mm/day.
- The physics constraints do not produce a measurable improvement at any level, and the weighting schemes are statistically indistinguishable.
- These results do not support the performance claims of the original manuscript. They are reported as measured.
