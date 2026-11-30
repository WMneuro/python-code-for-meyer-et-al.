"""A deliberately literal port of the CS1-US branch of EBCC_CSV.m.

Loops, 1-based bin numbers and variable names follow the MATLAB script so
the two can be compared line by line. Tests check the real implementation
(meyer_et_al.analysis.ebcc) against this. Only change from the script:
% pre-CS blinks is divided by the number of trials in the session.
"""

import math

import numpy as np


def matlab_round(x):
    return math.floor(x + 0.5)


def score_cs1_us(ebcc_matrix, numtrials, binwidth, CS1_US_list,
                 Trial1Start=200, CS1onset=500, CS1alpha=580, CS1early=580,
                 US1onset=975, US1offset=1040, CS1scoring_period=975,
                 AbsThresh=0.5, Badcriterion=0.5, Spontcriterion=0.5, output_bins1=15):
    M = lambda i, j: ebcc_matrix[i - 1][j - 1]  # 1-based access  # noqa: E731
    seg = lambda i, a, b: [M(i, j) for j in range(a, b + 1)]  # MATLAB a:b  # noqa: E731

    Trial1Start_bin = matlab_round(Trial1Start / binwidth)
    CS1onset_bin = matlab_round(CS1onset / binwidth)
    CS1alpha_bin = matlab_round(CS1alpha / binwidth)
    CS1early_bin = matlab_round(CS1early / binwidth)
    US1onset_bin = matlab_round(US1onset / binwidth)
    US1offset_bin = matlab_round(US1offset / binwidth)

    numspont2 = numtype2 = numstartle2 = numearlyCR2 = numCR2 = 0
    CR2mag, CR2amp, CR2onset, CR2peak, UR1amp = [], [], [], [], []
    status = [0] * numtrials
    per_trial = {}
    for i in range(1, numtrials + 1):
        if i not in CS1_US_list:
            continue
        base = seg(i, Trial1Start_bin, CS1onset_bin - 1)
        CRcriterion = sum(base) / len(base) + AbsThresh
        if max(base) >= Spontcriterion:
            numspont2 += 1
            status[i - 1] = -1
        if max(base) < Badcriterion:
            numtype2 += 1
            rec = {"startle": False, "early_cr": False, "cr": False}
            CR2mag.append(0.0)
            for j in range(CS1onset_bin, CS1alpha_bin + 1):
                if M(i, j) >= CRcriterion:
                    numstartle2 += 1
                    rec["startle"] = True
                    break
            for j in range(CS1alpha_bin + 1, CS1early_bin + 1):
                if M(i, j) >= CRcriterion:
                    numearlyCR2 += 1
                    rec["early_cr"] = True
                    break
            for j in range(CS1early_bin + 1, US1onset_bin - 1 + 1):
                if M(i, j) >= CRcriterion:
                    numCR2 += 1
                    CR2onset.append(j * binwidth - CS1onset)
                    window = seg(i, CS1early_bin + 1, US1onset_bin - 1)
                    x = max(window)
                    t = window.index(x) + 1
                    CR2mag[-1] = x
                    CR2amp.append(x)
                    CR2peak.append((t - 1) * binwidth + (CS1early - CS1onset))
                    status[i - 1] = 1
                    rec.update(cr=True, cr_onset_ms=CR2onset[-1], cr_peak_ms=CR2peak[-1], cr_amp=x)
                    break
            ur = seg(i, US1offset_bin, US1offset_bin + matlab_round(100 / binwidth))
            UR1amp.append(max(ur))
            rec["ur_amp"] = UR1amp[-1]
            rec["cr_mag"] = CR2mag[-1]
            per_trial[i] = rec
    for i in per_trial:
        per_trial[i]["category"] = status[i - 1]

    size_of_bins1 = (CS1scoring_period - CS1onset) / output_bins1
    CR1bins = [0] * output_bins1
    for onset in CR2onset:
        x = 1
        while onset > size_of_bins1 * x:
            x += 1
        CR1bins[x - 1] += 1

    n_session = len([i for i in range(1, numtrials + 1) if i in CS1_US_list])
    std = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
    summary = {
        "pct_cr": numCR2 / numtype2 * 100,
        "pct_startle": numstartle2 / numtype2 * 100,
        "pct_early_cr": numearlyCR2 / numtype2 * 100,
        "pct_pre_cs_blink": numspont2 / n_session * 100,
        "cr_mag": float(np.mean(CR2mag)),
        "cr_amp": float(np.mean(CR2amp)),
        "cr_onset_ms": float(np.mean(CR2onset)),
        "cr_onset_sd_ms": std(CR2onset),
        "cr_peak_ms": float(np.mean(CR2peak)),
        "cr_peak_sd_ms": std(CR2peak),
        "ur_amp": float(np.mean(UR1amp)),
        "bins": CR1bins,
        "n_scored": numtype2,
        "n_cr": numCR2,
    }
    return per_trial, summary
