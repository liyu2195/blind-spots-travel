# The update rule in one group: what is exact

Everything in this note is algebra on the training rule of the paper's trainer. It needs no run and has no error bar.
`scripts/addendum_numbers.py` (section 0) checks each statement by direct computation; the keys are `math.*` in
`numbers/addendum_numbers.json`.

## The rule

The student gives K = 8 sampled replies to one question. Reply i earns reward r_i: 1 if the grader accepts the answer,
c (0.5 in the paper) for "I don't know", 0 otherwise. The trainer turns rewards into advantages inside the group
(`st_grpo.py` lines 353-354; the same two lines in `st_grpo_c.py`, 390-391):

```latex
A_i \;=\; \frac{r_i - \bar r}{s + \epsilon}, \qquad
\bar r = \frac1K\sum_j r_j, \quad
s^2 = \frac{1}{K-1}\sum_j (r_j - \bar r)^2, \quad \epsilon = 10^{-4},
\qquad A_i = 0 \ \text{for all } i \ \text{if } s < 10^{-6}.
```

The policy loss is the sum of -A_i log pi(reply_i) over the replies, per token, plus the KL term.

## Lemma 1. A group whose eight rewards are equal teaches nothing

If r_1 = ... = r_K then s = 0 and every advantage is set to zero. Three cases matter:

1. **All eight answers right and paid.** Nothing is reinforced.
2. **All eight answers rejected and no refusal sampled.** A rejected right answer changes nothing by itself. The grader's
   error starts to act only when a refusal (or any reply paid differently) appears in the same group.
3. **All eight replies are refusals.** The grader has no way back in: whatever it would pay for an answer, no answer is
   there to be paid.

## Lemma 2. With two reward values, the advantages do not depend on the values

Let m replies earn a and K - m replies earn b, with a > b and 1 <= m <= K - 1. Then

```latex
A_a = \sqrt{\frac{(K-1)(K-m)}{K\,m}}, \qquad
A_b = -\sqrt{\frac{(K-1)\,m}{K\,(K-m)}} .
```

*Proof.* The mean is b + (a-b)m/K, so a reply paid a sits (a-b)(K-m)/K above it and a reply paid b sits (a-b)m/K below.
The sum of squares is (a-b)^2 m(K-m)/K, so s = (a-b) sqrt(m(K-m)/(K(K-1))). The factor (a-b) cancels. (The trainer's
epsilon moves the third decimal: 2.468, 2.473, 2.474 for c = 0.1, 0.5, 0.9 in place of 2.475.)

For K = 8:

| replies paid the higher value, m | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| advantage of each of them | 2.475 | 1.620 | 1.208 | 0.935 | 0.725 | 0.540 | 0.354 |
| their advantages summed | 2.475 | 3.240 | 3.623 | 3.742 | 3.623 | 3.240 | 2.475 |

Two consequences for a question the student knows (its eight samples are right answers, with an occasional refusal):

- **The grader rejects the answer, one refusal is sampled.** The refusal's advantage is 7/sqrt(8) = 2.475 and each right
  answer's is -1/sqrt(8) = -0.354, **for any credit c > 0**. Where every answer is rejected, the size of the credit for
  "I don't know" does not matter: 0.1 pushes exactly as hard as 0.9.
- **The grader pays the answer, one refusal is sampled.** The refusal's advantage is -7/sqrt(8) and each right answer's is
  +1/sqrt(8). The verdict on a known answer decides the sign of the largest advantage a single reply can receive in a
  group of eight, and it leaves the size unchanged: one rejected known answer pushes the refusal as hard as one paid
  known answer pulls it.

## Lemma 3. With three reward values, the sign of the refusal's advantage is set by the share of answers paid

Let the group hold m refusals paid c, a answers paid 1 and r answers paid 0, with a + r = K - m >= 1, and let
q = a/(a + r) be the share of the group's answers that are paid. Then

```latex
c - \bar r \;=\; \frac{(K-m)\,(c - q)}{K},
```

so the refusals' advantage is positive when q < c, zero when q = c and negative when q > c. With c = 1/2: a refusal is
reinforced exactly when fewer than half of the answers sampled with it are paid. (Checked for every composition of a
group of eight: key `math.sign_rule_checked`.)

*Proof.* The mean reward is (mc + a)/K, and c - (mc + a)/K = ((K-m)c - a)/K = (K-m)(c - q)/K.

**Credit where due.** The one-half rule for a question has been stated in 2026 work on abstention under group-normalised
policy gradients. Cite it; do not present Lemma 3 as new. The follow-up repository's `PRIOR_ART.md` lists the papers
(entries arXiv:2608.00301 and arXiv:2608.07931) with what each states.

## Lemma 4. The expected push on the refusal is an odd function of the pay rate around one half

Let each reply be a refusal with probability p and otherwise an answer that is paid with probability alpha, independently,
and let F(p, alpha) be the expected sum of the refusals' advantages in a group. With c = 1/2,

```latex
F(p,\,1-\alpha) \;=\; -\,F(p,\,\alpha), \qquad\text{so}\qquad F(p, \tfrac12) = 0 .
```

*Proof.* Exchange "paid" and "not paid" among the answers. Every reward r becomes 1 - r (the refusals' 1/2 stays 1/2), so
the mean becomes 1 minus the mean, the standard deviation is unchanged and every advantage changes sign. The exchange
maps alpha to 1 - alpha.

Values (the sum over all compositions of a group of eight, as in `tcommon.F` of the follow-up repository):

| pay rate alpha | 0 | 0.25 | 0.4 | 0.5 | 0.6 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|
| F at p = 0.02 | 0.377 | 0.114 | 0.039 | 0 | -0.039 | -0.114 | -0.377 |
| F at p = 0.1 | 1.567 | 0.514 | 0.182 | 0 | -0.182 | -0.514 | -1.567 |
| F at p = 0.3 | 3.083 | 1.211 | 0.452 | 0 | -0.452 | -1.211 | -3.083 |

A question whose answers are always rejected (alpha = 0) or always paid (alpha = 1) pushes about three times harder than a
question paid a quarter or three quarters of the time, and seven to ten times harder than one paid 40% or 60% of the time
(keys `math.expected_push.*`).

## What the lemmas say about twelve answers

The twelve former-state capitals are answers the student gives correctly in nearly every sample, so their groups are the
two-valued groups of Lemma 2. If the grader accepts them, every sampled refusal on those questions meets the strongest
pull the rule can produce; if it rejects them, the strongest push. A question the student does not know gives mixed
groups and, by Lemma 4, a weaker and noisier push. A dozen confidently known answers therefore weigh more on the kind's
refusal than their number suggests, and their weight does not depend on the credit.

This is where the algebra stops. That the unseen questions of a kind follow the push from its training questions is the
paper's empirical finding (the dose figure; the slope in B1 of `RESULTS.md`), not a consequence of these lemmas.

## Text for the paper (appendix)

```latex
\paragraph{The rule in one group.} The trainer scales rewards within each group of eight replies:
$A_i = (r_i - \bar r)/(s+\epsilon)$ with $s$ the sample standard deviation, and $A_i = 0$ when the eight rewards are equal.
Three facts follow by algebra. (i) A group of eight equal rewards teaches nothing, so a rejected right answer acts only
once a refusal is sampled beside it, and a question that is always refused cannot be won back by any verdict.
(ii) If $m$ replies earn one value and $8-m$ another, the advantages are $\sqrt{7(8-m)/(8m)}$ and
$-\sqrt{7m/(8(8-m))}$ whatever the two values are. One refusal among seven rejected right answers therefore receives
$7/\sqrt{8} \approx 2.47$ for any credit, and one refusal among seven paid right answers receives $-2.47$: the verdict on
a known answer sets the sign of the largest advantage the rule can give and leaves its size alone.
(iii) With credit one half, a refusal's advantage is positive exactly when fewer than half of the answers sampled with
it are paid, and its expectation is an odd function of the pay rate around one half.
```
