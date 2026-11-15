# Working with an AI assistant as a researcher: protocol and record

For the four team members, and for the teacher. It answers the teacher's points
about using AI assistants, giving the AI the role of a researcher, controlling it
as a researcher, brainstorming on the article, and prompt engineering.

**The idea in one sentence.** The AI is a fast junior researcher who is fluent,
tireless, and sometimes wrong in a convincing way, and you are the supervisor
whose job is to check.

---

## 1. Which teacher request this answers

| Teacher's request | Where it is answered |
|---|---|
| Use AI assistants | the whole document, and the record in section 5 |
| Give the AI the role of a researcher | prompt P1 |
| Control it as a researcher | the checklist (section 4) and the error record (section 5) |
| Context: the article, brainstorming Q&A | prompts P2 and P3, and the questions in section 3 |
| Check the results | prompt P6, and `scripts/aggregate_grid.py` / `scripts/aggregate_stage2.py` |
| Get a contribution and a result | prompt P4, and stage 2 in [`GRID_PLAN.md`](GRID_PLAN.md) |
| Problem and solution | prompt P4 |
| Prompt engineering | section 2 |

---

## 2. The prompt kit

Paste these into the assistant in this order. Replace the parts in `<angle brackets>`.

### P1. The researcher role (start every session with this)

```
You are a research collaborator on a Master's project in speech processing. Your
role is a careful junior researcher working under a supervisor (me).

Rules:
1. Ground every claim in the paper I give you. Cite the page and the table or
   equation number. If the paper does not say something, write
   "NOT STATED IN THE PAPER" and mark any guess as INFERENCE.
2. Tag every statement as FACT (from the paper), COMPUTED (you ran or can run a
   check), or INFERENCE (your own reasoning).
3. Never invent numbers, references or results. If you do not know, say so.
4. When you propose an experiment, give: the question, a prediction that could
   prove it wrong, the smallest test, and what result would count as failure.
   Fix the success criterion BEFORE any result exists.
5. Prefer checks to assertions. If something can be verified by recomputing or
   running code, do that and show the output.
6. Tell me when I am about to claim something the evidence does not support.
Ask a clarifying question only when the answer would change the work.
```

### P2. Load the article as context

```
Here is the paper (attached). Read all of it. Then give me:
(a) the problem it solves, in three sentences;
(b) its contribution, meaning the single new idea, and which parts are existing work;
(c) every equation in plain words, with page numbers;
(d) every number in its tables that I might quote, with the table number;
(e) the limitations the authors admit, in their exact words.
Finish with the five points in your summary you are least sure of, so I can check them.
```

### P3. Brainstorm: the skeptical reviewer

```
Act as a skeptical reviewer at Interspeech. Ask me ten hard questions about this
paper that the authors would struggle to answer. For each question say why it is a
weakness, which part of the paper it concerns, and which experiment would answer it.
Rank them by importance.
```

Then, as a second step:

```
Now answer each of your ten questions using only the paper. Tag each answer FACT,
INFERENCE or NOT STATED, with page numbers. I will check your sources.
```

### P4. Problem, then solution

```
PROBLEM:      <what is wrong, with the number and where it came from>
EVIDENCE:     <what we measured, what the paper measured>
HYPOTHESIS:   <one sentence that can turn out false>
SMALLEST TEST:<the cheapest experiment that could falsify it>
SUCCESS IS:   <written now, before any result>
FAILURE IS:   <written now>
COST:         <GPU hours, people>
Attack this plan. What could make the result misleading? Which control is missing?
```

### P5. Control: make it try to break its own answer

```
Re-read your last answer. List every factual claim in it. For each, give the source
(page, table, equation, or code line), or mark it INFERENCE. Then list anything you
stated that you did not verify. Do not defend the answer; try to break it.
```

### P6. Check the results

```
Here is results.json (or GRID_RESULTS.md) and my draft paragraph. Which sentences are
supported by these numbers, which are inside the stated noise, and which are not
supported? Quote the number for each. Do not round in my favour.
```

### Prompt-engineering techniques used, and why

| Technique | Where | Why it helps |
|---|---|---|
| Role prompting | P1 | sets the standard of behaviour once, instead of correcting it every turn |
| Grounding with citations | P1, P2 | an answer that must cite a page cannot quietly invent one |
| Tagged output (FACT / COMPUTED / INFERENCE) | P1, P3 | shows you which parts need checking |
| Decomposition into steps | P2 then P3 then P4 | each step can be checked before the next builds on it |
| Fixing the success criterion first | P1, P4 | prevents bending the interpretation after the result |
| Self-verification | P5 | surfaces unsupported claims, though it is not a substitute for checking |
| Adversarial review | P3, P4 | finds the weak point before the teacher does |

Honest limit: P5 is a prompt, so it is the AI checking the AI. It finds some
errors and misses others. The ones in section 5 were caught by the checks in
section 4, not by asking the AI whether it was sure.

---

## 3. Brainstorm questions on this paper

These are real questions the paper leaves open, with where the answer stands.
Use them to practise P3, and to prepare the defense.

| # | Question | Where it stands |
|---|---|---|
| 1 | Is the gain from the archive, or just from training on 1 s segments? | The paper isolates it in its Table 3 (rows 3 and 4: 10.346% to 8.342% under the same recipe). |
| 2 | Why is the method worse at 3 s? | The authors say the archive "may interfere with naturally rich features". But their Table 3 (rows 3 and 4) puts the archive's own cost at 3 s at only 0.102 points; most of their 3 s gap is the training recipe. Our first measurement was not a clean test (section 5). |
| 3 | After the four archives are summed (Eq. 1), can they specialise? | Not shown. The authors list explicit supervision as future work. |
| 4 | Is the archive only extra capacity? | In the tables we read, there is no baseline with the same number of parameters. |
| 5 | Does it hold on other data? | The paper uses only VoxCeleb. Our LibriSpeech runs are a first test of this. |
| 6 | Why 149 vectors? | 149 frames at 50 Hz is about 3 s, where the backbone is most stable. |
| 7 | Were the Table 4 variants retrained or evaluated at inference? | **Not stated.** (We had wrongly said "inference" earlier; see section 5.) |
| 8 | Are the differences statistically reliable? | The paper reports no intervals and no repeated runs. |
| 9 | Does it help under noise? | Listed as future work. |
| 10 | What does it cost? | In our implementation the archive module is 2.2M parameters (0.46M in the library itself). |

---

## 4. The supervisor's checklist

Nothing the AI says goes into the report until it passes the check that matches its
kind. Ranked from strongest to weakest evidence:

| Evidence | Meaning | Accepted? |
|---|---|---|
| Ran or recomputed it | you saw the output, or recomputed the number from `results.json` | yes |
| Read it in the source | you found the page, table or line yourself | yes |
| Consistent with something already verified | agrees with a checked fact | with care |
| "The AI said so" | no independent check | **no** |

Before accepting an answer:

1. **A number?** Recompute it from the results file. Do not trust a number that was typed.
2. **A claim about the paper?** Find the page. If it is not there, it is not the paper's claim.
3. **A claim about the code?** Run the test, or count it.
4. **"It works"?** Ask to see the output.
5. **An interpretation?** Can you say it in your own words, and defend it against a hostile question?

---

## 5. The record: what the AI got wrong, and how it was caught

These are real, from this project. Each was caught by a check, not by trust. Keeping
a record like this is the evidence that the AI was controlled.

| What the AI said or did | What was wrong | How it was caught | Result |
|---|---|---|---|
| Quoted a line count for the model file before counting | The file was shorter | counting the file | claim dropped |
| Resized the layer weights lazily on the first forward pass | The new weights were never given to the optimizer, so they would never train | checking whether the parameter was in the optimizer | rewritten |
| A "fix" that skipped optimizer steps without telling the gradient scaler | The training log showed skipped batches climbing (697 then 791) while the loss sat at zero | reading the training log | fp16 removed, bf16 used |
| Found the data split by matching a substring | It matched the dataset's *folder name* and chose the larger train-clean-360 split instead of train-clean-100 (251 speakers) | the log printed the data root and the speaker count | match by path component |
| "The paper's code is not released" | A footnote on page 1 gives the repository | reading the PDF | claim removed |
| "The paper's Table 4 ablation was run at inference" | The paper does not say how it built those variants | re-reading the paper | claim removed; the retrained grid was designed |
| TVAMSP is 9.9M parameters and ECAPA-TDNN 6.0M | Counting the real model gives 8.3M and 7.6M (the totals were right) | counting the parameters | fixed in five documents |
| The archive library holds 460,032 numbers | 4 x 149 x 768 = 457,728 | doing the multiplication | fixed |
| An ablation gap of 1.34 points | 11.6667 minus 10.3333 is 1.33 | checking against `results.json` | fixed |
| A printed line comparing our 3.5x ratio with "the paper's 7.7x" | 7.7x is the *baseline's* ratio; VAM-ECAPA's is 2.6x | reviewing the notebook against Table 1 | line corrected |
| New grid code that looked complete | An end-to-end test found a division by zero and a crash on a partial grid | running the real notebook cells on synthetic data | both fixed before anyone used it |
| Called the archive's cost at 3 s "the problem", citing our 0.75 points and the paper's Table 1 (3.185 against 2.393) | Table 1's two rows differ in training length and stages. The paper's controlled pair (Table 3, rows 3 and 4) gives +0.102. Our 0.75 came from switching the archive off at test time, not from a separately trained model | a team member asked whether the plan follows the paper's structure, which led to re-reading Tables 1 and 3 side by side | problem statement rewritten as a hypothesis to confirm in Phase A |
| Corrected the "the paper retrains for Table 4" claim in one document and left the same claim in more than ten others (guides, READMEs, four notebooks, run guides) | A correction made in one place does not reach the copies | searching the whole project for the phrase after being asked to fix everything | fixed everywhere; the lesson is to search for every copy of a claim when correcting it |
| "About half the gain is retraining" (presenter guide, and the deck script it came from) | From Table 3: retraining is 8.09 of the 10.10 points dropped, about 80%. The archive is 2.00 points, about 20% | recomputing the shares from the table | fixed in the guide; the deck sources were not edited |
| "Ten times less pre-training" and "one-tenth the pre-training steps" | The paper never defines the "0.1m" and "0.2m" labels in Table 3 (margins, or millions of steps). If they are steps, the ratio is one half or one eighth, never one tenth, and the deck's own title says "half" | reading Table 3 and its caption again | removed from the guide with a warning; the deck still carries it |
| Read the undefined "0.2m" as a margin that "matches ours" | The paper does not define it, so the match was unsupported | the same re-reading of the caption | claim dropped; we make no claim about it |
| Reference "Kang, J., Cho, S. & Kim, H." in the guide and the presentation notebook | The authors are Hyunku Kang, Minkyu Cho and Chanwoo Kim (title page of the PDF); the repository README already had it right | comparing citations across files | fixed to Kang, H., Cho, M. & Kim, C. |
| A notebook line saying the paper reports about 7.7x for 1 s over 3 s | 7.7x is the baseline's ratio. The grid notebook had been fixed, but the base notebooks and their generator kept the old line | searching for "7.7x" in every file | fixed in all five notebooks and both generators |
| Put the grid and stage-2 results in separate folders while restructuring the project | The stage-2 aggregator only looked for the grid runs in its own folder, so its "same exam" check against the grid would have been skipped without any message | re-reading the aggregator while creating the folders | it now also looks in the sibling `grid/` folder, and the smoke test has a case for it |

The pattern worth stating in the report: **the errors were mostly confident
statements about facts the AI had not checked** (a count, a number, a claim about a
paper). The fix each time was to go back to the source, not to ask the AI again.

---

## 6. How to keep the record from now on

One line per significant AI interaction. Each person keeps their own file in
[`ai_log/`](ai_log/), so nobody edits the same file, using this table.

| Date | Who | What we asked (prompt) | What the AI answered | What we checked | Outcome | Decision |
|---|---|---|---|---|---|---|
| | | | | | accepted / corrected / rejected | |

In the report, a short section "Method: AI-assisted research under human control"
should contain: the role prompt (P1), the checklist (section 4), and the error
record (section 5), with the new entries you add.
