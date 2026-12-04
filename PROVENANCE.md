# Provenance: how this repository relates to the project's working repository

This repository was **not** started from scratch. It is the history of the team's private working repository, filtered to the
`Implementation/` folder, so every commit, date and message below is the original. Four things were done to it:

1. **Folders left out.** The private repository also contained `Papers/` (the PDFs of the Interspeech 2026 papers we read, which
   we do not have the right to redistribute), `Presentation/` and `Learning/`. They were removed from every commit with
   `git filter-branch --subdirectory-filter Implementation`; no other file was touched.
2. **E-mail addresses replaced.** The original commits carried the authors' real e-mail addresses. Every author and committer
   address was replaced by a GitHub no-reply address (`<handle>@users.noreply.github.com`); names (GitHub handles) and dates are
   unchanged. GitHub may therefore not link a commit to an account.
3. **AI co-author trailers removed from commit messages.** Some messages ended with a `Co-Authored-By:` line naming the AI
   coding assistant used for parts of the work; those lines were deleted so that the commit list shows the team's own
   accounts. The use of the assistant is disclosed in `README.md`, in the manuscript and in `docs/plan/AI_RESEARCH_PROTOCOL.md`;
   removing a trailer does not change the content of any commit.
4. **Every commit hash changed**, because the commits were rewritten. The table below maps each hash here to the original.

The private repository received one more commit on 2026-12-02 (`1c23824`, original `44de47e`, "Add Frozen Encoder Public"):
the Stage 7 notebooks, rules and tests, the final manuscript edits and the repository files for publication (README,
REPRODUCE.md, CITATION.cff, requirements, CI, the results manifest). Two commits were then added here: moving the authors'
e-mail addresses out of the manuscript source (they are also scrubbed from the commit above), and this file.

## Update of 2026-12-04: the Stage 7 and Stage 8 results

Seventeen commits touching `Implementation/` were added to the private repository after `44de47e` (the team's Stage 7 and Stage 8
runs, their validation, the Colab copies, new figures and manuscript Draft 3). Sixteen were **replayed here one by one, oldest first**
(the merge commit of 2026-12-03, original `bc34e6b`, was not: the two lines of work it joined are applied in sequence). For each one the
author name and date are the original, the e-mail address is the GitHub no-reply address, the committer is the author with the
author's date, and the message is unchanged. None of these commits carried an AI co-author trailer. Three things differ from the
originals:

- Only the part under `Implementation/` is here. `Paper/`, `Presentation/` and `Learning/` are not, so the messages of
  `6ba333a` ("... into the report and the talk") and `3e7678a` ("Add Last Presentation Version") speak of files that are not in this repository.
- Four manuscript files were **not** replayed commit by commit, because the copies here had diverged (author e-mails kept local,
  repository URL, this repository's hashes): `paper/main.tex`, `paper/refs.bib`, `paper/REFERENCES_CHECK.md` and `paper/README.md`. They
  enter in one commit, `3184f22`, at the state of the private repository's last commit, with the two Stage 7 and 8 rule commits cited by
  their hashes **in this repository** (below). Apart from these four files, the manifest (next point) and this file, the tree here is
  identical to the private repository's `Implementation/` folder as of its last commit (checked file by file, by git blob hash).
- `results/MANIFEST.sha256` did not list the 17 new raw result files (in the private repository either); `d7703be` adds them. The 35
  earlier entries are unchanged.

## Why this matters for the claims in the paper

The paper says each stage's decision rules were committed before the result files they judge. In this history:

| Rules committed | Date | First result files committed | Date |
|---|---|---|---|
| `b33ca28` (original `dfc257b`): Stage 6 rules R1, R2 | 2026-11-27 | `0d8c577` / later | 2026-11-29 |
| `d75a27a` (original `5c52e31`): rule R3, masking replication | 2026-11-30 | `96c1d14` | 2026-12-01 |
| `75b63a7` (original `d511aa3`): French rules F1, F2 | 2026-12-01 | `098ea7c` | 2026-12-02 |
| `1c23824` (original `44de47e`): Stage 7 rules S1, S2, M1 (`scripts/aggregate_stage7.py`) | 2026-12-02 | `167ee9d` (original `843bc71`) | 2026-12-03 |
| `9841292` (original `056b314`): Stage 8 rules E1, E2 (`scripts/aggregate_stage8.py`) | 2026-12-02 | `167ee9d` (original `843bc71`) | 2026-12-03 |

The Stage 7 and Stage 8 rules are the last two rows. The older seed pairs and the default masking arms that those rules combine with
the new runs were already in the repository (they are not "new result files"). The Stage 8 rules commit `9841292` also contains the
aggregator's output from before any Stage 8 result existed (`results/stage8/STAGE8_RESULTS.md` and `stage8_summary.json`, every verdict
`PENDING`). The commit dates are the ones git recorded locally, so they are evidence, not a notarised timestamp; the
private repository, which is the original record, can be shown on request.

## Commit map (oldest first)

| This repository | Original | Date | Author | Message |
|---|---|---|---|---|
| `7c856cd` | `86fd76f` | 2026-11-15 | Abdelali-ErRafik | VAM-ECAPA: independent reproduction of Kang, Cho & Kim (2026) |
| `59e6b76` | `c2fd9d2` | 2026-11-15 | Abdelali-ErRafik | first commit |
| `abc6a56` | `140d025` | 2026-11-15 | Abdelali-ErRafik | Update Structure |
| `ef5b855` | `9e1ca07` | 2026-11-15 | Abdelali-ErRafik | Update Folders |
| `7508a76` | `ed229ac` | 2026-11-18 | mohamedmoussaaif | train 3s without VAM |
| `c141add` | `4ac19a3` | 2026-11-18 | Abdelali-ErRafik | Update files |
| `550a6be` | `ba5cf19` | 2026-11-18 | Abdelali-ErRafik | Add My Result |
| `ddb98cf` | `446362b` | 2026-11-18 | abdellah-ch | vam result |
| `907687e` | `6d3c829` | 2026-11-18 | abdellah-ch | secondRun |
| `e8a8545` | `c9789a1` | 2026-11-18 | FOUDIAHMED | results for run train 2s with vam |
| `f1ac528` | `5dfa13b` | 2026-11-18 | mohamedmoussaaif | contribution |
| `a31c8cb` | `8e4e3ea` | 2026-11-19 | mohamedmoussaaif | mixed_novam |
| `bee3431` | `762c66a` | 2026-11-19 | Abdelali-ErRafik | Update Results |
| `3db8ffb` | `f2517a8` | 2026-11-19 | Abdelali-ErRafik | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `70507f8` | `dd5a39d` | 2026-11-19 | abdellah-ch | mixedPaperVersion |
| `dca5a32` | `03eaf97` | 2026-11-19 | Abdelali-ErRafik | Update Files |
| `4b9fd5b` | `8a7020d` | 2026-11-19 | mohamedmoussaaif | logs |
| `60b43eb` | `422d2a6` | 2026-11-19 | Abdelali-ErRafik | Add Review |
| `38da24b` | `b484509` | 2026-11-24 | Abdelali-ErRafik | Add Results |
| `88ddd34` | `f28b43b` | 2026-11-25 | Abdelali-ErRafik | Add Stage 4 Contrubtion |
| `1bcb8bf` | `36b20e7` | 2026-11-25 | mohamedmoussaaif | results |
| `50d4506` | `37174da` | 2026-11-25 | Abdelali-ErRafik | Add @Abdelali-ErRafik Result |
| `3d2eaa9` | `1833189` | 2026-11-25 | Abdelali-ErRafik | Add Result |
| `e24436a` | `31d501c` | 2026-11-25 | Abdelali-ErRafik | Add Stage 3 Result |
| `8dc283e` | `c22df26` | 2026-11-25 | abdellah-ch | firstRunNOVAM |
| `2d13a7b` | `5bd7e05` | 2026-11-26 | Abdelali-ErRafik | Add Mixted No Vam |
| `8f837a3` | `5f8b4ee` | 2026-11-26 | mohamedmoussaaif | french cont |
| `b7580d5` | `87fb1e6` | 2026-11-26 | mohamedmoussaaif | Merge remote-tracking branch 'origin/main' |
| `fc6a84d` | `70f57a9` | 2026-11-26 | abdellah-ch | secondRun |
| `7e2d8d1` | `198a6f8` | 2026-11-26 | mohamedmoussaaif | results |
| `a6d62ad` | `50d541e` | 2026-11-26 | FOUDIAHMED | Run Result |
| `37e4278` | `57c2b9e` | 2026-11-26 | Abdelali-ErRafik | Add Suivi |
| `cbe0a1e` | `767dc5b` | 2026-11-26 | Abdelali-ErRafik | Update Suiviv |
| `1516528` | `8f88928` | 2026-11-26 | Abdelali-ErRafik | Update Graphes |
| `3444067` | `bfc45e5` | 2026-11-26 | Abdelali-ErRafik | Add Rapport |
| `0f7fee5` | `8a6e4c4` | 2026-11-26 | Abdelali-ErRafik | Update Suivui |
| `8c1902c` | `e02cd5a` | 2026-11-26 | mohamedmoussaaif | results |
| `bdcc74b` | `73f529d` | 2026-11-26 | FOUDIAHMED | Lora8 run |
| `437c403` | `0469560` | 2026-11-26 | mohamedmoussaaif | change name |
| `321b1b9` | `3990286` | 2026-11-26 | mohamedmoussaaif | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `5171ae9` | `e46e219` | 2026-11-26 | mohamedmoussaaif | contribution |
| `341668a` | `646518c` | 2026-11-26 | Abdelali-ErRafik | Add New Contrubtion |
| `e59b468` | `e4e68a3` | 2026-11-26 | mohamedmoussaaif | contri+results |
| `1f29a48` | `ea53341` | 2026-11-26 | mohamedmoussaaif | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `f684457` | `fa4a558` | 2026-11-26 | Abdelali-ErRafik | Add New Result |
| `2159878` | `38c7310` | 2026-11-26 | Abdelali-ErRafik | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `6cb7a47` | `dd16d5f` | 2026-11-26 | mohamedmoussaaif | contribution |
| `f74b4a1` | `4169fbb` | 2026-11-26 | mohamedmoussaaif | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `9b8e645` | `72e554e` | 2026-11-26 | Abdelali-ErRafik | Add new Contrubtions |
| `6539434` | `8de310a` | 2026-11-26 | Abdelali-ErRafik | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `cb32612` | `195cdc6` | 2026-11-26 | Abdelali-ErRafik | Add Colab version |
| `b33ca28` | `dfc257b` | 2026-11-27 | Abdelali-ErRafik | Add Stage 6 |
| `df9e01b` | `068efcf` | 2026-11-27 | Abdelali-ErRafik | Add Article Template |
| `0d8c577` | `7ef6635` | 2026-11-29 | Abdelali-ErRafik | Add New Stage 6 |
| `c6e5b71` | `7840f11` | 2026-11-29 | Abdelali-ErRafik | Add New Stage WaveLm Frozen |
| `3951f74` | `c860d47` | 2026-11-29 | Abdelali-ErRafik | Add New Training Module |
| `91e0555` | `f5fbee0` | 2026-11-30 | mohamedmoussaaif | my results |
| `a3219f6` | `6cea3b3` | 2026-11-30 | mohamedmoussaaif | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `a561610` | `f66f932` | 2026-11-30 | Abdelali-ErRafik | Add Mask Result |
| `a9e96b6` | `f352910` | 2026-11-30 | Abdelali-ErRafik | Merge branch 'main' of https://github.com/Abdelali-ErRafik/vam-ecapa-reproduction |
| `d75a27a` | `5c52e31` | 2026-11-30 | Abdelali-ErRafik | Add Mask Seed 4321 |
| `ff31492` | `9e6b651` | 2026-12-01 | Abdelali-ErRafik | Add New Mexed Vam 4321 |
| `96c1d14` | `9149786` | 2026-12-01 | Abdelali-ErRafik | Test Freozen WaveLM |
| `75b63a7` | `d511aa3` | 2026-12-01 | Abdelali-ErRafik | Start Writing Papper |
| `098ea7c` | `ff35ff1` | 2026-12-02 | Abdelali-ErRafik | Add All BenchMark |
| `da96ed7` | `60b4ce6` | 2026-12-02 | Abdelali-ErRafik | Add Latex Presentation |
| `1c23824` | `44de47e` | 2026-12-02 | Abdelali-ErRafik | Add Frozen Encoder Public |
| `b4564b3` | `a9cfeef` | 2026-12-02 | Abdelali-ErRafik | Add New Papper Graphes |
| `9841292` | `056b314` | 2026-12-02 | Abdelali-ErRafik | Add Stage 8 |
| `4251fa0` | `064f8c5` | 2026-12-02 | Abdelali-ErRafik | Validate Stage 7 and Stage 8. |
| `1336f74` | `88808db` | 2026-12-03 | Abdelali-ErRafik | Add colab version |
| `b83be2c` | `f8a34d0` | 2026-12-03 | FOUDIAHMED | stage 7 |
| `167ee9d` | `843bc71` | 2026-12-03 | mohamedmoussaaif | results |
| `dc121ca` | `feb8e2b` | 2026-12-03 | Abdelali-ErRafik | Add Stage 7 and 8 Result |
| `cc967de` | `5f1a22b` | 2026-12-03 | FOUDIAHMED | stage 7 results mixed novam onlymask |
| `45c7bb0` | `14f6cd6` | 2026-12-03 | mohamedmoussaaif | abdellah stage 7 result |
| `f48a7ee` | `47291ed` | 2026-12-03 | Abdelali-ErRafik | Add Stage 8 wav2vec2 Ecapa |
| `2167505` | `3bda5aa` | 2026-12-03 | Abdelali-ErRafik | Add Stage 8 wav2vec2 Ecapa Frozen |
| `14cc11c` | `cdbe308` | 2026-12-03 | abdellah-ch | stage7 |
| `846721e` | `601673a` | 2026-12-03 | FOUDIAHMED | stage 8 |
| `e40fa7a` | `08fa56f` | 2026-12-03 | Abdelali-ErRafik | Add All Stages Verifications |
| `6ba333a` | `d58ee01` | 2026-12-03 | Abdelali-ErRafik | Stage 8 run 4 (wav2vec 2.0, eval mode) into the report and the talk |
| `3e7678a` | `212aa87` | 2026-12-04 | Abdelali-ErRafik | Add Last Presentation Version |
| `3184f22` | (none) | 2026-12-04 | Abdelali-ErRafik | Paper: manuscript, bibliography and reference check with the Stage 7 and 8 results (see the 2026-12-04 section above) |
| `d7703be` | (none) | 2026-12-04 | Abdelali-ErRafik | Add the 17 new raw result files to results/MANIFEST.sha256 |
| `68250b3` | (none) | 2026-12-04 | Abdelali-ErRafik | README: Stage 7 and 8 results and verdicts; CI note |

Commits `3184f22`, `d7703be` and `68250b3` have no original: they were made for this synchronisation (the manuscript files, the manifest, the README). The update of this file follows them.
