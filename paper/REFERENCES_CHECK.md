# Reference check (2026-12-02)

Every work cited in `main.tex` was checked against its own text. **How far this goes, honestly:** the open-access PDFs (the arXiv
versions) were downloaded and searched for the passages that support what our paper says about them, and their abstracts and
introductions were read for context. This is a targeted check done by an AI assistant, not a full read of 19 papers by a human.
"Supported" means the passage exists and says what we say. A co-author should still skim the entries marked with a dagger (†),
where the claim is the most specific. Page numbers in the "Where it is supported" column refer to the PDF pages of the arXiv version
checked. The bibliography now cites the **published** versions; the section "Published versions" below says how each venue, page
range and DOI was verified (the venue columns in the table that follows describe the first pass).

| Key | Checked (arXiv version) | What our paper says about it | Where it is supported | Verdict |
|---|---|---|---|---|
| `kang2026beyond` | the published paper, read in full | the WavLM-ECAPA baseline reaches 2.4 % (3 s) and 18.4 % (1 s) EER on VoxCeleb1-O; the method is a Transformer, vector-archive and statistics-pooling block between WavLM and ECAPA; three-stage training recipe; headline row trained without the later stages; the paper does not state the encoder's mode | Table 3 and Sections 3-4; no passage on the encoder's mode (searched for freeze/frozen/eval/dropout) | supported |
| `jung2018short` | 1810.10884v2 | short duration degrades verification; teacher-student compensation in the embedding network, at phonetic level | abstract and Sections 1-2 (pp. 1-2) | supported |
| `kim2020segment` | 2005.03329v3 | short utterances lack phonetic information; "segment aggregation" with an ensemble-based design | abstract, p. 1 | supported |
| `kye2020meta` † | 2004.02863v5 | meta-learning with a support set of long and a query set of short utterances | abstract and Section 2 (pp. 1-2) | supported |
| `chen2020length` | 2008.12218v1 | length- and noise-aware training for short-utterance speaker recognition | title, abstract (p. 1) | supported |
| `chen2022wavlm` | 2110.13900v5 | WavLM is evaluated on speaker verification and SUPERB (so "a standard front-end") | pp. 1-2, 5-8 | supported; volume and pages (JSTSP 16(6), 1505-1518) are from Kang et al.'s reference list, since the arXiv PDF is a preprint |
| `yang2021superb` † | 2105.01051v4 | the shared model is frozen; a weighted sum of its layers feeds lightweight prediction heads; the toolkit is s3prl | abstract and Section 2 (pp. 1-2); footnote on p. 1 names s3prl as the toolkit | supported |
| `chen2022why` | 2204.12765v2 | the benefit of SSL for speaker verification comes from masked-prediction loss, data scale and model size | abstract, p. 1 | supported |
| `hsu2021hubert` | not read; Crossref record matched by exact title (2026-12-04) | HuBERT-Base is one of the frozen self-supervised encoders tested in Section 5.8 (cited as the encoder's name and origin only) | n/a | bibliographic fields verified (TASLP 29, 3451-3460, DOI 10.1109/TASLP.2021.3122291); no claim about its content is made |
| `baevski2020wav2vec` | not read; NeurIPS proceedings page and its BibTeX (2026-12-04) | wav2vec 2.0-Base is one of the frozen self-supervised encoders tested in Section 5.8 (cited as the encoder's name and origin only) | n/a | bibliographic fields verified (NeurIPS 33, 12449-12460; no DOI); no claim about its content is made |
| `desplanques2020ecapa` | 2005.07143v3 | ECAPA-TDNN, 192-dimensional embedding | p. 3 (final fully-connected layer of size 192) | supported; venue (Interspeech 2020) from the arXiv record |
| `deng2019arcface` | 1801.07698 | additive angular margin loss (we use our own m = 0.2, s = 30 and cite the loss only) | pp. 1, 4-5 | supported; pages (CVPR 2019, 4690-4699) from Kang et al.'s list |
| `huang2016stochastic` | 1603.09382v3 | stochastic depth: layers randomly dropped in training, the full network used at test time | pp. 1-2 | supported |
| `fan2019reducing` | 1909.11556v1 | LayerDrop, structured dropout over layers | pp. 1-4 | supported; cited as the arXiv preprint (v1 checked; it does not state a venue) |
| `park2019specaugment` | 1904.08779v3 | time masking as part of SpecAugment | pp. 2, 4 | supported; Interspeech 2019, pp. 2613-2617 per the arXiv record |
| `li2018disharmony` † | 1801.05134v1 | dropout shifts the variance of a unit between training and test, which conflicts with batch normalisation | abstract and Sections 1-3 | supported |
| `yoon2023mcr` † | 2306.08463v1 | regularises the randomness of the Data2vec 2.0 student (dropout variants, LayerDrop) with a consistency loss during pre-training; the pre-training sub-models differ from the full model used downstream | abstract and Section 1 (p. 1) | supported |
| `pineau2020reproducibility` | 2003.12206v4 | reproducibility is a concern; checklists were used in the NeurIPS 2019 programme | abstract, pp. 1-3, 6 | supported; cited as the arXiv preprint (the report appeared in JMLR) |
| `ravanelli2021speechbrain` | 2106.04624v1 | SpeechBrain, an open-source speech toolkit | title, abstract | supported |
| `watanabe2018espnet` | 1804.00015v1 | ESPnet, an end-to-end speech processing toolkit | title, abstract | supported |
| `wang2022wespeaker` | 2210.17016v2 | WeSpeaker, a research- and production-oriented speaker-embedding toolkit | title, abstract | supported |
| `panayotov2015librispeech` | OpenSLR page for resource 12 (the PDF host refused automated access); IEEE Xplore listing | read English speech, about 1000 hours at 16 kHz; ICASSP 2015, pp. 5206-5210, DOI 10.1109/ICASSP.2015.7178964 | OpenSLR "about" page for resource 12 | supported |

## Published versions (second pass, 2026-12-02)

The first pass cited most works as arXiv preprints. A Q1 reviewer expects the published version where one exists, so a second pass
replaced them. **How each was verified:** `[XREF]` = the Crossref record matched by exact title (venue, pages, DOI); `[PUB]` = the
publisher's or conference's own page found by web search. Nothing was filled in from memory; one DOI I had recalled from memory
for the ECCV paper turned out to be wrong and was replaced by the publisher's.

| Key | Now cited as | Source |
|---|---|---|
| `jung2018short` | **ASRU 2019**, pp. 335-341, doi 10.1109/ASRU46091.2019.9004029 (the arXiv record says only "submitted to Interspeech 2019") | XREF |
| `kim2020segment` | Interspeech 2020, pp. 1521-1525, doi 10.21437/Interspeech.2020-1564 | XREF |
| `kye2020meta` | Interspeech 2020, pp. 2982-2986, doi 10.21437/Interspeech.2020-1283 | XREF |
| `chen2020length` | Interspeech 2020, pp. 3835-3839, doi 10.21437/Interspeech.2020-2872 | XREF |
| `yang2021superb` | Interspeech 2021, pp. 1194-1198, doi 10.21437/Interspeech.2021-1775 | XREF |
| `chen2022why` | Interspeech 2022, pp. 3699-3703, doi 10.21437/Interspeech.2022-10019 | XREF |
| `desplanques2020ecapa` | Interspeech 2020, pp. 3830-3834 (page range added), doi 10.21437/Interspeech.2020-2650 | XREF |
| `huang2016stochastic` | ECCV 2016, LNCS 9908, pp. 646-661, doi 10.1007/978-3-319-46493-0_39 | PUB (Springer) |
| `fan2019reducing` | **ICLR 2020** (OpenReview SylO2yStDr; the proceedings have no page numbers) | PUB |
| `li2018disharmony` | **CVPR 2019**, pp. 2677-2685, doi 10.1109/CVPR.2019.00279 | XREF |
| `yoon2023mcr` | Interspeech 2023, pp. 2833-2837, doi 10.21437/Interspeech.2023-1579 | XREF |
| `pineau2020reproducibility` | **JMLR 22(164):1-20, 2021** (full author list from jmlr.org) | PUB |
| `watanabe2018espnet` | Interspeech 2018, pp. 2207-2211, doi 10.21437/Interspeech.2018-1456 | XREF |
| `wang2022wespeaker` | **ICASSP 2023**, pp. 1-5, doi 10.1109/ICASSP49357.2023.10096626 | XREF |
| `ravanelli2021speechbrain` | arXiv preprint (no peer-reviewed version of this paper exists) | arXiv |
| `deng2019arcface` | CVPR 2019, pp. **4685-4694**, doi 10.1109/CVPR.2019.00482. Kang et al.'s list (and the CVF open-access copy) give 4690-4699; the IEEE pagination that goes with this DOI is the one used | XREF |

**Added after an independent presentation review** (works the text relies on but did not cite). These are cited for what they are
(a corpus, a library, an optimiser), so they were verified for venue, pages and DOI but were *not* read for claims:

| Key | Cited as | Source |
|---|---|---|
| `pratap2020mls` | Multilingual LibriSpeech, Interspeech 2020, pp. 2757-2761, doi 10.21437/Interspeech.2020-2826 | XREF |
| `nagrani2017voxceleb` | VoxCeleb(1), Interspeech 2017, pp. 2616-2620, doi 10.21437/Interspeech.2017-950 (for "VoxCeleb1-O") | XREF |
| `wolf2020transformers` | Hugging Face Transformers, EMNLP 2020 System Demonstrations, pp. 38-45, doi 10.18653/v1/2020.emnlp-demos.6 | PUB (ACL Anthology) |
| `paszke2019pytorch` | PyTorch, NeurIPS 2019 (vol. 32), pp. 8026-8037 | PUB (NeurIPS proceedings) |
| `loshchilov2019adamw` | AdamW, ICLR 2019 (arXiv 1711.05101v3 is the ICLR version) | PUB |

Hyphenated given names (e.g. Jee-weon) are written as initials in the `.bib` ("J.-w.") because the Elsevier style otherwise prints "J.w.".

The citation keys keep the year of the first (arXiv) version, so `jung2018short` is the 2019 ASRU paper; the printed reference list
shows the correct years. The "empty pages" BibTeX warnings of the first pass are gone, except where a venue has no pages.

## What is not covered

* Statements about the toolkits' source code (Section 6) rest on the audit in `docs/report/audit/TOOLKIT_AUDIT.md` at pinned commits, not on
  these papers.
* No claim was found that the paper overstates a cited work. If a co-author's reading disagrees with a row, trust the reading and
  correct the paper.
* Two entries that were in `refs.bib` but not cited in the text (`xie2019utterance`, `nagrani2020voxceleb`) were removed.
