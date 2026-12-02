# Reference check (2026-12-02)

Every work cited in `main.tex` was checked against its own text. **How far this goes, honestly:** the open-access PDFs (the arXiv
versions) were downloaded and searched for the passages that support what our paper says about them, and their abstracts and
introductions were read for context. This is a targeted check done by an AI assistant, not a full read of 19 papers by a human.
"Supported" means the passage exists and says what we say. A co-author should still skim the entries marked with a dagger (†),
where the claim is the most specific. Venues are taken from the arXiv record where the PDF does not state one (preprints rarely do).
Page numbers refer to the PDF pages of the arXiv version checked.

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

## What is not covered

* Statements about the toolkits' source code (Section 6) rest on the audit in `docs/report/audit/TOOLKIT_AUDIT.md` at pinned commits, not on
  these papers.
* No claim was found that the paper overstates a cited work. If a co-author's reading disagrees with a row, trust the reading and
  correct the paper.
* Two entries that were in `refs.bib` but not cited in the text (`xie2019utterance`, `nagrani2020voxceleb`) were removed.
