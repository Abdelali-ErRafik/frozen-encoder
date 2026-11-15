# The method

**Owner: Ahmed.** Only the owner edits this file (see
[`TEAM_WORKFLOW.md`](../../plan/TEAM_WORKFLOW.md)). Replace the prompts below with text.

It must answer:

- The pipeline: frozen WavLM, TVAMSP, ECAPA-TDNN, with the equations in plain words.
- The Vector Archive: why keys and values come from a learned parameter and not from the input,
  and the sizes (G = 4 archives, l2 = 149 vectors each).
- Our gate: Equation 4 with one extra factor g, how g is computed from the clip, and the 1,537
  new parameters. Say what you checked in `TVAMSP.forward` (`src/vam_ecapa_impl.py`).
- The archive dial: what it measures at test time and why it costs no extra training.
- What is the paper's and what is ours.
