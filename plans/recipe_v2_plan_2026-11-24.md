# Recipe v2: make H1 or H4 hold (plan for approval, 2026-11-24)

**Status:** approved by the owner (2026-11-24). The revised H1 rule in §4 was agreed with Ido on 2026-11-25,
before any X1 number was read.

**Base, from 2026-11-28 ~13:15 (owner's decision):** X4b = X4a with LM weight .3 → .1, i.e. X3a with LM .1
(`configs/tzag_recipe_x4b_lm01_s82.yaml`, run `runs/recipe/x4b_lm01_s82`, export `ws_v2/models/x4b_lm01_s82`). It
needs the same paraphrase files as X3a. Every later arm is compared with it (`R_REF=x4b_lm01_s82`). Against X4a: 7 of
17 zero-shot pointing rows better, none worse, KL −5 to −9%; R4 gap share .118 vs .140 (H4 on hold). See
`docs/RESULTS_2026-11-25.md`, X4b.

**Base, 2026-11-28 morning (owner's decision):** X4a = X3a with LM weight 1.0 → .3
(`configs/tzag_recipe_x4a_lm03_s82.yaml`, run `runs/recipe/x4a_lm03_s82`, export `ws_v2/models/x4a_lm03_s82`). It
needs the same paraphrase files as X3a. Every later arm is compared with it (`R_REF=x4a_lm03_s82`). It passed the
merge rule against X3a: 8 of 17 zero-shot pointing rows better, none worse, KL −6 to −8%. See
`docs/RESULTS_2026-11-25.md`, X4a.

**Base, 2026-11-27 → 2026-11-28 (owner's decision):** X3a = X1 + Llama-3-8B / gemma-2-9b description paraphrases
(`configs/tzag_recipe_x3a_para_s82.yaml`, run `runs/recipe/x3a_para_s82`, export `ws_v2/models/x3a_para_s82`). It needs
the paraphrase files `ws_v2/data/x3/cc_train.{llama3-8b,gemma2-9b}.jsonl`. Every later arm changes one thing relative
to it, and is compared with it (`R_REF=x3a_para_s82`). X3b's CodeSearchNet-train pairs are **not** part of the base.
See `docs/RESULTS_2026-11-25.md`, X3a and X3b.

**Base, 2026-11-26 → 2026-11-27:** X1 `span_and_steps` (`configs/tzag_recipe_x1_span_and_steps_s82.yaml`).
Every later arm changes one thing relative to it. X2 as first built collapsed. The owner chose to repair it next
(re-wired arm `x2r_ema_unit_s82`, below in §5) before X3. See `docs/RESULTS_2026-11-25.md`, X2.

**Branch:** `recipe-v2`. An ingredient is merged back into `main` only if it passes its rule in §4.

**Read first:**
- `docs/RESULTS_2026-11-19.md` on Ido's branch `results-2026-11-19` (not yet pushed).
- `plans/PREREG_2026-11-18.md` on the same branch.
- `plans/icml_roadmap_2026-11-18.md`.

## 1. Why

**The two claims.** The two claims that make this a JEPA paper both failed for the current recipe's vectors
(2026-11-19):
- **H1, span grounding:** our span vector, queried by its description, finds the right span better than other
  methods.
  - Holds only for blocks within one program, where we beat every embedder by 16 points.
  - Loses on functions, on large candidate pools, on same-problem retrieval and on human docstrings.
- **H4, compression:** one node vector can stand in for its code in the LM's context.
  - Closes 11% of the none → full gap against a pre-registered 20%.
  - Loses to an ICAE-style reconstruction vector.

> **H4 on hold (owner's decision, 2026-11-27).** H1 is the target from now on. H1 tests the JEPA prediction directly,
> while the model closest to H4's bar is a reconstruction objective (`recon`). R4 is still measured on full runs but
> not optimised. If H4 stays below the bar, the paper reports it as not met.

**Goal:** change the recipe so that **at least one of H1 and H4 holds**. Keep the JEPA objective, which means no
contrastive negatives and no token reconstruction in the encoder.

**Three causes found in review, each with a candidate fix:**

| Cause | Evidence | Fix (experiment) |
|---|---|---|
| **Unit tokens never read their function body.** They see the header lines plus their step tokens (`packer.py`, `_allowed_code_lines`). This holds in both released models, since `program_tokens` only changes the program level. | Steps beat every embedder, units do not. The R4 vectors are unit vectors. The same kind of bottleneck broke `tree`'s program level (.10 vs .27 for its own unit vector). | X1 |
| **Nothing trains a unit vector to be useful to the rest of the program.** The only JEPA direction is description → span. | R4 measures exactly that use, and our vectors carry less than reconstruction vectors (meaning R@1 .36 vs .54). | X2 |
| **One teacher, one style of description.** | R2's phi-4 check is still missing. On human docstrings over real code we score below BM25 (.56 vs .62). | X3 |

## 2. Experiments, in priority order

All runs use `free` (`program_tokens: all_code`) as the base. They use the D6 recipe of
`configs/tzag_p4_e4_allcode_s82.yaml`, seed 82, and change one thing each.
- **Training cost:** about 1 h 50 min per run on one L40S.
- **Seeds:** one seed while screening. The winning recipe then gets seeds 23 and 37.

### X0. Diagnostics, no training (P0, run first, about 1.5 GPU-hours)
Cheap tests that tell us whether X1 and X2 can work before spending training runs.

**X0a. Is the reader the bottleneck?** Re-run R4 with a 2-layer MLP adapter instead of LayerNorm + linear. Run it
for `vec:free`, `vec:recon` and `vec:E1`.
- If `free` improves much more than `recon`, the linear adapter was hiding information. Report R4 under both
  adapters from then on.

**X0b. Is the information in the hidden states but not in the unit token?** Add the R4 condition
`vec:free-pool`: one soft token per unit, the mean of free's last-layer code states over the unit's lines, from
the same pass. Also add `vec:E0-pool` as a control.
- If `free-pool` beats `free` (the unit token), the unit token is the bottleneck, and X1 should help.
- If `free-pool` also beats `recon`, H4 is reachable with the current backbone states.

**X0c. phi-4 queries.** Generate them with Ido's `bench/gen_queries.py`, in the hjepa_gen env with vLLM. This needs
a mostly free GPU (about 29 GB in bf16).
- They are needed for the H1 rule in every later experiment, and finish R2.

### X1. Units read their whole function (P1, 1 run, plus 1 optional)
Add `hierarchy.unit_tokens: tree | span | span_and_steps` (default `tree`, the current behaviour):
- `span_and_steps` (main arm): the unit token reads every code token of its function, plus its step tokens.
- `span` (only if `span_and_steps` helps): every code token of its function, no step tokens.
  - This tells us whether the step tokens still add anything.

**Targets:** H1 on function rows. H4, because R4 uses unit vectors.

**Cost:** one training run, plus the full scorecard (§3).

### X2. Code → code JEPA: predict a held-out unit from the rest of the program (P1, 1 run)
I-JEPA-style latent prediction across units, using the unused `objectives.masked_nodes` stub in `config.py`.

**Design:**
1. For a multi-unit program (37% of CodeContests-train), pick one target unit *u* at random.
2. Build a **context row**: the same program with *u*'s lines deleted, with node tokens as usual.
3. Append a `<pred_unit_ctx>` token. It reads the context row's unit, approach and intent tokens, but no code
   tokens. Its position is where *u* was.
4. **Target:** *u*'s projected unit embedding from the normal (full) row.
   - No detach, matching the current view loss. SIGReg is applied to the predictor outputs too.
5. **Loss:** cosine, weight `masked_nodes.weight` (start at 0.5, equal to the view loss).
6. Deleting *u*'s lines from the context row matters. Without it the causal code states after *u* would leak *u*'s
   code.

**Cost:** about one extra forward pass on 37% of examples, so about 2.5–3 h per run. Implementing the context row,
the new token and the loss, with tests, takes about a day.

**Targets:** H4, since it trains a unit vector to be predictable from, and predictive of, its neighbours.
Possibly H1 too, through more distinctive unit vectors.

**Base:** X1's winning setting if X1 helps, otherwise `free`.

### X3. More varied descriptions (P2, needs X0c's generation pipeline)
**Training data:**
- phi-4 paraphrases of every training node's description: 11.4k programs × about 9 nodes ≈ 100k short texts.
- CodeSearchNet-**train** docstring → function pairs, as extra unit-level examples.
  - Docstrings are stripped from the code.
  - Trees come from `bench/trees.py`.
  - CodeSearchNet-test (the evaluation pool) is excluded by repository.

**Training:** sample one description per node each epoch, from the teacher's or the paraphrases.

**Targets:** H1 on phi-4 queries and on human docstrings. Also H7 (transfer to real code).

**Cost:** generation is several GPU-hours, then one training run.

### X4. More data (P3, on the final recipe only)
CodeContests + TACO + KodCode, about 100k programs. This needs the cluster re-split and held-out evaluation pools
first (roadmap R3c, `next_steps` §3).

### Controls needed for the paper (after a recipe passes; not part of the recipe search)
These answer "is it the method?" rather than "can we make it work":
- **T7:** a plain contrastive embedder on the same backbone and data.
- **R5:** InfoNCE in our setup.
- The data-scaling curve.

They are listed in `plans/review_and_followups_2026-11-23.md` (branch `followups-2026-11-23`).

## 3. Scorecard: the same evaluation for every model

Built on Ido's `bench/r_eval.py` and the R4 scripts.
- **Port:** copied to `bench_v2/` on tzag, paths pointed at our workspace.
- **Baseline caches:** linked read-only to Ido's (qwen3-emb, gte-modernbert, UniXcoder, BM25, E0, E1), so baselines
  are not re-encoded.

| Id | Measure | Claim |
|---|---|---|
| S1 | Pointing R@1 for CC steps, TACO steps, KodCode units and TACO units, at 1 / 10 / 100 programs. Zero-shot `node_head` is the primary readout; `probe/node_raw` is secondary. | H1 |
| S2 | S1 with phi-4 queries (after X0c) | H1 |
| S3 | Human docstrings, CodeSearchNet files | H1, H7 |
| S4 | Same-problem retrieval on TACO, original and anonymised | reported |
| S5 | R4 gap share, vs `recon` and `E1`, both adapters (X0a) | H4 |
| S6 | KL(E0‖M) and perplexity, 5 corpora | H6 (guard) |

**Cost per model:** encoding about 15 min. R4 is about 15 min per reader condition, and each model needs 1–2
conditions. The `recon` and `E1` reader runs are reused.

## 4. Pass rules (fixed before any X1–X3 number exists)

**H1 holds** if, on S1 at 1 program, with the primary readout, all of these hold:
1. `free`-v2 beats the best off-the-shelf baseline on **all 4** rows by more than the seed spread (.003–.017 today).
2. It still beats that baseline on both **step** rows at 10 programs.
3. It keeps a margin of at least .05 on at least 3 of 4 rows with **phi-4 queries** (S2), and the paired bootstrap
   95% CI excludes 0.

**This rule differs from Ido's pre-registered R1 rule:**
- **Dropped:** same-problem retrieval (S4) as a pass condition. It is a program-to-program task, not span grounding,
  and it is where the 1000× retrieval-data gap matters most (`review_and_followups` §2). It is still reported.
- **Added:** the 10-program condition and the phi-4 condition, which make the rule stricter elsewhere.
- **Agreed with Ido on 2026-11-25, before any X1 number was read.** Both rules are reported either way.

**H4 holds** under Ido's pre-registered R4 rule, unchanged:
- gap share ≥ .20;
- the vector beats `recon`, paired CI excluding 0;
- the vector beats `E1`, paired CI excluding 0.

It must hold with the linear adapter. If X0a shows the adapter matters, it must also hold with the MLP adapter for
every condition.

**An ingredient is merged into `main`** if:
1. it improves its target measure by more than the seed spread, with the paired CI excluding 0;
2. it does not lower CC/TACO step pointing at 1 program by more than .02;
3. it does not raise KL(E0‖M) by more than 10% relative on any corpus.

**Stop rule:**
- If X1 and X2 both fail their targets and X0b shows `free-pool` ≤ `free`, stop the recipe search. Report it, and
  rethink the framing with Ido before X3 or X4.

## 5. Schedule
GPU-hours assume one L40S.

| Step | GPU | When |
|---|---|---|
| Prep: branch, `repo_recipe/` tree, `bench_v2/` port, X1 code and tests, configs | none | now |
| X0a + X0b | about 1.5 h | first free GPU |
| X1 `span_and_steps`: train and run the scorecard | about 3 h | right after X0 (can overlap X0) |
| X0c phi-4 queries | about 1–2 h, needs about 29 GB | when a second GPU frees, or after X1 training |
| X2: implement (no GPU), then train and run the scorecard | about 4 h | day 2 |
| X2r, re-wired X2: EMA target, separate predictor head, collapse guard (stops at step 800 if unit eff. rank < 20). Needs the owner's go-ahead to run. | about 3.5 h, or about 30 min if the guard stops it | after X2 |
| X2r w=.1: X2r with masked weight .1. Done 2026-11-27: fails, the masked-unit objective is parked (see the results doc). | about 3.2 h | after X2r |
| X1 `span`, if X1 helped | about 3 h | day 2–3 |
| X3: generation, then train and run the scorecard | about 6 h | after X1 and X2 results |
| X3a (paraphrases only; CSN pairs deferred to X3b). Done 2026-11-27: free, small gains on the targets, marginal on the merge rule (see the results doc). | 6.3 h | after X2r |
| Seeds 23 / 37 for the winning recipe | about 4 h | when a recipe passes |

## 6. Mechanics
- **Code:** the branch `recipe-v2`, in the worktree `/home/glifshitz/repos/code-jepa-recipe`.
- **Runs on tzag:** from `/mnt/storage/users/glifshitz/code-jepa/repo_recipe/`.
  - Sync: `rsync -a --delete` from the worktree.
  - Environment: `PYTHONPATH=repo_recipe/src` overrides the editable install, which points at `repo/`.
  - `repo/` and the released models are not touched.
- **Outputs:**
  - Training runs: `runs/recipe/<exp>_s<seed>`.
  - Scorecard: `runs/bench_v2/`.
  - Every result JSON plus its exact command goes into a dated `docs/RESULTS_<date>.md` on the branch.
- **GPU:** one GPU, chosen when free. The released runs used GPU 2; Ido used GPUs 2–3.
- **Training-run approval:** each run is listed in §5. Approving this plan approves those runs.
