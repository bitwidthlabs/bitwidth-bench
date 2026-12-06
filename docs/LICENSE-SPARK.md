# License notice: SparkModelBench (AGPL-3.0-only) inside bitwidth-bench

What AGPL-3.0 requires of us, what we actually do, and what would put us in breach.
Companion to `REPLACE-VS-IMPROVE.md` (the suite decision) and `docs/LEADERBOARD-IMPORT.md`
(the row contract).

## The three licenses in this repo

| Component | Path | License | Owner |
|---|---|---|---|
| bitwidth-bench (our runner, ingest, schema, docs) | `bitwidth_bench/`, `schema/`, `tests/`, `docs/` | MIT (`LICENSE`) | Bitwidth Labs |
| SparkModelBench harness | `vendor/sparkmodelbench/` (git submodule) | **AGPL-3.0-only** | Enntity Labs |
| RigMark | `vendor/sparkmodelbench/upstream/rigmark/` (their nested submodule) | MIT | Alex Ellis / OpenFaaS Ltd |
| RigMark Quality | `vendor/sparkmodelbench/upstream/rigmark-quality/` (their nested submodule) | MIT | Alex Ellis / OpenFaaS Ltd |

Pinned commits (the only versions this repo is tested against):

```
SparkModelBench   a90736ba4becf1ef35970f0a2232881c162776ad   https://github.com/Enntity/sparkmodelbench
RigMark           946394fa53db83a6865f6e3ae56594e1c299fb2a   https://github.com/alexellis/rigmark
RigMark Quality   452be9d2a9bb19c1085b8048991f6263df9f1b5f   https://github.com/Enntity/rigmark-quality
```

The pins live in three places that must agree: `.gitmodules` + the gitlink,
`bitwidth_bench/spark.py` (`PINNED_SHA`, `NESTED_PINS`), and the `upstream_sha` /
`upstreams` fields the harness itself writes into `result.json`. `check_pin()` and
`validate_row()` both refuse a row whose harness commit is not the pinned one.

## What AGPL-3.0 requires, and our position

AGPL-3.0 is GPL-3.0 plus §13, "Remote Network Interaction": if you modify the program and
let users interact with it over a network, you must offer them the corresponding source of
the modified version. §5 requires that modified versions carry prominent notices stating you
changed them, and that the license and the copyright notices stay intact. §6/§7a require the
source to be available under the same license alongside any object/binary distribution. §8
is automatic termination on violation, with a cure provision.

Applied to us, in the three shapes this code takes:

1. **Unmodified submodule, internal use.** We vendor their tree at a fixed commit and run it
   on our own lab machines against endpoints we control. No distribution, no network service
   built from their code. Obligations: none beyond keeping the notices intact — which we do,
   because we ship the submodule including `LICENSE`, `NOTICE` and their nested pins.
2. **Distribution as a submodule.** `git clone --recursive` hands a recipient their tree with
   `LICENSE` (AGPL-3.0 text), `NOTICE` (RigMark/RigMark Quality attribution) and
   `SPDX-License-Identifier: AGPL-3.0-only` headers in their files untouched. We do not
   relicense it, and our MIT `LICENSE` covers only our files. The submodule boundary is the
   legal boundary: nothing of theirs is copied into `bitwidth_bench/`.
3. **Modification.** This is where AGPL bites, and where we have chosen the strict rule:
   **we do not modify their files at all.** Everything Bitwidth adds lives in
   `bitwidth_bench/spark.py` and is launched as a subprocess through their own documented CLI
   (`run.py --base-url --model --metadata --out --lanes --comparison-id --effort
   [--portable] [--trial]`). Their `run.py` refuses to start if `run.py`, `protocol.json`,
   `field_guide.py`, `fidelity.py`, `needles.py` or `fidelity_corpus.json` are dirty against
   HEAD, and `check_pin(require_clean=True)` refuses the same thing before we ever launch it.
   If we ever do need a change, the rule is: publish it upstream as a PR to
   `Enntity/sparkmodelbench` under AGPL-3.0, and only pin the merged commit. A fork we keep
   private is not an option.

## How we comply, item by item

| Requirement | How it is met |
|---|---|
| Keep the license text | `vendor/sparkmodelbench/LICENSE` is the AGPL-3.0 text, present via the submodule. Never edited, never removed. |
| Keep third-party notices | `vendor/sparkmodelbench/NOTICE` (RigMark / RigMark Quality attribution, and the SparkGLM `bench/four_stream_video.py@b83e250` provenance for staggered C4) ships unchanged. Their files keep their `SPDX-License-Identifier` headers. |
| Keep the nested MIT licenses | `upstream/rigmark/LICENSE` and `upstream/rigmark-quality/LICENSE` come with the recursive submodule checkout. `check_pin()` verifies both nested pins before a measured run. |
| Prominent notice of what is ours vs theirs | This file, `REPLACE-VS-IMPROVE.md`, the README section below, and in-data labels: every Bitwidth addition is `extension: true` with a note naming it a Bitwidth extension, and rows carry `bitwidth_extended_depths` / `bitwidth_long_decode_lane` in `comparability.flags`. `metadata.harness` records `name: sparkmodelbench`, `license: AGPL-3.0-only`, `upstream_sha`, `pinned_sha`, `upstream_url` and the nested pins on every row. |
| Source availability for modifications | We publish any change upstream (see 3 above) and pin only merged commits, so the corresponding source is always their public repo at a named sha. Nothing to host separately. |
| §13 remote network interaction | We do not serve their harness as a network service. `spark-run` is a CLI a user runs themselves; `bitwidth-bench` never proxies their code to a third party, and the leaderboard import accepts *their output JSON*, not a running instance of their program. If we ever host a SparkModelBench-derived service that users interact with, §13 applies to the modified parts and this line must be re-read before launch. |
| No relicensing / no copy into our MIT files | `bitwidth_bench/spark.py` imports nothing from `vendor/` (no `sys.path` tricks, no copied constants beyond the pins and the depth tables we document as ours). Grep for `from card import`, `import bench`, `sys.path.insert` in our own package: none. |
| Attribution in human-readable form | README "License and attribution" section, this file, and `CARD.md`/`result.json` retained beside every row (`raw.retention`). |

## The rules for anyone editing this area

1. Never edit a file under `vendor/sparkmodelbench/`. If a change is needed, PR it upstream
   and pin the merged commit.
2. Never `pip install` their code into our package, and never copy a constant, prompt or
   corpus from `vendor/` into `bitwidth_bench/` without saying so here and labeling it in the
   data.
3. Never relax `check_pin()` or `validate_row()`'s pin equality check. A run against an
   unpinned or dirty harness is not a `bitwidth-suite-v2` row.
4. Keep `LICENSE`, `NOTICE` and the nested submodule licenses in the checkout. Do not add
   `.gitignore` rules that would drop them from a distribution.
5. Our own files stay MIT. If a future change makes our package a derivative work of AGPL code
   (shared process address space, generated code, a copied workload), this file is wrong and
   the package license has to be revisited with Wes before release.
6. Anything we publish that quotes their numbers must name the pinned commit, so a reader can
   reproduce it: `SparkModelBench a90736ba / RigMark 946394fa / RigMark Quality 452be9d2`.

## Not legal advice

This is an engineering compliance record, not a legal opinion. The two facts that keep us
comfortable are simple and verifiable: their code stays in a pinned submodule with its notices
intact, and our code never links against it — it only launches their CLI and reads the files
they write.
