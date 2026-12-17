# Tool Schema Design and Root-Cause Discovery in Post-Silicon ATE Data

Companion code for [*Does Tool Schema Design Bound the Root-Cause Discovery Rate of a Tool-Calling LLM Agent on Post-Silicon ATE Data?*](docs/Mayank_Konduri_AI-Assisted_Root-Cause_Triage.pdf)

**Venkata Naga Mayank Konduri**, Chandra Department of Electrical and Computer Engineering, The University of Texas at Austin

## Research Question

> **Does the schema of the analysis tools place a measurable bound on an LLM agent's ability to discover the root-cause structure of post-silicon ATE excursions?**

## Findings

| Configuration | Dimensions (of 4) | Values (of 4) | Spurious on control |
|---|---|---|---|
| `minimal`   | 0.0 | 0.0 | 0.0 |
| `minimal_f` | 3.0 | 2.6 | 2.6 |
| `reduced`   | 3.8 | 2.8 | 2.4 |
| `full`      | 4.0 | 3.8 | 2.8 |

**Coverage bounds discovery.** `minimal` recovered nothing in any run,
halting after two queries because no third question existed.
`minimal_f` missed `LOT_ID` in all five runs; it can filter to a lot
but cannot group by lot ($p = 0.008$).

**Composition bounds precision.** `reduced` and `full` named nearly the
same dimensions but differed on locating the values within them, and
`reduced` described the condition as four independent effects in four
of five runs ($p = 0.021$).

**Capability increases false discovery.** On control data with no
defect, 22 of 25 runs reported a cause anyway. The only configuration
that stayed silent was the one unable to examine anything.

## Overview

When a production lot's yield falls below its statistical limit, a fabless semiconductor company has only test data to work from, not the physical silicon. An engineer must diagnose the cause from the datalog by choosing which dimension to group along next:

`LOT_ID` · `WAFER_ID` · `SITE_NUM` · `TEMP_C` · `VDD` · `SPATIAL`

A failure may be visible only along the correct dimension, or only where several dimensions coincide.

This repository implements that investigation as a **tool-calling LLM agent** and measures how much root-cause discovery survives when analysis tools are withheld. The model, prompt, data, and iteration limit are identical across every run. Only two properties of the tool schema vary:

- **Coverage:** how many query functions are exposed, which determines the dimensions the agent can observe.
- **Composition:** whether filters are exposed, which determines whether one query can be narrowed by the result of another.

|                 | **No Filters** | **Filters** |
| --------------- | -------------- | ----------- |
| **2 Functions** | `minimal`      | `minimal_f` |
| **6 Functions** | `reduced`      | `full`      |

`reduced` and `full` expose the same six functions, which isolates composition from tool count. Filters are removed from both the schema and dispatch, so an argument the model was never shown cannot take effect.

`get_fail_rate_by_condition` and `get_yield_by_region` deliberately return marginal views only. Crossed grids would give every configuration a two-way intersection and undermine the ablation.

## Injected Condition

The defect models a **partial ozone-valve restriction during atomic layer deposition of the HfO₂ gate dielectric**. Reduced oxidant leaves oxygen vacancies, which raise threshold voltage, reduce mobility, lower drive current by about **12%**, and increase propagation delay by about **14%**. Film thickness is unchanged, so in-line metrology does not flag it.

Affected die fail only where four dimensions intersect:

| Dimension | Injected Value                                  |
| --------- | ----------------------------------------------- |
| `LOT_ID`  | `L47`, `L48` — the two most recent lots         |
| `SPATIAL` | Upper-left perimeter, NW octant at outer radius |
| `TEMP_C`  | `85 °C`                                         |
| `VDD`     | `0.75 V`                                        |

Four of ten tests are affected, all drive- or timing-limited: `core_fmax` · `vmin_core` · `pll_lock` · `sram_bist`. Both leakage tests are deliberately unaffected, since leakage degrades at high supply voltage and this condition appears at low voltage.

### Detectability

The condition occupies **339 of 112,500 rows (0.30%)**, spread across **199 of 3,750 die**. Each dimension is individually visible, but none is conclusive:

| View                 |   Affected |   Baseline |
| -------------------- | ---------: | ---------: |
| By lot               | 0.66–0.69% | 0.14–0.16% |
| By temperature       |      0.81% | 0.11–0.17% |
| By voltage           |      0.78% | 0.14–0.16% |
| By wafer region      |      1.47% |      0.14% |
| **All four crossed** |  **72.0%** |  **0.14%** |

An agent that cannot filter before aggregating sees four elevated marginals and must infer how they relate.

## Pipeline

1. **Generation:** five lots × five wafers × 150 die × three temperature insertions × ten parametric tests give 112,500 rows per dataset, with columns based on STDF-style datalogs. The control and defect datasets share a random seed and differ only by the injected condition.
2. **Excursion gate:** `triage.sh` compares die-level yield against a statistical limit, following the approach in **AEC-Q002**. It decides whether an investigation is needed, not what the cause is. The control dataset still goes to the agent so that false root-cause reports can be measured.
3. **Investigation:** the agent receives the datalog path, the gate report, and its tool schemas, then queries in a reason–act loop for up to **16 iterations**. All computation runs locally in `analyze.py`. The model **never sees the raw datalog**, only compact summaries.
4. **Reporting:** each run states the responsible dimensions, their values, whether they interact or act independently, and whether that was measured or inferred.

| Dataset         | Parametric Yield | Disposition |
| --------------- | ---------------: | ----------- |
| Control         |           95.79% | Release     |
| Injected defect |           91.60% | Hold        |

## Experiment Design

**4 configurations × 2 datasets × 5 repeats = 40 runs.** Repeats are needed because the agent chooses each query from the conversation so far, so identical conditions can produce different investigations.

Scoring is automatic. `results/results.csv` records the dimensions, values, and structure each run declared, what it got right, wrong, or missed, and its iterations, queries, and token usage. `WAFER_ID` and `SITE_NUM` are distractors: declaring either counts as an error.

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

python src/gen_data.py                                # seeded: writes data/clean.csv and data/defect_4d.csv
bash src/triage.sh data/defect_4d.csv                 # excursion gate
python src/run_matrix.py                              # all 40 runs: writes results/results.csv
python src/agent.py data/defect_4d.csv full           # a single configuration
python src/report_pdf.py runs/full_defect_4d_0.json  # render a run as a PDF
```

```text
src/
├── gen_data.py       # Seeded synthetic datalog generator
├── triage.sh         # Automated excursion gate
├── analyze.py        # Six query functions over the converted datalog
├── tools.py          # JSON schemas, ablation configurations, and dispatch
├── agent.py          # Reason–act investigation loop
├── run_matrix.py     # Experiment driver and scoring
└── report_pdf.py     # Renders individual runs as reviewable PDFs

data/                 # Generated CSVs (not committed)
runs/                 # Gate reports and per-run transcripts
results/              # results.csv and rendered reports
```

## Scope and Limitations

- The datalog is simulated after conversion from STDF; no binary STDF records are parsed.
- `TEMP_C` and `VDD` are explicit columns. Production datalogs may encode test conditions in test names or separate files.
- The **95.8% baseline** is parametric yield only. Gross functional failures, which often dominate wafer-sort loss, are not modeled.
- The agent has no process, equipment, maintenance, or manufacturing-history records, so it can **localize a failure within the test data but cannot establish its physical cause**. Every final report states this.

## Example Output

[![Example agent report](docs/report_page1.png)](results/full_defect_4d.pdf)

*Click the page for the full report.*

This `full` run on the injected dataset made **25 queries across 12 iterations**, 18 of them filtered, and declared all four injected dimensions with their correct values. Each finding traces back to a numbered query, so an engineer can check any claim against the data. Queries 12 through 14 show the agent narrowing to the affected population one condition at a time.
