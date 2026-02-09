# Tau2-Bench Analysis Toolkit

A collection of Python scripts for analyzing LLM agent benchmark results from [tau2-bench](https://github.com/sierra-research/tau2-bench) simulations. Generates beautiful visualizations and detailed statistics to understand model performance across customer service domains.

## Prerequisites

1. **Run the tau2-bench benchmark first.** These scripts analyze simulation output from [tau2-bench](https://github.com/sierra-research/tau2-bench). Follow their README to run benchmarks against your model — this produces the JSON simulation files these scripts consume.

2. **Clone this repo and add your data.**

```bash
git clone <this-repo-url>
cd tau2-telemetry

# Copy your tau2-bench simulation JSON files into the data directory
cp /path/to/your/tau2-bench/results/*.json data/simulations/
```

## Setup

### Install UV

If you don't have [UV](https://github.com/astral-sh/uv) installed yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Initialize the project

From the repo root, create the virtual environment and install all dependencies:

```bash
uv sync
```

This reads `pyproject.toml`, creates a `.venv`, and installs `matplotlib`, `numpy`, and `tabulate`.

### Running the scripts

Once synced, use `uv run` to execute any script — it automatically uses the project environment:

```bash
uv run python scripts/analyze_simulations.py data/simulations/ -o reports/
uv run python scripts/analyze_trials.py data/simulations/ -o reports/
uv run python scripts/analyze_trials_tools.py data/simulations/ -o reports/
```

---

## Sample Data

We've included a sample simulation file to help you get started:

```
data/simulations/test_sonnet45_airline.json
```

> **About this file:** A single-trial run of Claude Sonnet 4.5 on the airline domain. Contains realistic customer service scenarios like flight cancellations, booking modifications, and policy edge cases. Perfect for testing the scripts without needing your own data.

**Try it now:**

```bash
uv run python scripts/analyze_simulations.py data/simulations/ -o my_reports/
```

This will generate all analysis charts in `my_reports/` based on the sample data.

---

## Scripts Overview

### `analyze_simulations.py` - Main Analysis

> **What it does:** Comprehensive analysis of simulation results including pass rates, failure patterns, and tool reliability metrics.

```bash
uv run python scripts/analyze_simulations.py data/simulations/ -o reports/
```

**Generates:**

- `pass_rates_by_domain.png` - Overall success rates per domain
- `failure_breakdown.png` - Distribution of failure types
- `reward_breakdown_failures.png` - Reward analysis for failed episodes
- `tool_reliability.png` - Which tools are associated with failures
- `tool_reliability_{domain}.png` - Domain-specific tool reliability
- `tool_call_success_{domain}.png` - Individual tool call success rates

**Options:**

- `-o, --output DIR` - Output directory for charts
- `--json FILE` - Export analysis as JSON
- `--no-charts` - Skip chart generation

---

### `analyze_trials.py` - Cross-Trial Analysis

> **What it does:** Analyzes consistency across multiple trials of the same task. Identifies tools that behave differently in successful vs failed episodes.

```bash
uv run python scripts/analyze_trials.py data/simulations/ -o reports/
```

**Generates:**

- `outcome_breakdown.png` - Success/failure distribution with trial details
- `trial_consistency.png` - How consistent are results across trials?
- `tool_differential_{domain}.png` - Tools with biggest success/failure gaps
- `tool_patterns_{domain}.png` - Tool usage patterns comparison

---

### `analyze_trials_tools.py` - Per-Trial Tool Analysis

> **What it does:** Breaks down tool call success/failure rates by trial number. Shows whether certain trials have more tool errors than others.

```bash
uv run python scripts/analyze_trials_tools.py data/simulations/ -o reports/
```

**Generates:**

- `tool_call_by_trial_{domain}.png` - Failure rates per trial
- `tool_failures_heatmap_{domain}.png` - Which tools fail in which trials

---

### `chart_style.py` - Styling Module

> **What it does:** Provides consistent Tailwind-inspired styling for all charts. Imported by other scripts automatically.

---

## Sample Figures

### Overview Charts

#### Pass Rates by Domain

![Pass Rates](figures/pass_rates_by_domain.png)

**Key Insight:** Claude Sonnet 4.5 performance across three customer service domains:

- **Retail:** 83.1% pass rate (+40.8pp vs Claude 3.5 Sonnet baseline)
- **Airline:** 65.5% pass rate (+16.6pp vs baseline)
- **Telecom:** 55.5% pass rate (+17.7pp vs baseline)

> **Note:** Retail shows highest absolute performance. Telecom is the most challenging domain with nearly half of episodes failing.

---

#### Failure Analysis

![Reward Breakdown](figures/reward_breakdown_failures.png)

**Key Insight:**

- **(Failure Breakdown):** All 349 failures terminate via `user_stop` (100%). This means the simulated user ended the conversation - no agent crashes, timeouts, or system errors. All failures are behavioral, not technical.

- **(Evaluation Criteria Failed):** Shows which evaluation criteria caused failures:
  - `ENV_ASSERTION` (198): Policy/constraint violations (e.g., attempting forbidden actions)
  - `DB` (137): Database state didn't match expected outcome (wrong actions taken)
  - `COMMUNICATE` (21): Failed to communicate required information to user
  - `ACTION` (5): Performed incorrect action

> **Note:** Most failures stem from constraint violations and incorrect database operations, not communication errors. This suggests improving policy adherence would have the biggest impact.

---

#### Trial Consistency

![Trial Consistency](figures/trial_consistency.png)

![Outcome Breakdown](figures/outcome_breakdown.png)

**Key Insight:** Shows how consistent results are across 4 trials per task:

| Domain      | 4/4 Pass | 0/4 Pass | Mixed (1-3) | Total Tasks |
| ----------- | -------- | -------- | ----------- | ----------- |
| **Retail**  | 81 (71%) | 7 (6%)   | 26 (23%)    | 114         |
| **Telecom** | 47 (41%) | 33 (29%) | 34 (30%)    | 114         |
| **Airline** | 26 (52%) | 12 (24%) | 12 (24%)    | 50          |

> **Note:** Retail is most consistent with 71% of tasks passing all trials. Telecom has the most "hard" tasks (29% fail all 4 trials). Mixed results indicate non-deterministic behavior or borderline edge cases worth investigating.

---

### Tool Call Success by Trial

Shows tool call failure rates broken down by trial number. Color coding: **Teal** (< 1%), **Orange** (1-2%), **Red** (> 2%)

|                      Airline                       |                      Telecom                       |                      Retail                      |
| :------------------------------------------------: | :------------------------------------------------: | :----------------------------------------------: |
| ![Airline](figures/tool_call_by_trial_airline.png) | ![Telecom](figures/tool_call_by_trial_telecom.png) | ![Retail](figures/tool_call_by_trial_retail.png) |

**Key Insight:**

| Domain      | Failure Rate | Total Failures | Calls/Trial | Color      |
| ----------- | ------------ | -------------- | ----------- | ---------- |
| **Airline** | ~0.6%        | ~8             | ~345        | Teal       |
| **Telecom** | ~1.7-1.9%    | ~150           | ~2,100      | Orange     |
| **Retail**  | ~2.0-2.3%    | ~70            | ~830        | Orange/Red |

> **Note:** Failure rates are remarkably stable across all 4 trials within each domain - no trial-specific anomalies. This indicates systematic issues rather than random failures. Airline's low failure rate (all teal) makes it the best-performing domain for tool call reliability.

---

### Tool Reliability by Domain

Shows which tools are most associated with failed episodes (not individual call errors, but episode outcomes).

|                     Airline                      |                     Telecom                      |                     Retail                     |
| :----------------------------------------------: | :----------------------------------------------: | :--------------------------------------------: |
| ![Airline](figures/tool_reliability_airline.png) | ![Telecom](figures/tool_reliability_telecom.png) | ![Retail](figures/tool_reliability_retail.png) |

**Key Insight:** This chart tracks **episode outcomes**, not individual tool call errors. A high "fail" percentage means the tool was used in episodes that ultimately failed.

**Airline examples:**

- `cancel_reservation`: 66% failure association - cancellation scenarios are inherently challenging
- `get_reservation_details`: Most used (492 calls) but only 38% failure association - reliable core tool

> **Note:** High failure association doesn't mean the tool is broken. It often indicates the tool is used in complex workflows with more edge cases or stricter policy requirements.

---

### Tool Call Success Rates

Individual tool call success/failure based on the `error` field. Orange bars indicate < 90% success. Red bars (< 70%) often indicate **hallucinated tools** the model invented.

|                      Airline                      |                      Telecom                      |                     Retail                      |
| :-----------------------------------------------: | :-----------------------------------------------: | :---------------------------------------------: |
| ![Airline](figures/tool_call_success_airline.png) | ![Telecom](figures/tool_call_success_telecom.png) | ![Retail](figures/tool_call_success_retail.png) |

**Key Insight:**

- **Airline (Excellent):** Only 2 tools with any failures:
  - `book_reservation`: 26/30 (87% success) - 4 failed
  - `update_reservation_flights`: 68/73 (93% success) - 5 failed
  - All other tools: 100% success rate

- **Retail:** `find_user_id_by_email` has 77% success (28 failures) - likely invalid email format inputs

- **Telecom:** Contains hallucinated tools like `$DEVICE_ACTION` with 0% success - the model invented non-existent tools

> **Note:** Orange/red bars warrant investigation for argument validation issues. Most failures come from invalid arguments passed to real tools, not from the tools themselves.

---

### Tool Failures Heatmap

Which tools fail in which trials. Darker = more failures.

|                        Airline                        |                        Telecom                        |                       Retail                        |
| :---------------------------------------------------: | :---------------------------------------------------: | :-------------------------------------------------: |
| ![Airline](figures/tool_failures_heatmap_airline.png) | ![Telecom](figures/tool_failures_heatmap_telecom.png) | ![Retail](figures/tool_failures_heatmap_retail.png) |

**Key Insight:** Sparse heatmaps = good performance. Dense heatmaps = systematic issues.

- **Airline (sparse):** Only 2 tools with any failures, ~8 total:
  - `update_reservation_flights`: 2 failures in Trial 0, 1 each in Trials 1-3
  - `book_reservation`: 2 failures in Trial 1, 1 each in Trials 2-3

- **Retail (dense):** 6 tools with failures, ~70 total:
  - `find_user_id_by_email`: Consistently 7 failures per trial (systematic issue)
  - `find_user_id_by_name_zip`: 5-6 failures per trial

- **Telecom:** Most failures overall (~150), spread across many tools

> **Note:** **Airline is the best-performing domain** with only 0.6% tool call failure rate. Consistent failures across all trials indicate systematic issues (e.g., input validation). Trial-specific failures suggest edge cases.

---

### Tool Differential Analysis

Shows how much more a tool appears in failed vs successful episodes. Right (red) = failure-associated, Left (teal) = success-associated.

|                      Airline                      |                      Telecom                      |                     Retail                      |
| :-----------------------------------------------: | :-----------------------------------------------: | :---------------------------------------------: |
| ![Airline](figures/tool_differential_airline.png) | ![Telecom](figures/tool_differential_telecom.png) | ![Retail](figures/tool_differential_retail.png) |

**Key Insight (Airline example):**

**Failure-associated (red bars, right):**

- `cancel_reservation` (+23.6%): Cancellation workflows are challenging
- `get_flight_status` (+19.7%): Status checks often precede problematic scenarios
- `search_onestop_flight` (+19.5%): Complex multi-leg searches have more failure modes

**Success-associated (teal bars, left):**

- `update_reservation_passengers` (-9.2%): Passenger updates are straightforward
- `update_reservation_baggages` (-6.5%): Baggage updates are well-handled
- `transfer_to_human_agents` (-5.2%): Knowing when to escalate = winning strategy

> **Note:** Tools near zero are neutral - used equally regardless of outcome. Focus investigation on tools with large positive differentials.

---

### Tool Usage Patterns

Compares tool usage between successful and failed episodes **for mixed-result tasks only** (tasks that have both pass and fail trials).

|                    Airline                    |                    Telecom                    |                   Retail                    |
| :-------------------------------------------: | :-------------------------------------------: | :-----------------------------------------: |
| ![Airline](figures/tool_patterns_airline.png) | ![Telecom](figures/tool_patterns_telecom.png) | ![Retail](figures/tool_patterns_retail.png) |

**Key Insight (Airline - 12 mixed-result tasks):**

**Tools ONLY in passed trials (teal, left):**

- `transfer_to_human_agents` (3x): Escalating to human = winning strategy
- `send_certificate` (2x): Successfully completing certificate workflows
- `search_direct_flight`, `get_flight_status`, `book_reservation` (1x each)

**Tools ONLY in failed trials (red, right):**

- `cancel_reservation` (4x): Attempting cancellation often leads to failure
- `search_onestop_flight`, `book_reservation`, `transfer_to_human_agents` (1x each)

> **Note:** This chart identifies which tools/workflows **distinguish** success from failure when running the same task. Tools appearing only in passed trials represent winning strategies. Tools appearing only in failed trials indicate problematic approaches.

---

## Data Format

The scripts expect simulation JSON files with this structure:

```json
{
  "info": {
    "model": "claude-3-5-sonnet-20241022",
    "environment_info": {
      "domain_name": "airline"
    },
    "num_trials": 4
  },
  "simulations": [
    {
      "task_id": "task_001",
      "reward": 1.0,
      "messages": [
        {
          "role": "assistant",
          "tool_calls": [
            { "id": "call_123", "name": "get_user_info", "arguments": "..." }
          ]
        },
        {
          "role": "tool",
          "id": "call_123",
          "content": "...",
          "error": false
        }
      ]
    }
  ]
}
```

**Key fields:**

- `reward`: Episode outcome (> 0 = success)
- `tool_calls`: Tools invoked by the model
- `error`: Boolean indicating if the tool call failed

---

## Dependencies

All dependencies are managed via `pyproject.toml`. Key packages:

- `matplotlib` - Chart generation
- `numpy` - Data processing
- `tabulate` - Console output formatting

UV handles everything automatically - just run the scripts!

---

## License

MIT
