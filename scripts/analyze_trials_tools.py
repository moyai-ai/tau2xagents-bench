#!/usr/bin/env python3
"""
Per-Trial Tool Call Analysis

Analyzes tool call success/failure rates broken down by trial number.
This shows whether certain trials (e.g., trial 0 vs trial 3) have different failure patterns.

Complements analyze_simulations.py which shows aggregated stats.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from chart_style import (
    apply_style,
    get_chart_colors,
    get_success_failure_colors,
    COLORS_LIGHT,
)


def load_simulation_files(paths: list[Path]) -> list[dict]:
    """Load simulation JSON files."""
    results = []
    for path in paths:
        if path.is_file() and path.suffix == ".json":
            results.append(json.loads(path.read_text()))
        elif path.is_dir():
            for f in path.glob("sonnet45*.json"):
                results.append(json.loads(f.read_text()))
    return results


def analyze_tool_calls_by_trial(data_list: list[dict]) -> dict:
    """Analyze tool call success/failure rates by trial number.

    Returns: {
        domain: {
            'by_trial': {trial_idx: {'total': N, 'success': N, 'failure': N, 'tools': {tool: stats}}},
            'num_trials': N,
            'tools_with_failures': {tool: {trial_idx: failure_count}}
        }
    }
    """
    results = {}

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]
        num_trials = data["info"].get("num_trials", 4)

        if domain not in results:
            results[domain] = {
                'by_trial': defaultdict(lambda: {
                    'total': 0,
                    'success': 0,
                    'failure': 0,
                    'tools': defaultdict(lambda: {'total': 0, 'success': 0, 'failure': 0})
                }),
                'num_trials': num_trials,
                'tools_with_failures': defaultdict(lambda: defaultdict(int))
            }

        # Group simulations by task_id to determine trial index
        task_sims = defaultdict(list)
        for sim in data["simulations"]:
            task_sims[sim["task_id"]].append(sim)

        # Process each task's trials
        for task_id, sims in task_sims.items():
            for trial_idx, sim in enumerate(sims):
                if trial_idx >= num_trials:
                    break  # Safety check

                trial_stats = results[domain]['by_trial'][trial_idx]
                messages = sim.get("messages", [])
                pending_calls = {}  # {tool_call_id: tool_name}

                for msg in messages:
                    # Collect tool calls
                    if msg.get("tool_calls"):
                        for tc in msg["tool_calls"]:
                            tc_id = tc.get("id")
                            tc_name = tc.get("name", "unknown")
                            if tc_id:
                                pending_calls[tc_id] = tc_name

                    # Process tool responses
                    if msg.get("role") == "tool":
                        tc_id = msg.get("id")
                        is_error = msg.get("error", False)

                        if tc_id and tc_id in pending_calls:
                            tool_name = pending_calls[tc_id]

                            trial_stats['total'] += 1
                            trial_stats['tools'][tool_name]['total'] += 1

                            if is_error:
                                trial_stats['failure'] += 1
                                trial_stats['tools'][tool_name]['failure'] += 1
                                results[domain]['tools_with_failures'][tool_name][trial_idx] += 1
                            else:
                                trial_stats['success'] += 1
                                trial_stats['tools'][tool_name]['success'] += 1

    # Convert defaultdicts to regular dicts for cleaner output
    for domain in results:
        results[domain]['by_trial'] = dict(results[domain]['by_trial'])
        results[domain]['tools_with_failures'] = {
            k: dict(v) for k, v in results[domain]['tools_with_failures'].items()
        }
        for trial_idx in results[domain]['by_trial']:
            results[domain]['by_trial'][trial_idx]['tools'] = dict(
                results[domain]['by_trial'][trial_idx]['tools']
            )

    return results


def print_trial_summary(analysis: dict):
    """Print per-trial breakdown to console."""
    print()
    print("=" * 80)
    print("Tool Call Success by Trial")
    print("=" * 80)

    for domain, data in analysis.items():
        num_trials = data['num_trials']
        by_trial = data['by_trial']

        print()
        print(f"Domain: {domain.upper()}")
        print("-" * 60)
        print(f"{'Trial':<10} {'Total Calls':>12} {'Failures':>10} {'Failure Rate':>14}")
        print("-" * 60)

        for trial_idx in range(num_trials):
            if trial_idx in by_trial:
                stats = by_trial[trial_idx]
                total = stats['total']
                failure = stats['failure']
                rate = (failure / total * 100) if total > 0 else 0
                print(f"Trial {trial_idx:<4} {total:>12} {failure:>10} {rate:>13.2f}%")

        # Show tools with trial-specific failures
        tools_with_failures = data['tools_with_failures']
        if tools_with_failures:
            print()
            print("  Tools with failures by trial:")
            # Sort by total failures
            sorted_tools = sorted(
                tools_with_failures.items(),
                key=lambda x: sum(x[1].values()),
                reverse=True
            )
            for tool, trial_failures in sorted_tools[:10]:  # Top 10
                parts = [f"T{t}:{c}" for t, c in sorted(trial_failures.items())]
                print(f"    {tool:<35} {', '.join(parts)}")

        print()


def generate_trial_charts(analysis: dict, output_dir: Path, theme: str = "light"):
    """Generate per-trial visualization charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    apply_style(theme)
    colors = COLORS_LIGHT
    chart_colors = get_chart_colors(5, theme)
    success_color, failure_color = get_success_failure_colors(theme)

    for domain, data in analysis.items():
        num_trials = data['num_trials']
        by_trial = data['by_trial']

        # Prepare data for chart
        trials = list(range(num_trials))
        totals = [by_trial.get(t, {}).get('total', 0) for t in trials]
        failures = [by_trial.get(t, {}).get('failure', 0) for t in trials]
        successes = [by_trial.get(t, {}).get('success', 0) for t in trials]
        failure_rates = [(f / t * 100) if t > 0 else 0 for f, t in zip(failures, totals)]

        # Chart 1: Stacked bar chart (success/failure counts)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        x = np.arange(len(trials))
        width = 0.6

        # Left: Stacked success/failure
        bars1 = ax1.bar(x, successes, width, label='Success', color=success_color)
        bars2 = ax1.bar(x, failures, width, bottom=successes, label='Failure', color=failure_color)

        ax1.set_xlabel('Trial Number', fontsize=11)
        ax1.set_ylabel('Tool Calls', fontsize=11)
        ax1.set_title(f'Tool Call Outcomes by Trial - {domain.upper()}', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'Trial {t}' for t in trials])
        ax1.legend(loc='upper right')

        # Add total labels
        for i, (s, f, t) in enumerate(zip(successes, failures, totals)):
            ax1.annotate(f'{t}', xy=(i, t + 5), ha='center', fontsize=9, color=colors["muted_foreground"])

        # Right: Failure rate comparison
        bar_colors = [failure_color if r > 2 else colors["warning"] if r > 1 else success_color for r in failure_rates]
        bars3 = ax2.bar(x, failure_rates, width, color=bar_colors)

        ax2.set_xlabel('Trial Number', fontsize=11)
        ax2.set_ylabel('Failure Rate (%)', fontsize=11)
        ax2.set_title(f'Tool Call Failure Rate by Trial - {domain.upper()}', fontsize=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels([f'Trial {t}' for t in trials])

        # Add rate labels
        for i, (r, f) in enumerate(zip(failure_rates, failures)):
            ax2.annotate(f'{r:.2f}%\n({f} fails)', xy=(i, r + 0.1), ha='center', fontsize=9,
                        color=colors["muted_foreground"])

        plt.tight_layout()
        plt.savefig(output_dir / f'tool_call_by_trial_{domain}.png', dpi=150)
        plt.close()

        # Chart 2: Per-tool failure heatmap (if there are failures)
        tools_with_failures = data['tools_with_failures']
        if tools_with_failures:
            # Get top 10 tools by total failures
            sorted_tools = sorted(
                tools_with_failures.items(),
                key=lambda x: sum(x[1].values()),
                reverse=True
            )[:10]

            if sorted_tools:
                fig, ax = plt.subplots(figsize=(10, max(6, len(sorted_tools) * 0.6)))

                tool_names = [t[0] for t in sorted_tools]
                # Create matrix: rows=tools, cols=trials
                matrix = np.zeros((len(tool_names), num_trials))
                for i, (tool, trial_failures) in enumerate(sorted_tools):
                    for trial_idx, count in trial_failures.items():
                        matrix[i, trial_idx] = count

                im = ax.imshow(matrix, cmap='Reds', aspect='auto')

                ax.set_xticks(np.arange(num_trials))
                ax.set_xticklabels([f'Trial {t}' for t in range(num_trials)])
                ax.set_yticks(np.arange(len(tool_names)))
                ax.set_yticklabels(tool_names, fontsize=9)

                ax.set_xlabel('Trial Number', fontsize=11)
                ax.set_title(f'Tool Failures Heatmap - {domain.upper()}', fontsize=12)

                # Add text annotations
                for i in range(len(tool_names)):
                    for j in range(num_trials):
                        val = int(matrix[i, j])
                        if val > 0:
                            ax.text(j, i, str(val), ha='center', va='center',
                                   color='white' if val > matrix.max() / 2 else 'black', fontsize=10)

                plt.colorbar(im, ax=ax, label='Failure Count')
                plt.tight_layout()
                plt.savefig(output_dir / f'tool_failures_heatmap_{domain}.png', dpi=150)
                plt.close()

    print(f"Charts saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze tool call success/failure by trial number",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Simulation JSON files or directories")
    parser.add_argument("--output", "-o", type=Path, help="Output directory for charts")

    args = parser.parse_args()

    print("Loading simulation files...")
    data_list = load_simulation_files(args.paths)

    if not data_list:
        print("No simulation files found!")
        return 1

    print(f"Loaded {len(data_list)} simulation file(s)")

    # Analyze
    analysis = analyze_tool_calls_by_trial(data_list)

    # Print summary
    print_trial_summary(analysis)

    # Generate charts
    if args.output:
        generate_trial_charts(analysis, args.output)

    return 0


if __name__ == "__main__":
    exit(main())
