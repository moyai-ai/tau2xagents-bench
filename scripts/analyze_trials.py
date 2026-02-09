#!/usr/bin/env python3
"""
Cross-Trial Analysis Module

Analyzes tau2-bench simulation results across multiple trials:
- Outcome breakdown (success vs failure by domain)
- Trial consistency per task
- Cross-trial tool comparison
- Tool failure patterns across passes
"""

import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Optional
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

# Import custom chart styling
from chart_style import (
    apply_style, get_chart_colors, get_success_failure_colors,
    COLORS_LIGHT, add_value_labels
)

# Official baselines (from compare_baseline.py)
OFFICIAL_BASELINES = {
    "claude-3-5-sonnet": {"airline": 0.489, "retail": 0.423, "telecom": 0.378, "overall": 0.456},
    "claude-sonnet-4-5": {"airline": 0.489, "retail": 0.423, "telecom": 0.378, "overall": 0.456},
}


def load_simulation_file(path: Path) -> dict:
    """Load and parse a simulation JSON file."""
    return json.loads(path.read_text())


def load_simulation_files(paths: list[Path]) -> list[dict]:
    """Load multiple simulation files."""
    results = []
    for path in paths:
        if path.is_file() and path.suffix == ".json":
            results.append(load_simulation_file(path))
        elif path.is_dir():
            for f in path.glob("sonnet45*.json"):
                results.append(load_simulation_file(f))
    return results


def extract_tool_calls(simulation: dict) -> list[dict]:
    """Extract all tool calls from a simulation's messages."""
    tool_calls = []
    for i, msg in enumerate(simulation.get("messages", [])):
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tool_calls.append({
                    "turn": i,
                    "name": tc.get("name", "unknown"),
                    "arguments": tc.get("arguments", {}),
                    "id": tc.get("id"),
                })
    return tool_calls


def group_by_task(data_list: list[dict]) -> dict:
    """
    Group simulations by task_id, maintaining trial order.

    Returns:
        {
            "domain_name": {
                "task_id": [sim_trial_0, sim_trial_1, sim_trial_2, sim_trial_3],
                ...
            },
            ...
        }
    """
    grouped = defaultdict(lambda: defaultdict(list))

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]
        num_trials = data["info"].get("num_trials", 1)

        for sim in data["simulations"]:
            task_id = sim["task_id"]
            grouped[domain][task_id].append(sim)

    # Convert to regular dict
    return {domain: dict(tasks) for domain, tasks in grouped.items()}


def analyze_outcome_breakdown(data_list: list[dict]) -> dict:
    """
    Analyze success vs failure breakdown by domain.

    All episodes terminate with 'user_stop' (user simulator ends conversation).
    Success/failure is determined by reward_info.reward (1.0 = success, 0.0 = failure).
    """
    results_by_domain = defaultdict(lambda: {
        "total": 0,
        "success": 0,
        "failure": 0,
        "success_episodes": [],
        "failure_episodes": [],
    })

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]

        for sim in data["simulations"]:
            reward = sim["reward_info"]["reward"]
            is_success = reward > 0

            episode_info = {
                "task_id": sim["task_id"],
                "reward": reward,
                "termination_reason": sim["termination_reason"],
                "duration": sim["duration"],
            }

            results_by_domain[domain]["total"] += 1

            if is_success:
                results_by_domain[domain]["success"] += 1
                results_by_domain[domain]["success_episodes"].append(episode_info)
            else:
                results_by_domain[domain]["failure"] += 1
                results_by_domain[domain]["failure_episodes"].append(episode_info)

    return dict(results_by_domain)


def analyze_trial_consistency(grouped_data: dict) -> dict:
    """
    Analyze how consistent outcomes are across trials for each task.

    Returns distribution of: 4/4 pass, 3/4 pass, 2/4 pass, 1/4 pass, 0/4 pass
    """
    consistency = defaultdict(lambda: {
        "4_of_4": 0,  # All trials pass
        "3_of_4": 0,
        "2_of_4": 0,
        "1_of_4": 0,
        "0_of_4": 0,  # All trials fail
        "total_tasks": 0,
        "task_details": [],
    })

    for domain, tasks in grouped_data.items():
        for task_id, trials in tasks.items():
            passed_count = sum(1 for t in trials if t["reward_info"]["reward"] > 0)
            total_trials = len(trials)

            task_detail = {
                "task_id": task_id,
                "passed": passed_count,
                "total": total_trials,
                "trial_results": [t["reward_info"]["reward"] > 0 for t in trials],
            }

            consistency[domain]["total_tasks"] += 1
            consistency[domain]["task_details"].append(task_detail)

            # Categorize by consistency level
            if total_trials == 4:
                key = f"{passed_count}_of_4"
                consistency[domain][key] += 1
            else:
                # Handle non-4 trial cases
                ratio = passed_count / total_trials if total_trials > 0 else 0
                if ratio == 1.0:
                    consistency[domain]["4_of_4"] += 1
                elif ratio >= 0.75:
                    consistency[domain]["3_of_4"] += 1
                elif ratio >= 0.5:
                    consistency[domain]["2_of_4"] += 1
                elif ratio > 0:
                    consistency[domain]["1_of_4"] += 1
                else:
                    consistency[domain]["0_of_4"] += 1

    return dict(consistency)


def analyze_cross_trial_tools(grouped_data: dict) -> dict:
    """
    Compare tool usage between passed and failed trials of the same task.

    Find tools that appear more in failed trials vs passed trials.
    """
    results = {}

    for domain, tasks in grouped_data.items():
        tool_in_pass = defaultdict(int)  # tool -> count in passed trials
        tool_in_fail = defaultdict(int)  # tool -> count in failed trials
        total_passed_trials = 0
        total_failed_trials = 0

        for task_id, trials in tasks.items():
            for trial in trials:
                is_success = trial["reward_info"]["reward"] > 0
                tool_calls = extract_tool_calls(trial)
                tools_used = set(tc["name"] for tc in tool_calls)

                if is_success:
                    total_passed_trials += 1
                    for tool in tools_used:
                        tool_in_pass[tool] += 1
                else:
                    total_failed_trials += 1
                    for tool in tools_used:
                        tool_in_fail[tool] += 1

        # Compute differential: tools more in failures vs passes
        all_tools = set(tool_in_pass.keys()) | set(tool_in_fail.keys())
        tool_analysis = {}

        for tool in all_tools:
            pass_count = tool_in_pass[tool]
            fail_count = tool_in_fail[tool]

            # Normalize by total trials
            pass_rate = pass_count / total_passed_trials if total_passed_trials > 0 else 0
            fail_rate = fail_count / total_failed_trials if total_failed_trials > 0 else 0

            # Differential: positive = more in failures, negative = more in passes
            differential = fail_rate - pass_rate

            tool_analysis[tool] = {
                "in_passed_trials": pass_count,
                "in_failed_trials": fail_count,
                "pass_rate": pass_rate,  # % of passed trials using this tool
                "fail_rate": fail_rate,  # % of failed trials using this tool
                "differential": differential,  # + = failure-prone, - = success-prone
            }

        # Sort by differential (most failure-prone first)
        tool_analysis = dict(sorted(
            tool_analysis.items(),
            key=lambda x: -x[1]["differential"]
        ))

        results[domain] = {
            "total_passed_trials": total_passed_trials,
            "total_failed_trials": total_failed_trials,
            "tool_analysis": tool_analysis,
        }

    return results


def analyze_tool_patterns_by_trial(grouped_data: dict) -> dict:
    """
    Analyze which tools are consistently used across trials.

    For tasks with mixed results (some pass, some fail):
    - Which tools appear ONLY in failed trials?
    - Which tools appear ONLY in passed trials?
    """
    patterns = {}

    for domain, tasks in grouped_data.items():
        tools_only_in_pass = defaultdict(int)
        tools_only_in_fail = defaultdict(int)
        tools_in_both = defaultdict(int)
        mixed_tasks = 0

        for task_id, trials in tasks.items():
            pass_trials = [t for t in trials if t["reward_info"]["reward"] > 0]
            fail_trials = [t for t in trials if t["reward_info"]["reward"] == 0]

            # Only analyze tasks with mixed results
            if pass_trials and fail_trials:
                mixed_tasks += 1

                # Tools used in each outcome
                pass_tools = set()
                for t in pass_trials:
                    pass_tools.update(tc["name"] for tc in extract_tool_calls(t))

                fail_tools = set()
                for t in fail_trials:
                    fail_tools.update(tc["name"] for tc in extract_tool_calls(t))

                # Categorize
                for tool in pass_tools - fail_tools:
                    tools_only_in_pass[tool] += 1

                for tool in fail_tools - pass_tools:
                    tools_only_in_fail[tool] += 1

                for tool in pass_tools & fail_tools:
                    tools_in_both[tool] += 1

        patterns[domain] = {
            "mixed_result_tasks": mixed_tasks,
            "tools_only_in_pass": dict(sorted(tools_only_in_pass.items(), key=lambda x: -x[1])),
            "tools_only_in_fail": dict(sorted(tools_only_in_fail.items(), key=lambda x: -x[1])),
            "tools_in_both": dict(sorted(tools_in_both.items(), key=lambda x: -x[1])),
        }

    return patterns


def generate_charts(
    outcome_breakdown: dict,
    trial_consistency: dict,
    cross_trial_tools: dict,
    tool_patterns: dict,
    output_dir: Path,
    theme: str = "light",
):
    """Generate matplotlib visualizations with custom styling."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Apply custom style from Tailwind theme
    apply_style(theme)
    colors = COLORS_LIGHT

    # Get success/failure colors
    success_color, failure_color = get_success_failure_colors(theme)
    chart_colors = get_chart_colors(5, theme)

    # 1. OUTCOME BREAKDOWN CHART (Success vs Failure by Domain)
    fig, ax = plt.subplots(figsize=(12, 7))

    domains = list(outcome_breakdown.keys())
    successes = [outcome_breakdown[d]["success"] for d in domains]
    failures = [outcome_breakdown[d]["failure"] for d in domains]
    totals = [outcome_breakdown[d]["total"] for d in domains]

    x = np.arange(len(domains))
    width = 0.35

    bars_success = ax.bar(x - width/2, successes, width,
                          label='Success (reward=1.0)', color=success_color,
                          edgecolor=colors["primary"], linewidth=1.5)
    bars_failure = ax.bar(x + width/2, failures, width,
                          label='Failure (reward=0.0)', color=failure_color,
                          edgecolor=colors["destructive"], linewidth=1.5)

    ax.set_xlabel('Domain')
    ax.set_ylabel('Number of Episodes')
    ax.set_title('Episode Outcomes by Domain\n'
                 '(All episodes end with user_stop; outcome determined by reward)')
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in domains])
    ax.legend(loc='upper right')

    # Add value labels and percentages
    for bar, count, total in zip(bars_success, successes, totals):
        pct = count / total * 100 if total > 0 else 0
        ax.annotate(f'{count}\n({pct:.1f}%)',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color=colors["primary"], weight='bold')

    for bar, count, total in zip(bars_failure, failures, totals):
        pct = count / total * 100 if total > 0 else 0
        ax.annotate(f'{count}\n({pct:.1f}%)',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color=colors["destructive"], weight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'outcome_breakdown.png')
    plt.close()

    # 2. TRIAL CONSISTENCY CHART
    fig, axes = plt.subplots(1, len(trial_consistency), figsize=(5*len(trial_consistency), 6))
    if len(trial_consistency) == 1:
        axes = [axes]

    for ax, (domain, stats) in zip(axes, trial_consistency.items()):
        categories = ['4/4\nPass', '3/4\nPass', '2/4\nPass', '1/4\nPass', '0/4\nPass']
        counts = [
            stats["4_of_4"],
            stats["3_of_4"],
            stats["2_of_4"],
            stats["1_of_4"],
            stats["0_of_4"],
        ]

        # Gradient from success (teal) to failure (red) using theme colors
        consistency_colors = [
            colors["chart_1"],  # 4/4 - best (teal)
            colors["chart_3"],  # 3/4 - good (light teal)
            colors["chart_5"],  # 2/4 - neutral (orange)
            colors["chart_4"],  # 1/4 - poor (purple)
            colors["destructive"],  # 0/4 - worst (red)
        ]
        bars = ax.bar(categories, counts, color=consistency_colors)

        ax.set_xlabel('Trial Consistency')
        ax.set_ylabel('Number of Tasks')
        ax.set_title(f'{domain.upper()}\n({stats["total_tasks"]} tasks)')

        # Add value labels
        for bar, count in zip(bars, counts):
            if count > 0:
                ax.annotate(f'{count}',
                            xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, weight='bold')

    plt.suptitle('Trial Consistency Distribution\n'
                 '(How many trials pass per task across 4 attempts)',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'trial_consistency.png')
    plt.close()

    # 3. CROSS-TRIAL TOOL DIFFERENTIAL CHART (per domain)
    for domain, data in cross_trial_tools.items():
        fig, ax = plt.subplots(figsize=(14, 10))

        tool_analysis = data["tool_analysis"]
        tools = list(tool_analysis.keys())[:15]  # Top 15
        differentials = [tool_analysis[t]["differential"] * 100 for t in tools]

        # Use theme colors: red for failure-prone, orange for neutral, teal for success-prone
        diff_colors = [
            colors["destructive"] if d > 5 else colors["chart_5"] if d > 0 else colors["chart_1"]
            for d in differentials
        ]
        bars = ax.barh(tools, differentials, color=diff_colors)

        ax.axvline(x=0, color=colors["border"], linestyle='-', linewidth=1)
        ax.set_xlabel('Differential (%): Positive = More in Failed Trials, Negative = More in Passed Trials')
        ax.set_ylabel('Tool Name')
        ax.set_title(f'Cross-Trial Tool Differential - {domain.upper()}\n'
                     f'(Passed: {data["total_passed_trials"]} trials, Failed: {data["total_failed_trials"]} trials)')

        # Add value labels - place at the right edge of each bar
        for bar, diff, tool in zip(bars, differentials, tools):
            stats = tool_analysis[tool]
            label = f'{diff:+.1f}% (pass:{stats["in_passed_trials"]}, fail:{stats["in_failed_trials"]})'
            # Place label just past the right edge of the bar
            # For positive bars: right edge is at bar.get_width()
            # For negative bars: right edge is at 0
            xpos = max(bar.get_width(), 0) + 0.5
            ax.annotate(label,
                        xy=(xpos, bar.get_y() + bar.get_height()/2),
                        ha='left', va='center', fontsize=8, color=colors["muted_foreground"])

        plt.tight_layout()
        plt.savefig(output_dir / f'tool_differential_{domain}.png')
        plt.close()

    # 4. TOOLS ONLY IN PASS/FAIL CHART (for mixed-result tasks)
    for domain, patterns in tool_patterns.items():
        if patterns["mixed_result_tasks"] == 0:
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8))

        # Tools only in passed trials
        pass_tools = list(patterns["tools_only_in_pass"].items())[:10]
        if pass_tools:
            tools, counts = zip(*pass_tools)
            ax1.barh(tools, counts, color=success_color)
            ax1.set_xlabel('Occurrences')
            ax1.set_title(f'Tools ONLY in Passed Trials\n(absent in failed trials of same task)')
            for i, count in enumerate(counts):
                ax1.annotate(f'{count}', xy=(count + 0.1, i), va='center', fontsize=9,
                            color=colors["muted_foreground"])
        else:
            ax1.text(0.5, 0.5, 'No tools found', ha='center', va='center', transform=ax1.transAxes,
                    color=colors["muted_foreground"])
            ax1.set_title('Tools ONLY in Passed Trials')

        # Tools only in failed trials
        fail_tools = list(patterns["tools_only_in_fail"].items())[:10]
        if fail_tools:
            tools, counts = zip(*fail_tools)
            ax2.barh(tools, counts, color=failure_color)
            ax2.set_xlabel('Occurrences')
            ax2.set_title(f'Tools ONLY in Failed Trials\n(absent in passed trials of same task)')
            for i, count in enumerate(counts):
                ax2.annotate(f'{count}', xy=(count + 0.1, i), va='center', fontsize=9,
                            color=colors["muted_foreground"])
        else:
            ax2.text(0.5, 0.5, 'No tools found', ha='center', va='center', transform=ax2.transAxes,
                    color=colors["muted_foreground"])
            ax2.set_title('Tools ONLY in Failed Trials')

        plt.suptitle(f'{domain.upper()} - Tool Patterns in Mixed-Result Tasks\n'
                     f'({patterns["mixed_result_tasks"]} tasks with both pass and fail trials)',
                     fontsize=13, y=1.02)
        plt.tight_layout()
        plt.savefig(output_dir / f'tool_patterns_{domain}.png')
        plt.close()

    print(f"Charts saved to: {output_dir}")


def print_summary(
    outcome_breakdown: dict,
    trial_consistency: dict,
    cross_trial_tools: dict,
    tool_patterns: dict,
):
    """Print formatted summary to console."""

    print()
    print("=" * 70)
    print("              Cross-Trial Analysis Report")
    print("=" * 70)
    print()

    # Outcome breakdown
    print("OUTCOME BREAKDOWN (Success vs Failure)")
    print("-" * 50)
    print("Note: All episodes end with 'user_stop' (user simulator ends conversation)")
    print("Success/failure determined by reward (1.0 = success, 0.0 = failure)")
    print()
    print(f"{'Domain':<15} {'Total':>8} {'Success':>10} {'Failure':>10} {'Pass Rate':>10}")
    print("-" * 55)

    overall_total = 0
    overall_success = 0

    for domain, stats in outcome_breakdown.items():
        total = stats["total"]
        success = stats["success"]
        failure = stats["failure"]
        pass_rate = success / total * 100 if total > 0 else 0

        overall_total += total
        overall_success += success

        print(f"{domain:<15} {total:>8} {success:>10} {failure:>10} {pass_rate:>9.1f}%")

    print("-" * 55)
    overall_rate = overall_success / overall_total * 100 if overall_total > 0 else 0
    print(f"{'Overall':<15} {overall_total:>8} {overall_success:>10} {overall_total - overall_success:>10} {overall_rate:>9.1f}%")
    print()

    # Trial consistency
    print("TRIAL CONSISTENCY (outcomes across 4 trials per task)")
    print("-" * 60)

    for domain, stats in trial_consistency.items():
        print(f"\n{domain.upper()} ({stats['total_tasks']} tasks):")
        for key, label in [
            ("4_of_4", "4/4 pass (always succeed)"),
            ("3_of_4", "3/4 pass (usually succeed)"),
            ("2_of_4", "2/4 pass (50/50)"),
            ("1_of_4", "1/4 pass (usually fail)"),
            ("0_of_4", "0/4 pass (always fail)"),
        ]:
            count = stats[key]
            pct = count / stats["total_tasks"] * 100 if stats["total_tasks"] > 0 else 0
            bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
            print(f"  {label:<30} {count:>4} ({pct:>5.1f}%) [{bar}]")

    print()

    # Cross-trial tools
    print("CROSS-TRIAL TOOL DIFFERENTIAL")
    print("-" * 60)
    print("Differential: + = appears more in failed trials, - = appears more in passed trials")
    print()

    for domain, data in cross_trial_tools.items():
        print(f"{domain.upper()} (passed: {data['total_passed_trials']}, failed: {data['total_failed_trials']} trials):")

        # Top 5 failure-prone tools
        tool_list = list(data["tool_analysis"].items())[:5]
        print("  Top failure-prone tools:")
        for tool, stats in tool_list:
            diff = stats["differential"] * 100
            indicator = "" if diff > 5 else "" if diff > 0 else ""
            print(f"    {indicator} {tool:<30} {diff:>+6.1f}% "
                  f"(pass:{stats['in_passed_trials']:>3}, fail:{stats['in_failed_trials']:>3})")

        # Top success-prone tools (bottom of sorted list)
        tool_list_success = list(data["tool_analysis"].items())[-5:]
        tool_list_success.reverse()
        print("  Top success-prone tools:")
        for tool, stats in tool_list_success:
            diff = stats["differential"] * 100
            indicator = "" if diff < -5 else "" if diff < 0 else ""
            print(f"    {indicator} {tool:<30} {diff:>+6.1f}% "
                  f"(pass:{stats['in_passed_trials']:>3}, fail:{stats['in_failed_trials']:>3})")
        print()

    # Tool patterns
    print("TOOL PATTERNS IN MIXED-RESULT TASKS")
    print("-" * 60)
    print("(Tasks where some trials pass and some fail)")
    print()

    for domain, patterns in tool_patterns.items():
        if patterns["mixed_result_tasks"] == 0:
            print(f"{domain.upper()}: No mixed-result tasks")
            continue

        print(f"{domain.upper()} ({patterns['mixed_result_tasks']} mixed-result tasks):")

        pass_only = list(patterns["tools_only_in_pass"].items())[:3]
        if pass_only:
            print("  Tools ONLY in passed trials (potential success factors):")
            for tool, count in pass_only:
                print(f"    {tool:<30} appeared in {count} tasks")

        fail_only = list(patterns["tools_only_in_fail"].items())[:3]
        if fail_only:
            print("  Tools ONLY in failed trials (potential failure causes):")
            for tool, count in fail_only:
                print(f"    {tool:<30} appeared in {count} tasks")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Cross-trial analysis of tau2-bench simulation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze airline simulations
  python analyze_trials.py ../data/simulations/sonnet45_airline.json

  # Analyze all domains with charts
  python analyze_trials.py ../data/simulations/sonnet45_*.json -o ../reports/

  # Export to JSON
  python analyze_trials.py ../data/simulations/ --json analysis.json
        """
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Simulation JSON files or directories")
    parser.add_argument("--output", "-o", type=Path, help="Output directory for charts")
    parser.add_argument("--no-charts", action="store_true", help="Skip chart generation")
    parser.add_argument("--json", type=Path, help="Export analysis to JSON file")

    args = parser.parse_args()

    # Load data
    print("Loading simulation files...")
    data_list = load_simulation_files(args.paths)

    if not data_list:
        print("No simulation files found!")
        return 1

    print(f"Loaded {len(data_list)} simulation file(s)")

    # Group by task
    grouped_data = group_by_task(data_list)

    # Run analyses
    outcome_breakdown = analyze_outcome_breakdown(data_list)
    trial_consistency = analyze_trial_consistency(grouped_data)
    cross_trial_tools = analyze_cross_trial_tools(grouped_data)
    tool_patterns = analyze_tool_patterns_by_trial(grouped_data)

    # Print summary
    print_summary(outcome_breakdown, trial_consistency, cross_trial_tools, tool_patterns)

    # Generate charts
    if not args.no_charts and args.output:
        generate_charts(
            outcome_breakdown,
            trial_consistency,
            cross_trial_tools,
            tool_patterns,
            args.output,
        )

    # Export JSON
    if args.json:
        # Remove large arrays for JSON export
        report = {
            "timestamp": datetime.now().isoformat(),
            "outcome_breakdown": {
                domain: {k: v for k, v in stats.items()
                        if k not in ("success_episodes", "failure_episodes")}
                for domain, stats in outcome_breakdown.items()
            },
            "trial_consistency": {
                domain: {k: v for k, v in stats.items() if k != "task_details"}
                for domain, stats in trial_consistency.items()
            },
            "cross_trial_tools": cross_trial_tools,
            "tool_patterns": tool_patterns,
        }
        args.json.write_text(json.dumps(report, indent=2))
        print(f"\nAnalysis exported to: {args.json}")

    return 0


if __name__ == "__main__":
    exit(main())
