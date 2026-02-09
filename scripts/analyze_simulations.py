#!/usr/bin/env python3
"""
Simulation Analysis Module

Analyzes tau2-bench simulation results from JSON files:
- Pass rate computation and baseline comparison
- Failure analysis by termination reason and reward breakdown
- Detailed tool analysis (sequences, patterns, arguments)
- Matplotlib visualizations
"""

import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Optional
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Import custom chart styling
from chart_style import (
    apply_style,
    get_chart_colors,
    get_success_failure_colors,
    get_gradient_colors,
    COLORS_LIGHT,
    add_value_labels,
)

# Official baselines (from compare_baseline.py)
OFFICIAL_BASELINES = {
    "claude-3-5-sonnet": {"airline": 0.489, "retail": 0.423, "telecom": 0.378, "overall": 0.456},
    "claude-sonnet-4-5": {"airline": 0.489, "retail": 0.423, "telecom": 0.378, "overall": 0.456},  # Using 3.5 as proxy
    "gpt-4o": {"airline": 0.456, "retail": 0.389, "telecom": 0.345, "overall": 0.423},
    "gpt-4o-mini": {"airline": 0.324, "retail": 0.267, "telecom": 0.234, "overall": 0.296},
}

MODEL_ALIASES = {
    "claude-sonnet-4-5-20250929": "claude-sonnet-4-5",
    "claude-3-5-sonnet-20241022": "claude-3-5-sonnet",
}


def normalize_model_name(model: str) -> str:
    """Normalize model name to match baseline keys."""
    for alias, canonical in MODEL_ALIASES.items():
        if alias in model:
            return canonical
    for baseline_model in OFFICIAL_BASELINES:
        if baseline_model.lower() in model.lower():
            return baseline_model
    return model


def load_simulation_file(path: Path) -> dict:
    """Load and parse a simulation JSON file."""
    data = json.loads(path.read_text())
    return data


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
                    "requestor": tc.get("requestor", "assistant"),
                    "id": tc.get("id"),
                })
    return tool_calls


def extract_tool_results(simulation: dict) -> dict[str, bool]:
    """Extract tool call results (success/failure) from messages."""
    results = {}
    messages = simulation.get("messages", [])

    for msg in messages:
        # Tool results come in role="tool" messages
        if msg.get("role") == "tool":
            tool_call_id = msg.get("tool_call_id")
            content = msg.get("content", "")
            # Check for error indicators
            is_error = (
                "error" in content.lower() or
                "failed" in content.lower() or
                "invalid" in content.lower() or
                msg.get("is_error", False)
            )
            if tool_call_id:
                results[tool_call_id] = not is_error

    return results


def analyze_pass_rates(data_list: list[dict]) -> dict:
    """Compute pass rates from simulation data."""
    results_by_domain = defaultdict(lambda: {"total": 0, "passed": 0, "episodes": []})

    model_name = None

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]
        model = data["info"]["agent_info"]["llm"]
        if model_name is None:
            model_name = model

        for sim in data["simulations"]:
            reward = sim["reward_info"]["reward"]
            success = reward > 0

            results_by_domain[domain]["total"] += 1
            if success:
                results_by_domain[domain]["passed"] += 1

            results_by_domain[domain]["episodes"].append({
                "task_id": sim["task_id"],
                "success": success,
                "reward": reward,
                "termination_reason": sim["termination_reason"],
                "duration": sim["duration"],
                "agent_cost": sim["agent_cost"],
            })

    # Compute pass rates
    analysis = {
        "model": model_name,
        "normalized_model": normalize_model_name(model_name) if model_name else None,
        "domains": {},
        "overall": {"total": 0, "passed": 0},
    }

    for domain, stats in results_by_domain.items():
        pass_rate = stats["passed"] / stats["total"] if stats["total"] > 0 else 0
        analysis["domains"][domain] = {
            "total": stats["total"],
            "passed": stats["passed"],
            "pass_rate": pass_rate,
        }
        analysis["overall"]["total"] += stats["total"]
        analysis["overall"]["passed"] += stats["passed"]

    analysis["overall"]["pass_rate"] = (
        analysis["overall"]["passed"] / analysis["overall"]["total"]
        if analysis["overall"]["total"] > 0 else 0
    )

    # Add baseline comparison
    normalized = analysis["normalized_model"]
    if normalized in OFFICIAL_BASELINES:
        baselines = OFFICIAL_BASELINES[normalized]
        for domain in analysis["domains"]:
            if domain in baselines:
                analysis["domains"][domain]["baseline"] = baselines[domain]
                analysis["domains"][domain]["delta"] = (
                    analysis["domains"][domain]["pass_rate"] - baselines[domain]
                )
        if "overall" in baselines:
            analysis["overall"]["baseline"] = baselines["overall"]
            analysis["overall"]["delta"] = (
                analysis["overall"]["pass_rate"] - baselines["overall"]
            )

    return analysis


def analyze_failures(data_list: list[dict]) -> dict:
    """Analyze failure patterns from simulation data."""
    failures = []
    all_episodes = []

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]

        for sim in data["simulations"]:
            reward = sim["reward_info"]["reward"]
            success = reward > 0

            episode_info = {
                "task_id": sim["task_id"],
                "domain": domain,
                "success": success,
                "reward": reward,
                "termination_reason": sim["termination_reason"],
                "reward_breakdown": sim["reward_info"].get("reward_breakdown", {}),
                "turn_count": len(sim.get("messages", [])),
                "duration": sim["duration"],
            }

            all_episodes.append(episode_info)

            if not success:
                failures.append(episode_info)

    if not failures:
        return {
            "total_failures": 0,
            "failure_rate": 0,
            "termination_reasons": {},
            "reward_breakdown_failures": {},
            "failures_by_domain": {},
        }

    # Termination reason breakdown
    termination_reasons = Counter(f["termination_reason"] for f in failures)

    # Reward breakdown analysis (which criteria failed)
    reward_failures = defaultdict(int)
    for f in failures:
        breakdown = f.get("reward_breakdown", {})
        for criterion, score in breakdown.items():
            if score == 0:
                reward_failures[criterion] += 1

    # Failures by domain
    failures_by_domain = Counter(f["domain"] for f in failures)

    # Turn distribution for failures
    failure_turns = [f["turn_count"] for f in failures]

    return {
        "total_episodes": len(all_episodes),
        "total_failures": len(failures),
        "failure_rate": len(failures) / len(all_episodes) if all_episodes else 0,
        "termination_reasons": dict(termination_reasons.most_common()),
        "reward_breakdown_failures": dict(sorted(reward_failures.items(), key=lambda x: -x[1])),
        "failures_by_domain": dict(failures_by_domain),
        "avg_failure_turns": sum(failure_turns) / len(failure_turns) if failure_turns else 0,
        "failure_turn_distribution": failure_turns,
    }


def analyze_tools(data_list: list[dict]) -> dict:
    """Analyze tool usage and reliability from simulation data."""
    tool_stats = defaultdict(lambda: {
        "calls": 0,
        "in_successes": 0,
        "in_failures": 0,
        "arguments": [],
    })

    tool_sequences = {
        "success": [],
        "failure": [],
    }

    for data in data_list:
        for sim in data["simulations"]:
            success = sim["reward_info"]["reward"] > 0
            tool_calls = extract_tool_calls(sim)

            # Track sequence
            sequence = [tc["name"] for tc in tool_calls]
            if success:
                tool_sequences["success"].append(sequence)
            else:
                tool_sequences["failure"].append(sequence)

            # Track per-tool stats
            for tc in tool_calls:
                name = tc["name"]
                tool_stats[name]["calls"] += 1
                if success:
                    tool_stats[name]["in_successes"] += 1
                else:
                    tool_stats[name]["in_failures"] += 1

                # Track arguments (sample)
                if len(tool_stats[name]["arguments"]) < 10:
                    tool_stats[name]["arguments"].append(tc["arguments"])

    # Compute failure association rate
    result = {}
    for name, stats in tool_stats.items():
        total = stats["in_successes"] + stats["in_failures"]
        result[name] = {
            "total_calls": stats["calls"],
            "in_successful_episodes": stats["in_successes"],
            "in_failed_episodes": stats["in_failures"],
            "failure_association_rate": stats["in_failures"] / total if total > 0 else 0,
            "sample_arguments": stats["arguments"][:3],
        }

    # Sort by failure association rate
    result = dict(sorted(result.items(), key=lambda x: -x[1]["failure_association_rate"]))

    # Analyze common sequences
    success_seq_counts = Counter(tuple(s) for s in tool_sequences["success"])
    failure_seq_counts = Counter(tuple(s) for s in tool_sequences["failure"])

    return {
        "tool_stats": result,
        "common_success_sequences": [
            {"sequence": list(seq), "count": count}
            for seq, count in success_seq_counts.most_common(5)
        ],
        "common_failure_sequences": [
            {"sequence": list(seq), "count": count}
            for seq, count in failure_seq_counts.most_common(5)
        ],
        "total_tool_calls": sum(s["total_calls"] for s in result.values()),
    }


def analyze_tools_by_domain(data_list: list[dict]) -> dict:
    """Analyze tool usage and reliability PER DOMAIN."""
    domain_tool_stats = defaultdict(lambda: defaultdict(lambda: {
        "calls": 0,
        "in_successes": 0,
        "in_failures": 0,
    }))

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]

        for sim in data["simulations"]:
            success = sim["reward_info"]["reward"] > 0
            tool_calls = extract_tool_calls(sim)

            for tc in tool_calls:
                name = tc["name"]
                domain_tool_stats[domain][name]["calls"] += 1
                if success:
                    domain_tool_stats[domain][name]["in_successes"] += 1
                else:
                    domain_tool_stats[domain][name]["in_failures"] += 1

    # Compute per-domain results
    result = {}
    for domain, tools in domain_tool_stats.items():
        domain_result = {}
        for name, stats in tools.items():
            total = stats["in_successes"] + stats["in_failures"]
            domain_result[name] = {
                "total_calls": stats["calls"],
                "in_successful_episodes": stats["in_successes"],
                "in_failed_episodes": stats["in_failures"],
                "failure_association_rate": stats["in_failures"] / total if total > 0 else 0,
                "success_rate": stats["in_successes"] / total if total > 0 else 0,
            }
        # Sort by failure association rate
        result[domain] = dict(sorted(domain_result.items(), key=lambda x: -x[1]["failure_association_rate"]))

    return result


def analyze_tool_call_success(data_list: list[dict]) -> dict:
    """Analyze individual tool call success/failure rates by domain.

    Unlike analyze_tools_by_domain which tracks episode outcomes,
    this tracks whether each individual tool call succeeded or failed
    based on the 'error' field in tool response messages.

    Returns: {domain: {tool_name: {total, success, failure, success_rate, sample_errors}}}
    """
    domain_stats = defaultdict(lambda: defaultdict(lambda: {
        "total": 0,
        "success": 0,
        "failure": 0,
        "errors": [],
    }))

    for data in data_list:
        domain = data["info"]["environment_info"]["domain_name"]

        for sim in data["simulations"]:
            messages = sim.get("messages", [])
            pending_calls = {}  # {tool_call_id: tool_name}

            for msg in messages:
                # Collect tool calls from assistant messages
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
                        stats = domain_stats[domain][tool_name]
                        stats["total"] += 1

                        if is_error:
                            stats["failure"] += 1
                            # Store sample errors (up to 5)
                            if len(stats["errors"]) < 5:
                                content = msg.get("content", "")
                                if content:
                                    stats["errors"].append(content[:200])
                        else:
                            stats["success"] += 1

    # Calculate success rates and format output
    result = {}
    for domain, tools in domain_stats.items():
        domain_result = {}
        for name, stats in tools.items():
            total = stats["total"]
            success_rate = stats["success"] / total if total > 0 else 0
            domain_result[name] = {
                "total": total,
                "success": stats["success"],
                "failure": stats["failure"],
                "success_rate": success_rate,
                "sample_errors": stats["errors"],
            }
        # Sort by success rate (lowest first to highlight problematic tools)
        result[domain] = dict(sorted(domain_result.items(), key=lambda x: x[1]["success_rate"]))

    return result


def generate_charts(
    pass_analysis: dict,
    failure_analysis: dict,
    tool_analysis: dict,
    output_dir: Path,
    tools_by_domain: dict = None,
    tool_call_success: dict = None,
    theme: str = "light",
):
    """Generate matplotlib visualizations with custom Tailwind-based styling."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Apply custom style from chart_style module
    apply_style(theme)
    colors = COLORS_LIGHT
    chart_colors = get_chart_colors(5, theme)
    success_color, failure_color = get_success_failure_colors(theme)

    # 1. Pass rates by domain chart - UPDATED with Tailwind colors
    fig, ax = plt.subplots(figsize=(12, 7))

    domains = list(pass_analysis["domains"].keys())
    your_rates = [pass_analysis["domains"][d]["pass_rate"] * 100 for d in domains]
    baselines = [pass_analysis["domains"][d].get("baseline", 0) * 100 for d in domains]

    x = np.arange(len(domains))
    width = 0.35

    # Primary teal for your model, chart_2 (blue-teal) for baseline
    bars1 = ax.bar(x - width/2, your_rates, width,
                   label=f'Sonnet 4.5 (Your Run)', color=colors["primary"], edgecolor=colors["chart_2"], linewidth=1.5)
    bars2 = ax.bar(x + width/2, baselines, width,
                   label='Claude 3.5 Sonnet (Official Baseline)', color=colors["chart_2"], edgecolor=colors["chart_1"], linewidth=1.5)

    ax.set_xlabel('Domain', fontsize=12)
    ax.set_ylabel('Pass@1 (%)', fontsize=12)
    ax.set_title(f'Tau2-Bench Pass@1 Comparison by Domain\n'
                 f'Your Model: {pass_analysis["model"]}\n'
                 f'Baseline: Claude 3.5 Sonnet (from artificialanalysis.ai)',
                 fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in domains], fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(0, 100)

    # Add value labels on bars
    for bar, rate in zip(bars1, your_rates):
        ax.annotate(f'{rate:.1f}%',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, weight='bold', color=colors["foreground"])

    for bar, rate in zip(bars2, baselines):
        ax.annotate(f'{rate:.1f}%',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color=colors["chart_2"])

    # Add delta annotations
    for i, (yours, base) in enumerate(zip(your_rates, baselines)):
        if base > 0:
            delta = yours - base
            delta_color = success_color if delta > 0 else failure_color
            ax.annotate(f'{delta:+.1f}%',
                        xy=(x[i], max(yours, base) + 5),
                        ha='center', fontsize=11, color=delta_color, weight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'pass_rates_by_domain.png', dpi=150)
    plt.close()

    # 2. Failure breakdown chart
    fig, ax = plt.subplots(figsize=(10, 6))

    reasons = list(failure_analysis["termination_reasons"].keys())
    counts = list(failure_analysis["termination_reasons"].values())

    # Use gradient of destructive/error color
    gradient_colors = get_gradient_colors(len(reasons), "destructive", theme)
    bars = ax.barh(reasons, counts, color=gradient_colors)

    ax.set_xlabel('Count')
    ax.set_title(f'Failure Breakdown by Termination Reason\nTotal: {failure_analysis["total_failures"]} failures')

    # Add percentage labels
    total = sum(counts)
    for bar, count in zip(bars, counts):
        pct = count / total * 100 if total > 0 else 0
        ax.annotate(f'{count} ({pct:.1f}%)',
                    xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                    xytext=(5, 0), textcoords="offset points",
                    ha='left', va='center', fontsize=9, color=colors["muted_foreground"])

    plt.tight_layout()
    plt.savefig(output_dir / 'failure_breakdown.png', dpi=150)
    plt.close()

    # 3. Tool reliability chart
    fig, ax = plt.subplots(figsize=(12, 8))

    tools = list(tool_analysis["tool_stats"].keys())[:15]  # Top 15
    failure_rates = [tool_analysis["tool_stats"][t]["failure_association_rate"] * 100 for t in tools]

    # Use theme colors: error for high failure, warning for medium, success for low
    bar_colors = [failure_color if r > 50 else colors["warning"] if r > 30 else success_color for r in failure_rates]
    bars = ax.barh(tools, failure_rates, color=bar_colors)

    ax.set_xlabel('Failure Association Rate (%)')
    ax.set_title('Tool Failure Association Rates\n(How often each tool appears in failed episodes)')
    ax.set_xlim(0, 100)

    # Add call count labels
    for bar, tool in zip(bars, tools):
        calls = tool_analysis["tool_stats"][tool]["total_calls"]
        ax.annotate(f'{calls} calls',
                    xy=(bar.get_width() + 2, bar.get_y() + bar.get_height()/2),
                    ha='left', va='center', fontsize=8, color=colors["muted_foreground"])

    plt.tight_layout()
    plt.savefig(output_dir / 'tool_reliability.png', dpi=150)
    plt.close()

    # 4. Reward breakdown failures
    if failure_analysis["reward_breakdown_failures"]:
        fig, ax = plt.subplots(figsize=(8, 5))

        criteria = list(failure_analysis["reward_breakdown_failures"].keys())
        counts = list(failure_analysis["reward_breakdown_failures"].values())

        # Use gradient of chart colors (teal-based)
        gradient_colors = get_gradient_colors(len(criteria), "chart_1", theme)
        ax.bar(criteria, counts, color=gradient_colors)

        ax.set_xlabel('Evaluation Criterion')
        ax.set_ylabel('Failure Count')
        ax.set_title('Which Evaluation Criteria Failed')

        for i, (c, count) in enumerate(zip(criteria, counts)):
            ax.annotate(f'{count}',
                        xy=(i, count),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, weight='bold', color=colors["foreground"])

        plt.tight_layout()
        plt.savefig(output_dir / 'reward_breakdown_failures.png', dpi=150)
        plt.close()

    # 5. Per-domain tool reliability charts
    if tools_by_domain:
        for domain, domain_tools in tools_by_domain.items():
            fig, ax = plt.subplots(figsize=(14, 10))

            # Get top 15 tools by call count for this domain
            sorted_tools = sorted(domain_tools.items(), key=lambda x: -x[1]["total_calls"])[:15]
            tool_names = [t[0] for t in sorted_tools]
            success_counts = [t[1]["in_successful_episodes"] for t in sorted_tools]
            failure_counts = [t[1]["in_failed_episodes"] for t in sorted_tools]

            y = np.arange(len(tool_names))
            height = 0.35

            # Stacked horizontal bars: teal for success, red for failure
            bars1 = ax.barh(y, success_counts, height, label='In Successful Episodes', color=success_color)
            bars2 = ax.barh(y, failure_counts, height, left=success_counts, label='In Failed Episodes', color=failure_color)

            ax.set_xlabel('Number of Tool Calls', fontsize=11)
            ax.set_ylabel('Tool Name', fontsize=11)
            ax.set_title(f'Tool Usage by Outcome - {domain.upper()} Domain\n'
                         f'(Teal = calls in successful episodes, Red = calls in failed episodes)',
                         fontsize=12)
            ax.set_yticks(y)
            ax.set_yticklabels(tool_names, fontsize=9)
            ax.legend(loc='upper right', bbox_to_anchor=(1.0, -0.05), fontsize=10, ncol=2,
                      frameon=True, fancybox=True)

            # Add total and failure rate labels
            for i, (name, stats) in enumerate(sorted_tools):
                total = stats["total_calls"]
                fail_rate = stats["failure_association_rate"] * 100
                ax.annotate(f'{total} calls ({fail_rate:.0f}% fail)',
                            xy=(total + 2, y[i]),
                            ha='left', va='center', fontsize=8, color=colors["muted_foreground"])

            plt.tight_layout()
            plt.subplots_adjust(bottom=0.12)
            plt.savefig(output_dir / f'tool_reliability_{domain}.png', dpi=150)
            plt.close()

    # 6. Tool call success rate charts (individual call success/failure)
    if tool_call_success:
        for domain, tools in tool_call_success.items():
            if not tools:
                continue

            fig, ax = plt.subplots(figsize=(14, 10))

            # Sort by total calls (most used first), take top 15
            sorted_tools = sorted(tools.items(), key=lambda x: -x[1]["total"])[:15]
            tool_names = [t[0] for t in sorted_tools]
            success_rates = [t[1]["success_rate"] * 100 for t in sorted_tools]
            totals = [t[1]["total"] for t in sorted_tools]

            y = np.arange(len(tool_names))

            # Color-code by success rate: teal for high (>90%), orange for medium (70-90%), red for low (<70%)
            bar_colors = [
                success_color if r > 90 else colors["warning"] if r > 70 else failure_color
                for r in success_rates
            ]

            bars = ax.barh(y, success_rates, color=bar_colors)

            ax.set_xlabel('Success Rate (%)', fontsize=11)
            ax.set_ylabel('Tool Name', fontsize=11)
            ax.set_title(f'Tool Call Success Rates - {domain.upper()} Domain\n'
                         f'(Based on individual tool call error responses)',
                         fontsize=12)
            ax.set_yticks(y)
            ax.set_yticklabels(tool_names, fontsize=9)
            ax.set_xlim(0, 105)  # Slightly over 100 for label space

            # Add success/failure counts as labels
            for i, (name, stats) in enumerate(sorted_tools):
                total = stats["total"]
                success = stats["success"]
                failure = stats["failure"]
                rate = stats["success_rate"] * 100
                label = f'{success}/{total} ({rate:.1f}%)'
                if failure > 0:
                    label = f'{success}/{total} - {failure} failed'
                ax.annotate(label,
                            xy=(min(rate + 2, 100), y[i]),
                            ha='left', va='center', fontsize=8, color=colors["muted_foreground"])

            plt.tight_layout()
            plt.savefig(output_dir / f'tool_call_success_{domain}.png', dpi=150)
            plt.close()

    print(f"Charts saved to: {output_dir}")


def print_summary(
    pass_analysis: dict,
    failure_analysis: dict,
    tool_analysis: dict,
    tools_by_domain: dict = None,
    tool_call_success: dict = None,
):
    """Print formatted summary to console."""

    print()
    print("=" * 70)
    print(f"              Tau2-Bench Analysis: {pass_analysis['model']}")
    print("=" * 70)
    print()
    print("Baseline: Claude 3.5 Sonnet (from artificialanalysis.ai)")
    print()

    # Pass rates table
    print("Domain          Episodes    Passed    Pass@1    Baseline    Delta")
    print("-" * 70)

    for domain, stats in pass_analysis["domains"].items():
        baseline = stats.get("baseline", 0)
        delta = stats.get("delta", 0)
        baseline_str = f"{baseline*100:.1f}%" if baseline else "N/A"
        delta_str = f"{delta*100:+.1f}%" if baseline else "N/A"

        print(f"{domain:<15} {stats['total']:>8}    {stats['passed']:>6}    "
              f"{stats['pass_rate']*100:>5.1f}%    {baseline_str:>8}    {delta_str:>7}")

    print("-" * 70)
    overall = pass_analysis["overall"]
    baseline = overall.get("baseline", 0)
    delta = overall.get("delta", 0)
    baseline_str = f"{baseline*100:.1f}%" if baseline else "N/A"
    delta_str = f"{delta*100:+.1f}%" if baseline else "N/A"
    print(f"{'Overall':<15} {overall['total']:>8}    {overall['passed']:>6}    "
          f"{overall['pass_rate']*100:>5.1f}%    {baseline_str:>8}    {delta_str:>7}")
    print()

    # Failure breakdown
    print(f"Failure Breakdown ({failure_analysis['total_failures']} failures, "
          f"{failure_analysis['failure_rate']*100:.1f}% rate):")
    for reason, count in failure_analysis["termination_reasons"].items():
        pct = count / failure_analysis["total_failures"] * 100
        print(f"  {reason:<25} {count:>4} ({pct:>5.1f}%)")
    print()

    # Reward breakdown failures
    if failure_analysis["reward_breakdown_failures"]:
        print("Evaluation Criteria Failures:")
        for criterion, count in failure_analysis["reward_breakdown_failures"].items():
            print(f"  {criterion:<20} {count:>4} failures")
        print()

    # Tool summary (overall)
    print(f"Tool Usage - Overall ({tool_analysis['total_tool_calls']} total calls):")
    for i, (tool, stats) in enumerate(tool_analysis["tool_stats"].items()):
        if i >= 10:  # Top 10
            print(f"  ... and {len(tool_analysis['tool_stats']) - 10} more tools")
            break

        indicator = "" if stats["failure_association_rate"] < 0.3 else "" if stats["failure_association_rate"] < 0.5 else ""
        print(f"  {indicator} {tool:<30} {stats['total_calls']:>5} calls, "
              f"{stats['failure_association_rate']*100:>5.1f}% in failures")
    print()

    # Per-domain tool summary
    if tools_by_domain:
        for domain, tools in tools_by_domain.items():
            total_calls = sum(t["total_calls"] for t in tools.values())
            print(f"Tool Usage - {domain.upper()} ({total_calls} calls, {len(tools)} unique tools):")

            # Top 5 by failure association
            sorted_tools = sorted(tools.items(), key=lambda x: -x[1]["failure_association_rate"])[:5]
            for tool, stats in sorted_tools:
                indicator = "" if stats["failure_association_rate"] < 0.3 else "" if stats["failure_association_rate"] < 0.5 else ""
                print(f"  {indicator} {tool:<30} {stats['total_calls']:>5} calls, "
                      f"{stats['in_successful_episodes']:>4} success, {stats['in_failed_episodes']:>4} fail "
                      f"({stats['failure_association_rate']*100:>5.1f}%)")
            print()

    # Tool call success rates (individual call success/failure)
    if tool_call_success:
        print()
        print("=" * 80)
        print("Tool Call Success Rates (Individual Call Success/Failure)")
        print("=" * 80)
        print()

        for domain, tools in tool_call_success.items():
            total_calls = sum(t["total"] for t in tools.values())
            total_failures = sum(t["failure"] for t in tools.values())
            print(f"Domain: {domain.upper()} ({total_calls} total calls, {total_failures} failures)")
            print("-" * 80)
            print(f"{'Tool Name':<35} {'Total':>7} {'Success':>8} {'Failure':>8} {'Rate':>8}")
            print("-" * 80)

            # Sort by total calls (most used first)
            sorted_tools = sorted(tools.items(), key=lambda x: -x[1]["total"])
            for tool, stats in sorted_tools:
                rate = stats["success_rate"] * 100
                indicator = "" if rate > 90 else "" if rate > 70 else ""
                print(f"{indicator} {tool:<33} {stats['total']:>7} {stats['success']:>8} "
                      f"{stats['failure']:>8} {rate:>7.1f}%")

            # Show sample errors if any
            tools_with_errors = [(n, s) for n, s in sorted_tools if s["sample_errors"]]
            if tools_with_errors:
                print()
                print("  Sample errors:")
                for tool, stats in tools_with_errors[:3]:
                    for err in stats["sample_errors"][:2]:
                        print(f"    [{tool}] {err[:80]}...")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze tau2-bench simulation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze all sonnet45 simulations
  python analyze_simulations.py ../data/simulations/sonnet45_*.json

  # Analyze single file with charts
  python analyze_simulations.py ../data/simulations/sonnet45_airline.json -o ../reports/

  # Analyze directory
  python analyze_simulations.py ../data/simulations/ --output ../reports/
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

    # Run analysis
    pass_analysis = analyze_pass_rates(data_list)
    failure_analysis = analyze_failures(data_list)
    tool_analysis = analyze_tools(data_list)
    tools_by_domain = analyze_tools_by_domain(data_list)
    tool_call_success = analyze_tool_call_success(data_list)

    # Print summary
    print_summary(pass_analysis, failure_analysis, tool_analysis, tools_by_domain, tool_call_success)

    # Generate charts
    if not args.no_charts and args.output:
        generate_charts(pass_analysis, failure_analysis, tool_analysis, args.output, tools_by_domain, tool_call_success)

    # Export JSON
    if args.json:
        report = {
            "timestamp": datetime.now().isoformat(),
            "pass_analysis": pass_analysis,
            "failure_analysis": {
                k: v for k, v in failure_analysis.items()
                if k != "failure_turn_distribution"  # Too large
            },
            "tool_analysis": {
                "tool_stats": {
                    name: {k: v for k, v in stats.items() if k != "sample_arguments"}
                    for name, stats in tool_analysis["tool_stats"].items()
                },
                "common_success_sequences": tool_analysis["common_success_sequences"],
                "common_failure_sequences": tool_analysis["common_failure_sequences"],
                "total_tool_calls": tool_analysis["total_tool_calls"],
            },
        }
        args.json.write_text(json.dumps(report, indent=2))
        print(f"Analysis exported to: {args.json}")

    return 0


if __name__ == "__main__":
    exit(main())
