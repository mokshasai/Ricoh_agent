"""Generate an interactive HTML evaluation dashboard from eval results.

Usage:
    python -m evaluation.generate_dashboard
    (requires eval_results.json from eval_harness)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def generate_dashboard(results_path: Path | None = None, output_path: Path | None = None) -> None:
    results_path = results_path or Path("./evaluation_results/eval_results.json")
    output_path = output_path or Path("./evaluation_results/dashboard.html")

    if not results_path.exists():
        print(f"[!] Results file not found: {results_path}")
        print("    Run 'python -m evaluation.eval_harness' first.")
        sys.exit(1)

    with open(results_path) as f:
        data = json.load(f)

    summary = data["summary"]
    results = data["results"]

    # Prepare per-question data for charts
    questions = [f"Q{r['test_case']['id']}" for r in results]
    confidences = [r["answer_quality"]["confidence_score"] for r in results]
    keyword_hits = [r["retrieval"]["keyword_hit_rate"] for r in results]
    citation_counts = [r["citations"]["total_citations"] for r in results]
    times = [r["total_time_seconds"] for r in results]
    iterations = [r["answer_quality"]["iterations_used"] for r in results]
    chunks_retrieved = [r["retrieval"]["total_chunks_retrieved"] for r in results]
    verified = [r["answer_quality"]["verification_passed"] for r in results]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Evaluation Dashboard — Ricoh Agentic RAG</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0c0e14; --surface: #161923; --surface2: #1e2230;
    --border: #2a2f42; --text: #d8dce8; --dim: #6b7194;
    --blue: #5b8def; --green: #34d399; --amber: #fbbf24;
    --red: #f87171; --purple: #a78bfa;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); padding: 32px; }}
  .header {{ text-align: center; margin-bottom: 40px; }}
  .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
  .header p {{ color: var(--dim); font-size: 14px; }}

  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 16px; margin-bottom: 36px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; text-align: center; }}
  .kpi .value {{ font-size: 32px; font-weight: 700; margin-bottom: 4px; }}
  .kpi .label {{ font-size: 12px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi.good .value {{ color: var(--green); }}
  .kpi.warn .value {{ color: var(--amber); }}
  .kpi.bad .value {{ color: var(--red); }}

  .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 36px; }}
  @media (max-width: 900px) {{ .charts {{ grid-template-columns: 1fr; }} }}
  .chart-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; }}
  .chart-card h3 {{ font-size: 15px; margin-bottom: 16px; color: var(--dim); }}

  .table-section {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; }}
  .table-section h3 {{ font-size: 15px; margin-bottom: 16px; color: var(--dim); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ text-align: left; padding: 10px 12px; border-bottom: 2px solid var(--border); color: var(--dim); font-weight: 600; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  .status {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .status.pass {{ background: #34d39922; color: var(--green); }}
  .status.fail {{ background: #f8717122; color: var(--red); }}
  .status.fallback {{ background: #fbbf2422; color: var(--amber); }}
</style>
</head>
<body>
<div class="header">
  <h1>Ricoh Agentic RAG — Evaluation Dashboard</h1>
  <p>{summary['total_cases']} test cases · {summary['successful_cases']} passed · {summary['fallback_cases']} fallback · {summary['error_cases']} errors</p>
</div>

<div class="kpi-row">
  <div class="kpi {'good' if summary['avg_confidence'] >= 0.7 else 'warn' if summary['avg_confidence'] >= 0.4 else 'bad'}">
    <div class="value">{summary['avg_confidence']:.0%}</div>
    <div class="label">Avg Confidence</div>
  </div>
  <div class="kpi {'good' if summary['verification_pass_rate'] >= 0.7 else 'warn' if summary['verification_pass_rate'] >= 0.4 else 'bad'}">
    <div class="value">{summary['verification_pass_rate']:.0%}</div>
    <div class="label">Verification Pass Rate</div>
  </div>
  <div class="kpi {'good' if summary['avg_retrieval_keyword_hit'] >= 0.7 else 'warn' if summary['avg_retrieval_keyword_hit'] >= 0.4 else 'bad'}">
    <div class="value">{summary['avg_retrieval_keyword_hit']:.0%}</div>
    <div class="label">Keyword Hit Rate</div>
  </div>
  <div class="kpi {'good' if summary['avg_citation_completeness'] >= 0.7 else 'warn' if summary['avg_citation_completeness'] >= 0.4 else 'bad'}">
    <div class="value">{summary['avg_citation_completeness']:.0%}</div>
    <div class="label">Citation Completeness</div>
  </div>
  <div class="kpi {'good' if summary['avg_time_seconds'] <= 30 else 'warn' if summary['avg_time_seconds'] <= 60 else 'bad'}">
    <div class="value">{summary['avg_time_seconds']:.1f}s</div>
    <div class="label">Avg Response Time</div>
  </div>
  <div class="kpi">
    <div class="value" style="color:var(--purple)">{summary['avg_iterations']:.1f}</div>
    <div class="label">Avg Iterations</div>
  </div>
  <div class="kpi">
    <div class="value" style="color:var(--blue)">{summary['avg_chunks_retrieved']:.0f}</div>
    <div class="label">Avg Chunks Retrieved</div>
  </div>
</div>

<div class="charts">
  <div class="chart-card">
    <h3>Confidence Score by Question</h3>
    <canvas id="confChart"></canvas>
  </div>
  <div class="chart-card">
    <h3>Retrieval Keyword Hit Rate by Question</h3>
    <canvas id="hitChart"></canvas>
  </div>
  <div class="chart-card">
    <h3>Citations per Question</h3>
    <canvas id="citeChart"></canvas>
  </div>
  <div class="chart-card">
    <h3>Response Time (seconds)</h3>
    <canvas id="timeChart"></canvas>
  </div>
</div>

<div class="table-section">
  <h3>Per-Question Breakdown</h3>
  <table>
    <thead>
      <tr>
        <th>Q#</th>
        <th>Question</th>
        <th>Status</th>
        <th>Confidence</th>
        <th>Keyword Hit</th>
        <th>Citations</th>
        <th>Chunks</th>
        <th>Iterations</th>
        <th>Time</th>
      </tr>
    </thead>
    <tbody>
      {"".join(f'''
      <tr>
        <td>Q{r["test_case"]["id"]}</td>
        <td>{r["test_case"]["question"][:55]}...</td>
        <td><span class="status {"pass" if r["answer_quality"]["verification_passed"] else "fallback" if r["answer_quality"]["is_fallback"] else "fail"}">{
          "PASS" if r["answer_quality"]["verification_passed"] else "FALLBACK" if r["answer_quality"]["is_fallback"] else "FAIL"
        }</span></td>
        <td>{r["answer_quality"]["confidence_score"]:.0%}</td>
        <td>{r["retrieval"]["keyword_hit_rate"]:.0%}</td>
        <td>{r["citations"]["total_citations"]}</td>
        <td>{r["retrieval"]["total_chunks_retrieved"]}</td>
        <td>{r["answer_quality"]["iterations_used"]}</td>
        <td>{r["total_time_seconds"]:.1f}s</td>
      </tr>''' for r in results)}
    </tbody>
  </table>
</div>

<script>
const labels = {json.dumps(questions)};
const chartOpts = {{
  responsive: true,
  plugins: {{ legend: {{ display: false }} }},
  scales: {{
    y: {{ grid: {{ color: '#2a2f42' }}, ticks: {{ color: '#6b7194' }} }},
    x: {{ grid: {{ color: '#2a2f42' }}, ticks: {{ color: '#6b7194' }} }}
  }}
}};

new Chart(document.getElementById('confChart'), {{
  type: 'bar',
  data: {{
    labels,
    datasets: [{{ data: {json.dumps(confidences)}, backgroundColor: {json.dumps(confidences)}.map(v => v >= 0.7 ? '#34d399' : v >= 0.4 ? '#fbbf24' : '#f87171') }}]
  }},
  options: {{ ...chartOpts, scales: {{ ...chartOpts.scales, y: {{ ...chartOpts.scales.y, max: 1 }} }} }}
}});

new Chart(document.getElementById('hitChart'), {{
  type: 'bar',
  data: {{
    labels,
    datasets: [{{ data: {json.dumps(keyword_hits)}, backgroundColor: '#5b8def' }}]
  }},
  options: {{ ...chartOpts, scales: {{ ...chartOpts.scales, y: {{ ...chartOpts.scales.y, max: 1 }} }} }}
}});

new Chart(document.getElementById('citeChart'), {{
  type: 'bar',
  data: {{
    labels,
    datasets: [{{ data: {json.dumps(citation_counts)}, backgroundColor: '#a78bfa' }}]
  }},
  options: chartOpts
}});

new Chart(document.getElementById('timeChart'), {{
  type: 'bar',
  data: {{
    labels,
    datasets: [{{ data: {json.dumps(times)}, backgroundColor: {json.dumps(times)}.map(v => v <= 30 ? '#34d399' : v <= 60 ? '#fbbf24' : '#f87171') }}]
  }},
  options: chartOpts
}});
</script>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[✓] Dashboard saved to {output_path}")


if __name__ == "__main__":
    generate_dashboard()
