use crate::evaluation::ArenaReport;
use std::fmt::Write;

/// Render a self-contained, zero-CDN standalone HTML report for a Verifier Arena
/// summary (with dark/light auto-theme CSS and inline SVG comparison charts).
pub fn render_arena_html(title: &str, report: &ArenaReport) -> String {
    let mut html = String::with_capacity(8192);
    let safe_title = escape_html(title);

    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title} — KAHOLA Verifier Arena Report</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #64748b;
    --border: #e2e8f0; --accent: #2563eb; --good: #16a34a; --warn: #d97706;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0b1120; --card: #111827; --fg: #f1f5f9; --muted: #94a3b8;
      --border: #1e293b; --accent: #60a5fa; --good: #4ade80; --warn: #fbbf24;
    }}
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 2rem; line-height: 1.5; }}
  .wrap {{ max-width: 1040px; margin: 0 auto; }}
  h1 {{ margin: 0 0 0.25rem; font-size: 1.75rem; }}
  .sub {{ color: var(--muted); margin: 0 0 1.5rem; font-size: 0.95rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.1rem; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.4rem; font-weight: 700; margin-top: 0.2rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 0.65rem 0.75rem; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
  th {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }}
  .chart {{ margin-top: 1.5rem; }}
  footer {{ color: var(--muted); font-size: 0.8rem; margin-top: 2rem; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{safe_title}</h1>
  <p class="sub">KAHOLA Verifier Arena Report &middot; {num_p} problems &middot; {num_t} cached trajectories &middot; Disagreement rate {disagree:.1}%</p>

  <div class="grid">
    <div class="card"><div class="kpi-label">Baseline Pass@1</div><div class="kpi-val">{p1:.1}%</div></div>
    <div class="card"><div class="kpi-label">Majority@N</div><div class="kpi-val">{maj:.1}%</div></div>
    <div class="card"><div class="kpi-label">Oracle Pass@N</div><div class="kpi-val">{oracle:.1}%</div></div>
    <div class="card"><div class="kpi-label">Thinking Tokens</div><div class="kpi-val">{think_tok}</div></div>
    <div class="card"><div class="kpi-label">Output Tokens</div><div class="kpi-val">{out_tok}</div></div>
  </div>

  <div class="card">
    <h2 style="margin:0 0 0.75rem;font-size:1.1rem;">Verifier Leaderboard</h2>
    <table>
      <thead>
        <tr>
          <th>Verifier</th><th>BoN</th><th>WMaj</th><th>Acc</th><th>Prec</th><th>Rec</th><th>F1</th><th>ECE</th><th>Brier</th><th>Ver. Tok</th><th>Tool Calls</th>
        </tr>
      </thead>
      <tbody>
"#,
        num_p = report.num_problems,
        num_t = report.num_trajectories,
        disagree = report.disagreement_rate * 100.0,
        p1 = report.baseline_pass_at_1 * 100.0,
        maj = report.majority_vote_accuracy * 100.0,
        oracle = report.oracle_pass_at_n * 100.0,
        think_tok = report.total_thinking_tokens,
        out_tok = report.total_output_tokens,
    );

    for row in &report.rows {
        let m = &row.metrics;
        let _ = writeln!(
            html,
            "        <tr><td>{}</td><td>{:.1}%</td><td>{:.1}%</td><td>{:.1}%</td><td>{:.1}%</td><td>{:.1}%</td><td>{:.3}</td><td>{:.3}</td><td>{:.3}</td><td>{}</td><td>{}</td></tr>",
            escape_html(&row.verifier_id),
            row.best_of_n_accuracy * 100.0,
            row.weighted_majority_accuracy * 100.0,
            m.accuracy * 100.0,
            m.precision * 100.0,
            m.recall * 100.0,
            m.f1,
            m.ece,
            m.brier,
            m.verifier_tokens,
            m.verifier_tool_calls,
        );
    }

    html.push_str("      </tbody>\n    </table>\n  </div>\n");

    // Inline SVG bar chart for Best-of-N Accuracy vs Verifier Accuracy vs Calibration (1 - ECE)
    let bar_h = 26;
    let group_h = 56;
    let svg_h = (report.rows.len() * group_h + 44).max(100);
    let _ = write!(
        html,
        r#"  <div class="card chart">
    <h2 style="margin:0 0 0.75rem;font-size:1.1rem;">Best-of-N Accuracy vs. Verifier Accuracy</h2>
    <svg viewBox="0 0 760 {svg_h}" width="100%" role="img" aria-label="Verifier comparison chart">
      <text x="170" y="18" font-size="11" fill="currentColor" opacity="0.7">BoN Accuracy (blue) &middot; Verifier Accuracy (green)</text>
"#
    );

    for (i, row) in report.rows.iter().enumerate() {
        let y = 32 + i * group_h;
        let bon_w = (row.best_of_n_accuracy.clamp(0.0, 1.0) * 500.0).round() as usize;
        let acc_w = (row.metrics.accuracy.clamp(0.0, 1.0) * 500.0).round() as usize;
        let label = escape_html(&row.verifier_id);
        let _ = write!(
            html,
            r#"      <text x="0" y="{ty}" font-size="12" fill="currentColor">{label}</text>
      <rect x="170" y="{y1}" width="{bon_w}" height="{bh}" rx="3" fill="var(--accent)" />
      <text x="{bx}" y="{bty}" font-size="11" fill="currentColor">{bp:.1}%</text>
      <rect x="170" y="{y2}" width="{acc_w}" height="{bh2}" rx="3" fill="var(--good)" />
      <text x="{ax}" y="{aty}" font-size="11" fill="currentColor">{ap:.1}%</text>
"#,
            ty = y + 22,
            y1 = y + 2,
            bh = bar_h / 2 + 3,
            bx = 176 + bon_w,
            bty = y + 14,
            bp = row.best_of_n_accuracy * 100.0,
            y2 = y + 20,
            bh2 = bar_h / 2 + 3,
            ax = 176 + acc_w,
            aty = y + 32,
            ap = row.metrics.accuracy * 100.0,
        );
    }

    html.push_str(
        r#"    </svg>
  </div>
  <footer>Generated by KAHOLA (YARA Research) &middot; Zero external dependencies</footer>
</div>
</body>
</html>
"#,
    );
    html
}

fn escape_html(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
