export function mountStateComparison(dashboard) {
  const section = document.createElement('section');
  section.className = 'state-comparison';
  section.hidden = true;
  section.setAttribute('aria-label', 'Recorded and predicted next state');
  section.innerHTML = `
    <div class="state-comparison-heading">
      <div><h2>Next state <span class="state-comparison-step"></span></h2>
      <p>Recorded state + executed action → predicted next state</p></div>
      <div class="state-comparison-summary"></div>
    </div>
    <div class="state-comparison-table-wrap"><table>
      <thead><tr><th scope="col">Field</th><th scope="col">Dataset</th><th scope="col">Prediction</th><th scope="col">Result</th></tr></thead>
      <tbody></tbody>
    </table></div>
    <p class="state-comparison-empty" hidden>Step once to compare the next recorded state with the prediction.</p>`;
  dashboard.after(section);
  const step = section.querySelector('.state-comparison-step');
  const summary = section.querySelector('.state-comparison-summary');
  const body = section.querySelector('tbody');
  const empty = section.querySelector('.state-comparison-empty');
  const table = section.querySelector('.state-comparison-table-wrap');

  function format(value) {
    if (typeof value === 'boolean') return value ? 'Yes' : 'No';
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(6)));
  }

  return snapshot => {
    const comparison = snapshot?.state_comparison;
    section.hidden = !comparison;
    document.body.classList.toggle('has-state-comparison', Boolean(comparison));
    if (!comparison) return;
    step.textContent = comparison.step == null ? '' : `· recorded step ${comparison.step}`;
    const rows = comparison.rows || [];
    empty.hidden = rows.length > 0;
    table.hidden = rows.length === 0;
    if (!rows.length) {
      summary.textContent = 'Prediction pending';
      body.replaceChildren();
      return;
    }
    summary.textContent = `Action ${comparison.action} · ${comparison.state_exact == null ? 'State unscored' : comparison.state_exact ? 'All 117 state fields match' : 'State fields differ'}`;
    body.replaceChildren(...rows.map(row => {
      const tr = document.createElement('tr');
      const result = row.match ? 'Match' : typeof row.delta === 'number'
        ? `${row.delta > 0 ? '+' : ''}${format(row.delta)}` : 'Mismatch';
      for (const value of [row.field, format(row.recorded), format(row.predicted), result]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        tr.append(cell);
      }
      tr.lastElementChild.className = row.match ? 'state-match' : 'state-mismatch';
      return tr;
    }));
  };
}
