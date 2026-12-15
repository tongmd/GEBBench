(() => {
  const widget = document.querySelector('#leaderboard .lb-widget');
  const results = element('div', 'Loading results…', 'lb-results');
  results.setAttribute('role', 'status');
  widget.replaceChildren(results);

  function element(tag, text, className) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  const labels = {
    rank: 'Rank',
    model: 'Model',
    average: 'Primary Avg %',
    story: 'Scene → Story %',
    sceneMath: 'Scene → Math %',
    storyMath: 'Story → Math %',
    paired: 'Paired Scene ID %',
    gap: 'Mapping Gap (pp)'
  };

  const views = [
    {
      name: 'Primary Matching',
      columns: ['rank', 'model', 'average', 'story', 'sceneMath', 'storyMath', 'paired'],
      bar: 'average',
      description: 'Ranked by the equally weighted average of eight primary matching tasks.'
    },
    {
      name: 'Recognition vs. Mapping',
      columns: ['rank', 'model', 'paired', 'story', 'gap', 'average'],
      bar: 'paired',
      description: 'Mapping gap = Scene → Story − Paired Scene ID, in percentage points.'
    }
  ];

  function ranking(rows) {
    // Keep the full ranking and source order for ties across both views and filters.
    return [...rows].sort((a, b) => b[1] - a[1]).map(([model, average, story, sceneMath, storyMath, paired], i) => ({
      rank: i + 1, model, average, story, sceneMath, storyMath, paired,
      gap: Number((story - paired).toFixed(1))
    }));
  }

  function addSummary(rows) {
    const stats = element('ul', '', 'lb-stats');
    stats.setAttribute('aria-label', 'Benchmark summary');
    stats.innerHTML = `
      <li><strong>${rows.length} <span>Models</span></strong>Ranked across 8 primary matching tasks</li>
      <li><strong>25 × 4</strong>Structural motifs across 4 voices</li>
      <li><strong>1,156 <span>Items</span></strong>946 main + 210 adversarial (EN &amp; ZH)</li>`;
    const top = element('li', 'Top primary average (' + rows[0].model + ')');
    top.prepend(element('strong', rows[0].average + '%'));
    stats.append(top);
    widget.prepend(stats);
  }

  function buildTable(view, rows, panel, filter) {
    const { columns } = view;
    const table = document.createElement('table');
    table.setAttribute('aria-label', view.name);
    const header = table.createTHead().insertRow();
    // Keep the whole focused sort control beside the sticky model column.
    header.addEventListener('focusin', event => {
      if (event.target.matches(':focus-visible')) {
        event.target.closest('th').scrollIntoView({ block: 'nearest', inline: 'nearest' });
      }
    });
    const body = table.createTBody();
    const count = element('span', '', 'lb-count');
    count.setAttribute('role', 'status');
    const note = element('div', '', 'lb-note');
    note.append(element('span', view.description), count, element('span', 'Scroll for more columns →', 'lb-scroll-hint'));
    const scroll = element('div', '', 'lb-scroll');
    scroll.tabIndex = 0;
    scroll.setAttribute('role', 'region');
    scroll.setAttribute('aria-label', view.name + ' results');
    scroll.append(table);
    panel.append(note, scroll);

    const maxima = columns.slice(2).map(key => Math.max(...rows.map(row => row[key])));
    const records = rows.map(row => {
      const tr = document.createElement('tr');
      columns.forEach((key, i) => {
        const value = row[key];
        const cell = element(key === 'model' ? 'th' : 'td', value);
        if (i >= 2 && Number(value) === maxima[i - 2]) cell.className = 'lb-max';
        if (key === 'model') {
          cell.scope = 'row';
        } else if (key === 'rank') {
          const rank = element('span', value, 'lb-rank');
          rank.dataset.rank = value;
          cell.replaceChildren(rank);
        } else if (key === view.bar) {
          const bar = element('span', '', 'lb-bar');
          bar.setAttribute('aria-hidden', 'true');
          bar.style.setProperty('--score', value + '%');
          cell.prepend(bar);
        } else if (key === 'gap') {
          const tone = value < -20 ? 'negative' : 'neutral';
          const signed = (value >= 0 ? '+' : '') + value.toFixed(1);
          cell.replaceChildren(element('span', signed, 'lb-change ' + tone));
        }
        tr.append(cell);
      });
      return { row, tr };
    });

    function update() {
      const query = filter.value.trim().toLowerCase();
      const matches = records.filter(({ row }) => row.model.toLowerCase().includes(query));
      body.replaceChildren(...matches.map(record => record.tr));
      count.textContent = (query ? matches.length + ' of ' : '') + rows.length + ' models';
      if (!matches.length) {
        const cell = body.insertRow().insertCell();
        cell.colSpan = columns.length;
        cell.className = 'lb-empty';
        cell.append(element('span', 'No matching models. Try another name.'));
      }
    }

    function sort(key, cell) {
      const previous = cell.getAttribute('aria-sort');
      const ascending = previous ? previous === 'descending' : key === 'rank' || key === 'model';
      for (const th of header.cells) th.removeAttribute('aria-sort');
      cell.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
      records.sort(({row: a}, {row: b}) => {
        const comparison = key === 'model'
          ? a.model.localeCompare(b.model, 'en', {numeric: true})
          : a[key] - b[key];
        return (ascending ? comparison : -comparison) || a.rank - b.rank;
      });
      update();
    }

    columns.forEach(key => {
      const cell = document.createElement('th');
      cell.scope = 'col';
      if (key === 'model') cell.className = 'lb-model';
      if (key === 'average') cell.setAttribute('aria-sort', 'descending');
      const button = document.createElement('button');
      button.type = 'button';
      const indicator = element('span', '', 'lb-sort');
      indicator.setAttribute('aria-hidden', 'true');
      button.append(element('span', labels[key]), indicator);
      button.addEventListener('click', () => sort(key, cell));
      cell.append(button);
      header.append(cell);
    });
    return update;
  }

  function initialize(data) {
    const rows = ranking(data.tracks[0].rows);
    addSummary(rows);
    results.removeAttribute('role');
    results.innerHTML = `
      <div class="lb-controls">
        <div role="tablist" aria-label="Leaderboard views"></div>
        <label class="lb-search">
          <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
            <circle cx="8" cy="8" r="5.7"/><path d="M12 12L18 18"/>
          </svg>
          <input type="search" placeholder="Filter models…" aria-label="Filter models">
        </label>
      </div>`;
    const tablist = results.querySelector('[role="tablist"]');
    const filter = results.querySelector('input');
    let active;
    const tabs = views.map((view, i) => {
      const tab = element('button', view.name);
      tab.type = 'button';
      tab.id = 'lb-tab-' + i;
      tab.setAttribute('role', 'tab');
      const panel = document.createElement('div');
      panel.id = 'lb-panel-' + i;
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', tab.id);
      tab.setAttribute('aria-controls', panel.id);
      tablist.append(tab);
      results.append(panel);
      tab.addEventListener('click', () => select(i));
      return { tab, panel, update: buildTable(view, rows, panel, filter) };
    });

    function select(index) {
      active = index;
      tabs.forEach(({tab, panel}, i) => {
        tab.tabIndex = i === index ? 0 : -1;
        tab.setAttribute('aria-selected', String(i === index));
        panel.hidden = i !== index;
      });
      tabs[index].update();
    }
    tablist.addEventListener('keydown', event => {
      const next = {
        ArrowLeft: (active + tabs.length - 1) % tabs.length,
        ArrowRight: (active + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      select(next);
      tabs[next].tab.focus();
    });
    filter.addEventListener('input', () => tabs[active].update());
    select(0);
  }

  fetch('/leaderboard/results.json')
    .then(response => {
      if (!response.ok) throw new Error('Results request failed (' + response.status + ')');
      return response.json();
    })
    .then(initialize)
    .catch(error => {
      console.error(error);
      results.textContent = 'Results could not be loaded. Reload the page to try again.';
    });
})();
