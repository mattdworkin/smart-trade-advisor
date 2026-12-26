// Minimal client-side table sorting: click a sortable header to sort.
// Uses data-v attributes for numeric sort keys when present.
document.querySelectorAll("table.sortable").forEach(function (table) {
  var headers = table.querySelectorAll("th[data-sort]");
  headers.forEach(function (th, colIdx) {
    th.addEventListener("click", function () {
      colIdx = th.cellIndex;
      var type = th.getAttribute("data-sort");
      var asc = th.dataset.dir !== "asc";
      headers.forEach(function (h) { delete h.dataset.dir; h.removeAttribute("aria-sort"); });
      th.dataset.dir = asc ? "asc" : "desc";
      th.setAttribute("aria-sort", asc ? "ascending" : "descending");
      var tbody = table.querySelector("tbody");
      var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
      rows.sort(function (a, b) {
        var ca = a.children[colIdx], cb = b.children[colIdx];
        var va = ca.getAttribute("data-v"), vb = cb.getAttribute("data-v");
        var result;
        if (type === "num") {
          var na = parseFloat(va), nb = parseFloat(vb);
          if (isNaN(na) && isNaN(nb)) result = 0;
          else if (isNaN(na)) result = 1;
          else if (isNaN(nb)) result = -1;
          else result = na - nb;
        } else {
          var sa = (va !== null ? va : ca.textContent).trim();
          var sb = (vb !== null ? vb : cb.textContent).trim();
          result = sa.localeCompare(sb);
        }
        return asc ? result : -result;
      });
      rows.forEach(function (r) { tbody.appendChild(r); });
    });
  });
});

for (const th of document.querySelectorAll('th[data-sort]')) {
  th.tabIndex = 0;
  th.onkeydown = event => {
    if (['Enter',' '].includes(event.key)) {
      event.preventDefault();
      th.click();
    }
  };
}

document.querySelectorAll('table.data').forEach((table, index) => {
  const wrap = document.createElement('div');
  wrap.className = 'scroll';
  wrap.tabIndex = 0;
  const heading = table.closest('section')?.querySelector('h2') ||
    Array.from(document.querySelectorAll('h2,h1')).filter(h => h.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).pop();
  const name = heading?.textContent.trim() || 'Table ' + (index + 1);
  wrap.setAttribute('role', 'region');
  wrap.setAttribute('aria-label', name);
  table.before(wrap);
  wrap.append(table);
  const body = table.tBodies[0];
  if (!body.rows.length) return;
  const tools = document.createElement('div');
  tools.className = 'tools';
  tools.innerHTML = '<input type="search" placeholder="Filter rows…" aria-label="Filter table"><output></output><button>Export CSV</button>';
  wrap.before(tools);
  const [search, count, save] = tools.children;
  const label = document.createElement('label');
  label.textContent = 'Filter rows';
  search.removeAttribute('aria-label');
  search.id = 'filter-' + index;
  label.htmlFor = search.id;
  tools.prepend(label);
  save.setAttribute('aria-label', 'Export CSV · ' + name);
  const rows = Array.from(body.rows);
  let compare;
  let comparing = false;
  function update() {
    const query = search.value.trim().toLowerCase();
    let shown = 0, selected = 0;
    for (const row of rows) {
      const checked = row.querySelector('input:checked');
      if (checked) selected++;
      row.hidden = comparing ? !checked : !row.textContent.toLowerCase().includes(query);
      if (!row.hidden) shown++;
    }
    count.textContent = shown ? shown + ' of ' + rows.length : 'No matches';
    save.disabled = !shown;
    if (compare) {
      compare.disabled = !comparing && selected < 2;
      compare.textContent = comparing ? 'Show all' : 'Compare (' + selected + ')';
      compare.setAttribute('aria-pressed', comparing);
    }
  }
  if (rows.length > 1 && rows[0].cells[0].classList.contains('ticker')) {
    compare = document.createElement('button');
    tools.insertBefore(compare, save);
    for (const row of rows) {
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.setAttribute('aria-label','Compare ' + row.cells[0].textContent.trim());
      box.onchange = update;
      const target = document.createElement('label');
      target.className = 'compare-target';
      target.append(box);
      row.cells[0].prepend(target);
    }
    compare.onclick = () => {
      comparing = !comparing;
      search.value = '';
      search.disabled = comparing;
      update();
    };
  }
  search.oninput = update;
  update();
  save.onclick = () => {
    const csv = Array.from(table.rows).filter(r => !r.hidden).map(row =>
      Array.from(row.cells).map(cell => {
        let value = cell.innerText.trim().replace(/\s+/g, ' ');
        if (/^[=+@-]/.test(value) && !/^[+-][\d.,%$]+$/.test(value)) value = "'" + value;
        return '"' + value.replaceAll('"','""') + '"';
      }).join(',')
    ).join('\r\n');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
    link.download = (location.pathname.slice(1).replaceAll('/','-') || 'passes') + '-' + (index+1) + '.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  };
});
function loading(active) {
  document.documentElement.classList.toggle('busy', active);
  document.querySelector('#loading').textContent = active ? 'Loading…' : '';
}
document.addEventListener('click', event => {
  const link = event.target.closest('a[href]');
  if (link && !link.download && !link.hash && !event.ctrlKey && !event.metaKey &&
      !event.shiftKey && !event.altKey && event.button === 0) loading(true);
});
window.addEventListener('pageshow', () => loading(false));

// One keyboard and touch control for the entire series.
const picker = document.querySelector('.run-picker input');
if (picker) {
  const bars = document.querySelectorAll('.bars i');
  function showRun() {
    const bar = bars[picker.value];
    bars.forEach(item => item.classList.toggle('selected', item === bar));
    picker.setAttribute('aria-valuetext', bar.title);
    picker.nextElementSibling.value = bar.title;
  }
  picker.addEventListener('input', showRun);
  showRun();
}
