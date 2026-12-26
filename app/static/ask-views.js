// Shared markup for React and the dependency-free local fallback.
export function views(h) {
  function table(headers, rows) {
    const row = (tag, cells) => h("tr", null, ...cells.map(cell => h(tag, null, cell)))
    return h("div", {className:"ask-scroll"}, h("table", {className:"data"},
      h("thead", null, row("th", headers)),
      h("tbody", null, ...rows.map(cells => row("td", cells)))))
  }
  return {
    MarginTable: rows => table(["Ticker", "Rule", "Limit", "Gap"], rows),
    NearMissList: rows => table(["Ticker", "Only failure", "First miss"], rows),
    LessonsSummary: rows => h("div", {className:"cards"}, ...rows.map(([label,value]) =>
      h("div", null, h("small", null, label), h("b", null, value)))),
    CohortChart: rows => h("div", {className:"binding"}, h("small", null, "Observed rule failures"),
      ...rows.map(([label,value]) => h("div", null, label,
        h("meter", {"aria-label":label, value, max:Math.max(1,...rows.map(r=>r[1]))}), String(value)))),
    WarningNote: note => h("p", {className:"ask-note"}, note),
    InsightCard: (data, lead, children) => h("article", null,
      h("small", null, data.day ? "Screen · " + data.day : "Screen history"),
      h("h3", null, data[lead]), data.focus && h("p", null, data[lead==="focus"?"summary":"focus"]),
      children)
  }
}
