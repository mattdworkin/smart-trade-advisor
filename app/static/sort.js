// Minimal client-side table sorting: click (or Enter/Space on) a sortable
// header to sort. Uses data-v attributes for numeric sort keys when present.
document.querySelectorAll("table.sortable").forEach(function (table) {
  var headers = table.querySelectorAll("th[data-sort]");
  headers.forEach(function (th) {
    // Headers are click targets, so make them keyboard targets too and
    // expose the current direction to assistive tech via aria-sort.
    th.tabIndex = 0;
    function sort() {
      var type = th.getAttribute("data-sort");
      var asc = th.dataset.dir !== "asc";
      headers.forEach(function (h) {
        delete h.dataset.dir;
        h.removeAttribute("aria-sort");
      });
      th.dataset.dir = asc ? "asc" : "desc";
      th.setAttribute("aria-sort", asc ? "ascending" : "descending");
      var tbody = table.querySelector("tbody");
      if (!tbody) return;
      // cellIndex is the real column: the index among sortable headers
      // would sort the wrong column if a non-sortable header were mixed in.
      var colIdx = th.cellIndex;
      var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
      rows.sort(function (a, b) {
        var ca = a.children[colIdx], cb = b.children[colIdx];
        if (!ca || !cb) return 0;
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
    }
    th.addEventListener("click", sort);
    th.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();  // Space would otherwise scroll the page
        sort();
      }
    });
  });
});
