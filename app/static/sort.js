// Minimal client-side table sorting: click a sortable header to sort.
// Uses data-v attributes for numeric sort keys when present.
document.querySelectorAll("table.sortable").forEach(function (table) {
  var headers = table.querySelectorAll("th[data-sort]");
  headers.forEach(function (th, colIdx) {
    th.addEventListener("click", function () {
      var type = th.getAttribute("data-sort");
      var asc = th.dataset.dir !== "asc";
      headers.forEach(function (h) { delete h.dataset.dir; });
      th.dataset.dir = asc ? "asc" : "desc";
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
