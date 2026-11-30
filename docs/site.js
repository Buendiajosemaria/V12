// Links into the repository. The site lives at <owner>.github.io/<repo>/, so the repository's
// address is worked out from the page's own address instead of being written into the pages.
(function () {
  var host = location.hostname, m = host.match(/^([^.]+)\.github\.io$/i);
  var repo = location.pathname.split("/").filter(Boolean)[0];
  var base = m && repo ? "https://github.com/" + m[1] + "/" + repo : null;
  document.querySelectorAll("[data-repo]").forEach(function (el) {
    var path = el.getAttribute("data-repo");
    if (base) {
      el.setAttribute("href", base + path);
    } else if (el.hasAttribute("data-local")) {
      el.setAttribute("href", el.getAttribute("data-local"));
    } else {
      el.removeAttribute("href");
      el.setAttribute("title", "Open this page from GitHub Pages to follow the link");
    }
  });
})();
