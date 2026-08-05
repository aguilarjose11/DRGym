// DR-Gym project page — small progressive-enhancement script.
// Nothing here is required for the page to work; it only improves nav
// highlighting and remembers the user's theme choice.

(function () {
  "use strict";

  // ---- Theme toggle ----
  var root = document.documentElement;
  var toggle = document.querySelector(".theme-toggle");
  var stored = null;
  try { stored = localStorage.getItem("drgym-theme"); } catch (e) {}
  if (stored === "light" || stored === "dark") {
    root.setAttribute("data-theme", stored);
  }

  function currentTheme() {
    var attr = root.getAttribute("data-theme");
    if (attr) return attr;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function updateToggleLabel() {
    if (!toggle) return;
    var t = currentTheme();
    toggle.textContent = t === "dark" ? "☀" : "☾";
    toggle.setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
  }

  if (toggle) {
    toggle.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("drgym-theme", next); } catch (e) {}
      updateToggleLabel();
    });
    updateToggleLabel();
  }

  // ---- Scroll-spy nav highlighting ----
  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".navlinks a"));
  var sections = navLinks
    .map(function (a) {
      var id = a.getAttribute("href").replace("#", "");
      return document.getElementById(id);
    })
    .filter(Boolean);

  if (sections.length && "IntersectionObserver" in window) {
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          var link = navLinks.find(function (a) {
            return a.getAttribute("href") === "#" + entry.target.id;
          });
          if (!link) return;
          if (entry.isIntersecting) {
            navLinks.forEach(function (a) { a.classList.remove("active"); });
            link.classList.add("active");
          }
        });
      },
      { rootMargin: "-45% 0px -50% 0px", threshold: 0 }
    );
    sections.forEach(function (s) { observer.observe(s); });
  }
})();
