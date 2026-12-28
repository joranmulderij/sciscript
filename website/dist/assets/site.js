// SciScript Website Interactions: Theme, Full-Text Search, Code Tabs, Copy, Mobile Nav & TOC Scrollspy
(function () {
  // 1. Theme toggle
  const themeBtn = document.getElementById("theme-toggle");
  function syncThemeLabel() {
    if (!themeBtn) return;
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    themeBtn.textContent = cur === "dark" ? "Light" : "Dark";
  }
  syncThemeLabel();

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "light";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("sciscript-theme", next);
      syncThemeLabel();
    });
  }

  // 2. Mobile sidebar toggle
  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });
  }

  // 3. Copy buttons (code blocks & hero command chips)
  document.querySelectorAll(".code-block .copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const block = btn.closest(".code-block");
      const code = block ? block.querySelector("pre > code") : null;
      if (!code) return;
      navigator.clipboard.writeText(code.textContent || "").then(() => {
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = "Copy";
        }, 1500);
      });
    });
  });

  document.querySelectorAll(".cmd-copy").forEach((btn) => {
    btn.addEventListener("click", () => {
      const text = btn.getAttribute("data-copy") || "";
      navigator.clipboard.writeText(text).then(() => {
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = "Copy";
        }, 1400);
      });
    });
  });

  // 4. Showcase tabs on home page
  const tabs = document.querySelectorAll(".showcase-tab");
  const panels = document.querySelectorAll(".showcase-panel");
  if (tabs.length > 0 && panels.length > 0) {
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.getAttribute("data-tab");
        tabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        panels.forEach((p) => {
          p.classList.toggle("active", p.getAttribute("data-panel") === target);
        });
      });
    });
  }

  // 5. Full-text Cmd+K search modal
  const searchOpen = document.getElementById("search-open");
  const backdrop = document.getElementById("search-backdrop");
  const searchInput = document.getElementById("search-input");
  const searchResults = document.getElementById("search-results");
  const index = Array.isArray(window.SCISCRIPT_SEARCH_INDEX)
    ? window.SCISCRIPT_SEARCH_INDEX
    : [];

  let selectedIdx = 0;

  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function scoreEntry(entry, terms) {
    if (terms.length === 0) return 1;
    const title = entry.title.toLowerCase();
    const section = entry.section.toLowerCase();
    const desc = entry.desc.toLowerCase();
    const headings = (entry.headings || []).join(" ").toLowerCase();
    const text = (entry.text || "").toLowerCase();

    let total = 0;
    for (const term of terms) {
      let s = 0;
      if (title.includes(term)) s += 12;
      if (headings.includes(term)) s += 7;
      if (desc.includes(term)) s += 5;
      if (section.includes(term)) s += 4;
      if (text.includes(term)) s += 2;
      if (s === 0) return 0;
      total += s;
    }
    return total;
  }

  function renderResults(query) {
    if (!searchResults) return;
    const terms = query
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);

    const ranked = index
      .map((entry) => ({ entry, score: scoreEntry(entry, terms) }))
      .filter((r) => r.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 12);

    selectedIdx = 0;

    if (ranked.length === 0) {
      searchResults.innerHTML = `<div class="search-empty">No results for "${escapeHtml(query)}".</div>`;
      return;
    }

    searchResults.innerHTML = ranked
      .map(({ entry }, i) => {
        const matchedHeading =
          terms.length > 0
            ? (entry.headings || []).find((h) =>
                terms.some((t) => h.toLowerCase().includes(t))
              )
            : null;
        const subtitle = matchedHeading
          ? `${entry.desc} · Section: ${matchedHeading}`
          : entry.desc;
        return `<a class="search-item${i === 0 ? " selected" : ""}" href="${escapeHtml(entry.href)}">
          <div><span class="search-item-title">${escapeHtml(entry.title)}</span><span class="search-item-meta">${escapeHtml(entry.section)}</span></div>
          <div class="search-item-desc">${escapeHtml(subtitle)}</div>
        </a>`;
      })
      .join("");
  }

  function openSearch() {
    if (!backdrop || !searchInput) return;
    backdrop.classList.add("open");
    backdrop.setAttribute("aria-hidden", "false");
    renderResults(searchInput.value);
    setTimeout(() => searchInput.focus(), 10);
  }

  function closeSearch() {
    if (!backdrop) return;
    backdrop.classList.remove("open");
    backdrop.setAttribute("aria-hidden", "true");
  }

  if (searchOpen) searchOpen.addEventListener("click", openSearch);
  if (backdrop) {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeSearch();
    });
  }
  if (searchInput) {
    searchInput.addEventListener("input", () => renderResults(searchInput.value));
    searchInput.addEventListener("keydown", (e) => {
      const items = searchResults ? searchResults.querySelectorAll(".search-item") : [];
      if (items.length === 0) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        selectedIdx = (selectedIdx + 1) % items.length;
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        selectedIdx = (selectedIdx - 1 + items.length) % items.length;
      } else if (e.key === "Enter") {
        e.preventDefault();
        items[selectedIdx].click();
        return;
      } else {
        return;
      }
      items.forEach((el, idx) => el.classList.toggle("selected", idx === selectedIdx));
      items[selectedIdx].scrollIntoView({ block: "nearest" });
    });
  }

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (backdrop && backdrop.classList.contains("open")) {
        closeSearch();
      } else {
        openSearch();
      }
    } else if (e.key === "Escape") {
      closeSearch();
      if (sidebar) sidebar.classList.remove("open");
    }
  });

  // 6. Active TOC Scrollspy on docs pages
  const tocLinks = Array.from(document.querySelectorAll("#toc a"));
  if (tocLinks.length > 0) {
    const targets = tocLinks
      .map((a) => {
        const id = (a.getAttribute("href") || "").slice(1);
        return { link: a, el: document.getElementById(id) };
      })
      .filter((x) => x.el);

    function updateToc() {
      let current = targets[0];
      const offset = 110;
      for (const item of targets) {
        if (item.el.getBoundingClientRect().top <= offset) {
          current = item;
        }
      }
      tocLinks.forEach((a) => a.classList.remove("active"));
      if (current) current.link.classList.add("active");
    }

    window.addEventListener("scroll", updateToc, { passive: true });
    updateToc();
  }
})();
