// SciScript Docs Interactive Shell: Sidebar, TOC, Search, Theme, and Syntax Highlighting
(function () {
  const data = window.SCISCRIPT_DOCS;
  const currentFile = (window.location.pathname.split("/").pop() || "index.html");

  // 1. Theme Management
  const savedTheme = localStorage.getItem("sciscript-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initialTheme = savedTheme || (prefersDark ? "dark" : "light");
  document.documentElement.setAttribute("data-theme", initialTheme);

  function toggleTheme() {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("sciscript-theme", next);
    const btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = next === "dark" ? "Light" : "Dark";
  }

  // 2. Render Shell (Header, Sidebar, TOC, Prev/Next, Search Modal)
  function buildShell() {
    const flatPages = [];
    data.nav.forEach((g) => g.items.forEach((item) => flatPages.push({ ...item, section: g.section })));
    const curIdx = flatPages.findIndex((p) => p.href === currentFile);

    const header = document.createElement("header");
    header.className = "site-header";
    header.innerHTML = `
      <div class="header-left">
        <button class="menu-btn" id="menu-toggle" aria-label="Toggle navigation">&#9776;</button>
        <a class="brand" href="index.html">
          <span class="brand-mark">Sci</span>
          <span>SciScript</span>
          <span class="version-pill">${data.version}</span>
        </a>
      </div>
      <div class="header-right">
        <button class="search-trigger" id="search-open" type="button">
          <span class="label">Search docs...</span>
          <span class="kbd">&#8984;K</span>
        </button>
        <button class="theme-btn" id="theme-toggle" type="button">${initialTheme === "dark" ? "Light" : "Dark"}</button>
      </div>
    `;
    document.body.prepend(header);

    const sidebar = document.createElement("nav");
    sidebar.className = "sidebar";
    sidebar.id = "sidebar";
    sidebar.innerHTML = data.nav
      .map(
        (group) => `
        <div class="nav-group">
          <div class="nav-group-title">${group.section}</div>
          ${group.items
            .map(
              (item) =>
                `<a class="nav-link ${item.href === currentFile ? "active" : ""}" href="${item.href}">${item.title}</a>`
            )
            .join("")}
        </div>`
      )
      .join("");

    const layout = document.querySelector(".layout");
    if (layout) layout.prepend(sidebar);

    const content = document.querySelector(".content");
    if (content && layout) {
      const headings = Array.from(content.querySelectorAll("h2, h3"));
      const toc = document.createElement("aside");
      toc.className = "toc";
      if (headings.length > 0) {
        headings.forEach((h, i) => {
          if (!h.id) {
            h.id =
              h.textContent
                .toLowerCase()
                .replace(/[^a-z0-9]+/g, "-")
                .replace(/^-|-$/g, "") || `sec-${i}`;
          }
        });
        toc.innerHTML =
          `<div class="toc-title">On this page</div>` +
          headings
            .map(
              (h) =>
                `<a href="#${h.id}" class="${h.tagName === "H3" ? "toc-h3" : ""}">${h.textContent}</a>`
            )
            .join("");
      }
      layout.appendChild(toc);

      if (curIdx !== -1) {
        const prev = flatPages[curIdx - 1];
        const next = flatPages[curIdx + 1];
        const navFooter = document.createElement("div");
        navFooter.className = "page-nav";
        navFooter.innerHTML = `
          <div>${
            prev
              ? `<a href="${prev.href}"><div class="dir">&larr; Previous</div><div class="title">${prev.title}</div></a>`
              : ""
          }</div>
          <div class="next">${
            next
              ? `<a href="${next.href}"><div class="dir">Next &rarr;</div><div class="title">${next.title}</div></a>`
              : ""
          }</div>
        `;
        content.appendChild(navFooter);
      }
    }

    const backdrop = document.createElement("div");
    backdrop.className = "search-backdrop";
    backdrop.id = "search-backdrop";
    backdrop.innerHTML = `
      <div class="search-modal" role="dialog" aria-label="Search documentation">
        <div class="search-input-wrap">
          <input class="search-input" id="search-input" type="text" placeholder="Search syntax, types, units, plotting, ODEs..." autocomplete="off" />
          <span class="kbd">ESC</span>
        </div>
        <div class="search-results" id="search-results"></div>
      </div>
    `;
    document.body.appendChild(backdrop);

    document.getElementById("theme-toggle").addEventListener("click", toggleTheme);
    document.getElementById("menu-toggle").addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });

    const searchInput = document.getElementById("search-input");
    const searchResults = document.getElementById("search-results");

    function renderResults(query) {
      const q = query.trim().toLowerCase();
      const matches = flatPages.filter(
        (p) =>
          !q ||
          p.title.toLowerCase().includes(q) ||
          p.desc.toLowerCase().includes(q) ||
          p.section.toLowerCase().includes(q)
      );
      if (matches.length === 0) {
        searchResults.innerHTML = `<div style="padding:16px;color:var(--text-muted);font-size:0.9rem;">No matching pages for "${query}".</div>`;
        return;
      }
      searchResults.innerHTML = matches
        .map(
          (p) => `
          <a class="search-item" href="${p.href}">
            <div><span class="search-item-title">${p.title}</span><span class="search-item-meta">${p.section}</span></div>
            <div class="search-item-desc">${p.desc}</div>
          </a>`
        )
        .join("");
    }

    function openSearch() {
      backdrop.classList.add("open");
      renderResults(searchInput.value);
      setTimeout(() => searchInput.focus(), 10);
    }

    function closeSearch() {
      backdrop.classList.remove("open");
    }

    document.getElementById("search-open").addEventListener("click", openSearch);
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeSearch();
    });
    searchInput.addEventListener("input", () => renderResults(searchInput.value));

    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openSearch();
      } else if (e.key === "Escape") {
        closeSearch();
        sidebar.classList.remove("open");
      }
    });
  }

  // 3. Lightweight SciScript Syntax Highlighter (C/Rust-style // and /* */ comments)
  const KEYWORDS = new Set([
    "let", "var", "const", "fn",
    "struct", "enum", "trait", "impl", "type", "unit", "dim", "use", "mod", "pub",
    "if", "else", "match", "for", "in", "while", "loop", "return", "break", "continue",
    "where", "as", "true", "false", "mut", "assert"
  ]);

  const TYPES = new Set([
    "int", "float", "complex", "bool", "str", "bytes",
    "Vec", "Mat", "Tensor", "SparseMat", "Range", "Option", "Result", "Some", "None", "Ok", "Err",
    "Table", "Figure", "Axes", "Qty", "Dual", "Real", "Complex", "Numeric", "Float", "Dim"
  ]);

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightSciScript(code) {
    const lines = code.split("\n");
    let blockCommentDepth = 0;

    return lines
      .map((line) => {
        if (blockCommentDepth > 0 || line.trimStart().startsWith("/*")) {
          const opens = (line.match(/\/\*/g) || []).length;
          const closes = (line.match(/\*\//g) || []).length;
          blockCommentDepth = Math.max(0, blockCommentDepth + opens - closes);
          return `<span class="tok-com">${escapeHtml(line)}</span>`;
        }

        // Split off // line comment outside strings
        let commentIdx = -1;
        let inStr = false;
        for (let i = 0; i < line.length; i++) {
          if (line[i] === '"' && line[i - 1] !== "\\") inStr = !inStr;
          if (!inStr && line[i] === "/" && line[i + 1] === "/") {
            commentIdx = i;
            break;
          }
        }
        const codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : "";

        const tokenRe =
          /("(?:\\.|[^"\\])*")|(@[a-zA-Z_]\w*)|(\b\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:i|_[a-zA-Z0-9]+)?\b)|(\[[^\]]+\](?=\s|$|[,);\}]))|(\b[A-Za-z_]\w*\b)/g;

        let out = "";
        let last = 0;
        let m;
        while ((m = tokenRe.exec(codePart)) !== null) {
          out += escapeHtml(codePart.slice(last, m.index));
          if (m[1]) {
            out += `<span class="tok-str">${escapeHtml(m[1])}</span>`;
          } else if (m[2]) {
            out += `<span class="tok-attr">${escapeHtml(m[2])}</span>`;
          } else if (m[3]) {
            out += `<span class="tok-num">${escapeHtml(m[3])}</span>`;
          } else if (m[4] && /^\[[a-zA-ZµΩ°][a-zA-Z0-9_/*^·\-µΩ°\s()]*\]$/.test(m[4])) {
            out += `<span class="tok-unit">${escapeHtml(m[4])}</span>`;
          } else if (m[5]) {
            const word = m[5];
            if (KEYWORDS.has(word)) {
              out += `<span class="tok-kw">${word}</span>`;
            } else if (TYPES.has(word) || /^[A-Z][a-zA-Z0-9_]*$/.test(word)) {
              out += `<span class="tok-ty">${word}</span>`;
            } else {
              out += escapeHtml(word);
            }
          } else {
            out += escapeHtml(m[0]);
          }
          last = tokenRe.lastIndex;
        }
        out += escapeHtml(codePart.slice(last));
        if (commentPart) {
          out += `<span class="tok-com">${escapeHtml(commentPart)}</span>`;
        }
        return out;
      })
      .join("\n");
  }

  function enhanceCodeBlocks() {
    document.querySelectorAll("pre > code").forEach((codeEl) => {
      const pre = codeEl.parentElement;
      const lang = (codeEl.className.match(/language-([a-z0-9_-]+)/i) || [, "text"])[1];
      const raw = codeEl.textContent.replace(/^\n/, "").replace(/\n$/, "");

      if (lang === "sci" || lang === "sciscript") {
        codeEl.innerHTML = highlightSciScript(raw);
      }

      const wrapper = document.createElement("div");
      wrapper.className = "code-block";

      const header = document.createElement("div");
      header.className = "code-header";
      header.innerHTML = `<span>${lang === "sci" ? "sciscript" : lang}</span><button class="copy-btn" type="button">Copy</button>`;

      pre.parentNode.insertBefore(wrapper, pre);
      wrapper.appendChild(header);
      wrapper.appendChild(pre);

      header.querySelector(".copy-btn").addEventListener("click", (e) => {
        const btn = e.currentTarget;
        navigator.clipboard.writeText(raw).then(() => {
          btn.textContent = "Copied";
          setTimeout(() => (btn.textContent = "Copy"), 1500);
        });
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    buildShell();
    enhanceCodeBlocks();
  });
})();
