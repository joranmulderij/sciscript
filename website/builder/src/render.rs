use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::highlight::highlight_code;
use crate::markdown::{parse_frontmatter, render_inline, render_markdown};
use crate::model::{HomeContent, NavItem, SearchEntry, SiteConfig, TocEntry};
use crate::template::{escape_html, render_template};

pub struct BuildPaths {
    pub website_dir: PathBuf,
    pub docs_dir: PathBuf,
    pub assets_dir: PathBuf,
    pub output_dir: PathBuf,
}

pub fn build_site(paths: &BuildPaths) -> Result<BuildReport, String> {
    let site_toml_path = paths.website_dir.join("site.toml");
    let site_toml = fs::read_to_string(&site_toml_path)
        .map_err(|e| format!("failed to read {}: {e}", site_toml_path.display()))?;
    let config: SiteConfig =
        toml::from_str(&site_toml).map_err(|e| format!("invalid site.toml: {e}"))?;

    let home_toml_path = paths.website_dir.join("home.toml");
    let home_toml = fs::read_to_string(&home_toml_path)
        .map_err(|e| format!("failed to read {}: {e}", home_toml_path.display()))?;
    let home: HomeContent =
        toml::from_str(&home_toml).map_err(|e| format!("invalid home.toml: {e}"))?;

    let templates_dir = paths.website_dir.join("theme/templates");
    let base_tpl = read_str(&templates_dir.join("base.html"))?;
    let home_tpl = read_str(&templates_dir.join("home.html"))?;
    let docs_tpl = read_str(&templates_dir.join("docs.html"))?;

    // Ensure output directories exist
    let out_assets = paths.output_dir.join("assets");
    fs::create_dir_all(&out_assets)
        .map_err(|e| format!("failed to create {}: {e}", out_assets.display()))?;

    // 1. Build combined CSS from theme/styles/ (tokens -> base -> home)
    let styles_dir = paths.website_dir.join("theme/styles");
    let css_bundle = [
        read_str(&styles_dir.join("tokens.css"))?,
        read_str(&styles_dir.join("base.css"))?,
        read_str(&styles_dir.join("home.css"))?,
    ]
    .join("\n\n");
    write_str(&out_assets.join("style.css"), &css_bundle)?;

    // 2. Copy JS & static visual assets from shared `assets/icons/` (and optional `theme/assets/`)
    let js_src = read_str(&paths.website_dir.join("theme/scripts/site.js"))?;
    write_str(&out_assets.join("site.js"), &js_src)?;

    let brand_icons = [
        ("icons/sciscript-icon-dark.svg", "icon.svg"),
        ("icons/sciscript-icon-light.svg", "icon-light.svg"),
        ("icons/sciscript-favicon.svg", "favicon.svg"),
    ];
    for (src_rel, dst_name) in brand_icons {
        let src = paths.assets_dir.join(src_rel);
        fs::copy(&src, out_assets.join(dst_name))
            .map_err(|e| format!("failed to copy brand icon {}: {e}", src.display()))?;
    }

    let theme_assets_dir = paths.website_dir.join("theme/assets");
    if theme_assets_dir.exists() {
        for entry in fs::read_dir(&theme_assets_dir)
            .map_err(|e| format!("failed to read {}: {e}", theme_assets_dir.display()))?
        {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.is_file() {
                let file_name = path.file_name().unwrap();
                fs::copy(&path, out_assets.join(file_name))
                    .map_err(|e| format!("failed to copy asset {}: {e}", path.display()))?;
            }
        }
    }

    // Remove legacy runtime-shell scripts from output if they exist
    for obsolete in ["app.js", "site-data.js"] {
        let p = out_assets.join(obsolete);
        if p.exists() {
            let _ = fs::remove_file(&p);
        }
    }

    let mut flat_nav: Vec<(String, NavItem)> = Vec::new();
    for section in &config.nav {
        for item in &section.items {
            flat_nav.push((section.section.clone(), item.clone()));
        }
    }

    let mut generated_html_files: HashSet<String> = HashSet::new();
    let mut search_index: Vec<SearchEntry> = Vec::new();

    // 3. Render Home Page (index.html)
    let home_main = render_home_body(&home, &config, &home_tpl)?;
    let home_html = render_base_page(
        &base_tpl,
        &config,
        &home.meta.title,
        &home.meta.description,
        "home",
        "index.html",
        &home_main,
    )?;
    write_str(&paths.output_dir.join("index.html"), &home_html)?;
    generated_html_files.insert("index.html".to_string());

    search_index.push(SearchEntry {
        title: format!("{} — Overview", config.site.name),
        section: "Home".to_string(),
        href: "index.html".to_string(),
        desc: home.meta.description.clone(),
        headings: vec![
            home.showcase.title.clone(),
            home.diagnostics.title.clone(),
            home.pillars.title.clone(),
            home.philosophy.title.clone(),
        ],
        text: format!(
            "{} {} {}",
            home.hero.subtitle, home.showcase.subtitle, home.diagnostics.subtitle
        ),
    });

    // 4. Render every documentation page listed in site.toml
    for (idx, (section_name, item)) in flat_nav.iter().enumerate() {
        let md_path = paths.docs_dir.join(format!("{}.md", item.slug));
        let raw_md = read_str(&md_path)?;
        let (fm, body_md) = parse_frontmatter(&raw_md)
            .map_err(|e| format!("in {}: {e}", md_path.display()))?;
        let rendered = render_markdown(body_md);

        let sidebar_html = render_sidebar(&config, &item.slug);
        let toc_html = render_toc(&rendered.toc);
        let prev = if idx > 0 { Some(&flat_nav[idx - 1].1) } else { None };
        let next = flat_nav.get(idx + 1).map(|(_, n)| n);
        let pager_html = render_pager(prev, next);

        let lead_text = fm.lead.as_deref().unwrap_or(&fm.description);
        let lead_html = format!("<p class=\"lead\">{}</p>", render_inline(lead_text));

        let mut doc_vars = HashMap::new();
        doc_vars.insert("sidebar", sidebar_html);
        doc_vars.insert("eyebrow", fm.eyebrow.clone());
        doc_vars.insert("title", fm.title.clone());
        doc_vars.insert("lead_html", lead_html);
        doc_vars.insert("content", rendered.html);
        doc_vars.insert("pager", pager_html);
        doc_vars.insert("toc", toc_html);
        doc_vars.insert("footer_note", config.site.footer_note.clone());

        let docs_main = render_template(&docs_tpl, &doc_vars)?;
        let page_title = format!("{} — {} Docs", fm.title, config.site.name);
        let href = format!("{}.html", item.slug);
        let page_html = render_base_page(
            &base_tpl,
            &config,
            &page_title,
            &fm.description,
            "docs",
            &href,
            &docs_main,
        )?;

        write_str(&paths.output_dir.join(&href), &page_html)?;
        generated_html_files.insert(href.clone());

        search_index.push(SearchEntry {
            title: fm.title,
            section: section_name.clone(),
            href,
            desc: item.desc.clone(),
            headings: rendered.toc.iter().map(|t| t.text.clone()).collect(),
            text: truncate_chars(&rendered.plain_text, 1400),
        });
    }

    // 5. Clean stale .html pages in output_dir that are no longer part of the site
    let mut removed_stale = Vec::new();
    for entry in fs::read_dir(&paths.output_dir)
        .map_err(|e| format!("failed to read {}: {e}", paths.output_dir.display()))?
    {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("html") {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if !generated_html_files.contains(&name) {
                fs::remove_file(&path)
                    .map_err(|e| format!("failed to remove stale {}: {e}", path.display()))?;
                removed_stale.push(name);
            }
        }
    }

    // 6. Emit search index as both JSON and JS (works over file:// without CORS)
    let search_json = serde_json::to_string(&search_index).map_err(|e| e.to_string())?;
    write_str(&out_assets.join("search-index.json"), &search_json)?;
    write_str(
        &out_assets.join("search-index.js"),
        &format!("window.SCISCRIPT_SEARCH_INDEX = {search_json};\n"),
    )?;

    Ok(BuildReport {
        pages_built: generated_html_files.len(),
        removed_stale,
    })
}

pub struct BuildReport {
    pub pages_built: usize,
    pub removed_stale: Vec<String>,
}

fn render_base_page(
    base_tpl: &str,
    config: &SiteConfig,
    page_title: &str,
    page_description: &str,
    page_kind: &str,
    current_href: &str,
    body_html: &str,
) -> Result<String, String> {
    let top_nav_html = config
        .top_nav
        .iter()
        .map(|link| {
            let active = if link.href == current_href
                || (page_kind == "docs" && link.href == "tour.html" && current_href == "tour.html")
            {
                " active"
            } else {
                ""
            };
            format!(
                "<a class=\"top-nav-link{active}\" href=\"{}\">{}</a>",
                escape_html(&link.href),
                escape_html(&link.label)
            )
        })
        .collect::<Vec<_>>()
        .join("");

    let menu_btn_html = if page_kind == "docs" {
        "<button class=\"menu-btn\" id=\"menu-toggle\" type=\"button\" aria-label=\"Toggle navigation\">&#9776;</button>".to_string()
    } else {
        String::new()
    };

    let mut vars = HashMap::new();
    vars.insert("page_title", page_title.to_string());
    vars.insert("page_description", page_description.to_string());
    vars.insert("page_kind", page_kind.to_string());
    vars.insert("site_name", config.site.name.clone());
    vars.insert("site_version", config.site.version.clone());
    vars.insert("menu_btn", menu_btn_html);
    vars.insert("top_nav", top_nav_html);
    vars.insert("body", body_html.to_string());

    render_template(base_tpl, &vars)
}

fn render_home_body(
    home: &HomeContent,
    config: &SiteConfig,
    home_tpl: &str,
) -> Result<String, String> {
    let quick_cmds_html = home
        .hero
        .quick_commands
        .iter()
        .map(|c| {
            format!(
                "<div class=\"cmd-chip\"><span class=\"cmd-label\">{}</span><code>{}</code><button class=\"cmd-copy\" type=\"button\" data-copy=\"{}\" aria-label=\"Copy command\">Copy</button></div>",
                escape_html(&c.label),
                escape_html(&c.cmd),
                escape_html(&c.cmd)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let metrics_html = home
        .hero
        .metrics
        .iter()
        .map(|m| {
            format!(
                "<div class=\"hero-metric\"><div class=\"hero-metric-val\">{}</div><div class=\"hero-metric-lbl\">{}</div></div>",
                escape_html(&m.value),
                escape_html(&m.label)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let tab_buttons_html = home
        .showcase
        .tabs
        .iter()
        .enumerate()
        .map(|(i, tab)| {
            let active = if i == 0 { " active" } else { "" };
            let selected = if i == 0 { "true" } else { "false" };
            format!(
                "<button class=\"showcase-tab{active}\" type=\"button\" role=\"tab\" aria-selected=\"{selected}\" data-tab=\"{}\">{}</button>",
                escape_html(&tab.id),
                escape_html(&tab.label)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let tab_panels_html = home
        .showcase
        .tabs
        .iter()
        .enumerate()
        .map(|(i, tab)| {
            let active = if i == 0 { " active" } else { "" };
            let highlighted = highlight_code(&tab.code, "sci");
            format!(
                "<div class=\"showcase-panel{active}\" data-panel=\"{}\" role=\"tabpanel\">\
                  <div class=\"code-block showcase-code\">\
                    <div class=\"code-header\">\
                      <span class=\"code-file\">{}</span>\
                      <div class=\"code-header-right\">\
                        <span class=\"compile-pill\">{}</span>\
                        <button class=\"copy-btn\" type=\"button\">Copy</button>\
                      </div>\
                    </div>\
                    <pre><code class=\"language-sci\">{}</code></pre>\
                  </div>\
                  <div class=\"showcase-caption\">\
                    <p>{}</p>\
                    <a class=\"inline-link\" href=\"{}\">{} &rarr;</a>\
                  </div>\
                </div>",
                escape_html(&tab.id),
                escape_html(&tab.filename),
                escape_html(&tab.compile_note),
                highlighted,
                render_inline(&tab.summary),
                escape_html(&tab.doc_href),
                escape_html(&tab.doc_label),
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let diag_source_html = highlight_code(&home.diagnostics.source_code, "sci");
    let diag_output_html = highlight_code(&home.diagnostics.diagnostic_output, "diag");
    let diag_points_html = home
        .diagnostics
        .points
        .iter()
        .map(|p| {
            format!(
                "<div class=\"diag-point\"><h3>{}</h3><p>{}</p></div>",
                escape_html(&p.title),
                render_inline(&p.detail)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let pillars_html = home
        .pillars
        .items
        .iter()
        .map(|card| {
            format!(
                "<a class=\"card\" href=\"{}\"><span class=\"badge\">{}</span><h3>{}</h3><p>{}</p></a>",
                escape_html(&card.href),
                escape_html(&card.badge),
                escape_html(&card.title),
                render_inline(&card.description)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let philosophy_rows_html = home
        .philosophy
        .rows
        .iter()
        .map(|r| {
            format!(
                "<tr><td><strong>{}</strong></td><td>{}</td><td>{}</td></tr>",
                escape_html(&r.area),
                render_inline(&r.choice),
                render_inline(&r.rationale)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let mut vars = HashMap::new();
    vars.insert("hero_eyebrow", home.hero.eyebrow.clone());
    vars.insert("hero_headline_prefix", home.hero.headline_prefix.clone());
    vars.insert("hero_headline_accent", home.hero.headline_accent.clone());
    vars.insert("hero_subtitle", render_inline(&home.hero.subtitle));
    vars.insert("hero_primary_label", home.hero.primary_cta_label.clone());
    vars.insert("hero_primary_href", home.hero.primary_cta_href.clone());
    vars.insert("hero_secondary_label", home.hero.secondary_cta_label.clone());
    vars.insert("hero_secondary_href", home.hero.secondary_cta_href.clone());
    vars.insert("hero_tertiary_label", home.hero.tertiary_cta_label.clone());
    vars.insert("hero_tertiary_href", home.hero.tertiary_cta_href.clone());
    vars.insert("hero_quick_commands", quick_cmds_html);
    vars.insert("hero_metrics", metrics_html);

    vars.insert("showcase_eyebrow", home.showcase.eyebrow.clone());
    vars.insert("showcase_title", home.showcase.title.clone());
    vars.insert("showcase_subtitle", render_inline(&home.showcase.subtitle));
    vars.insert("showcase_tabs", tab_buttons_html);
    vars.insert("showcase_panels", tab_panels_html);

    vars.insert("diag_eyebrow", home.diagnostics.eyebrow.clone());
    vars.insert("diag_title", home.diagnostics.title.clone());
    vars.insert("diag_subtitle", render_inline(&home.diagnostics.subtitle));
    vars.insert("diag_source_file", home.diagnostics.source_filename.clone());
    vars.insert("diag_source_code", diag_source_html);
    vars.insert("diag_output_code", diag_output_html);
    vars.insert("diag_points", diag_points_html);

    vars.insert("pillars_eyebrow", home.pillars.eyebrow.clone());
    vars.insert("pillars_title", home.pillars.title.clone());
    vars.insert("pillars_subtitle", render_inline(&home.pillars.subtitle));
    vars.insert("pillars_cards", pillars_html);

    vars.insert("philosophy_eyebrow", home.philosophy.eyebrow.clone());
    vars.insert("philosophy_title", home.philosophy.title.clone());
    vars.insert("philosophy_subtitle", render_inline(&home.philosophy.subtitle));
    vars.insert("philosophy_rows", philosophy_rows_html);

    vars.insert("cta_title", home.cta.title.clone());
    vars.insert("cta_subtitle", render_inline(&home.cta.subtitle));
    vars.insert("cta_primary_label", home.cta.primary_label.clone());
    vars.insert("cta_primary_href", home.cta.primary_href.clone());
    vars.insert("cta_secondary_label", home.cta.secondary_label.clone());
    vars.insert("cta_secondary_href", home.cta.secondary_href.clone());
    vars.insert("footer_note", config.site.footer_note.clone());

    render_template(home_tpl, &vars)
}

fn render_sidebar(config: &SiteConfig, active_slug: &str) -> String {
    let mut out = String::new();
    for group in &config.nav {
        out.push_str("<div class=\"nav-group\">");
        out.push_str(&format!(
            "<div class=\"nav-group-title\">{}</div>",
            escape_html(&group.section)
        ));
        for item in &group.items {
            let active = if item.slug == active_slug { " active" } else { "" };
            out.push_str(&format!(
                "<a class=\"nav-link{active}\" href=\"{}.html\">{}</a>",
                escape_html(&item.slug),
                escape_html(&item.title)
            ));
        }
        out.push_str("</div>");
    }
    out
}

fn render_toc(entries: &[TocEntry]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from("<div class=\"toc-title\">On this page</div>");
    for entry in entries {
        let cls = if entry.level == 3 { " class=\"toc-h3\"" } else { "" };
        out.push_str(&format!(
            "<a href=\"#{}\"{cls}>{}</a>",
            escape_html(&entry.id),
            escape_html(&entry.text)
        ));
    }
    out
}

fn render_pager(prev: Option<&NavItem>, next: Option<&NavItem>) -> String {
    let prev_html = match prev {
        Some(p) => format!(
            "<a href=\"{}.html\"><div class=\"dir\">&larr; Previous</div><div class=\"title\">{}</div></a>",
            escape_html(&p.slug),
            escape_html(&p.title)
        ),
        None => String::new(),
    };
    let next_html = match next {
        Some(n) => format!(
            "<a href=\"{}.html\"><div class=\"dir\">Next &rarr;</div><div class=\"title\">{}</div></a>",
            escape_html(&n.slug),
            escape_html(&n.title)
        ),
        None => String::new(),
    };
    format!(
        "<div class=\"page-nav\"><div>{prev_html}</div><div class=\"next\">{next_html}</div></div>"
    )
}

fn read_str(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))
}

fn write_str(path: &Path, content: &str) -> Result<(), String> {
    fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}
