use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct SiteConfig {
    pub site: SiteMeta,
    #[serde(default)]
    pub top_nav: Vec<TopNavLink>,
    pub nav: Vec<NavSection>,
}

#[derive(Debug, Deserialize)]
pub struct SiteMeta {
    pub name: String,
    pub version: String,
    pub footer_note: String,
}

#[derive(Debug, Deserialize)]
pub struct TopNavLink {
    pub label: String,
    pub href: String,
}

#[derive(Debug, Deserialize)]
pub struct NavSection {
    pub section: String,
    pub items: Vec<NavItem>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct NavItem {
    pub title: String,
    pub slug: String,
    pub desc: String,
}

#[derive(Debug, Deserialize)]
pub struct DocFrontmatter {
    pub title: String,
    pub eyebrow: String,
    pub description: String,
    #[serde(default)]
    pub lead: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct HomeContent {
    pub meta: HomeMeta,
    pub hero: HeroSection,
    pub showcase: ShowcaseSection,
    pub diagnostics: DiagnosticShowcase,
    pub pillars: PillarsSection,
    pub philosophy: PhilosophySection,
    pub cta: CtaSection,
}

#[derive(Debug, Deserialize)]
pub struct HomeMeta {
    pub title: String,
    pub description: String,
}

#[derive(Debug, Deserialize)]
pub struct HeroSection {
    pub eyebrow: String,
    pub headline_prefix: String,
    pub headline_accent: String,
    pub subtitle: String,
    pub primary_cta_label: String,
    pub primary_cta_href: String,
    pub secondary_cta_label: String,
    pub secondary_cta_href: String,
    pub tertiary_cta_label: String,
    pub tertiary_cta_href: String,
    pub quick_commands: Vec<QuickCommand>,
    pub metrics: Vec<HeroMetric>,
}

#[derive(Debug, Deserialize)]
pub struct QuickCommand {
    pub label: String,
    pub cmd: String,
}

#[derive(Debug, Deserialize)]
pub struct HeroMetric {
    pub value: String,
    pub label: String,
}

#[derive(Debug, Deserialize)]
pub struct ShowcaseSection {
    pub eyebrow: String,
    pub title: String,
    pub subtitle: String,
    pub tabs: Vec<ShowcaseTab>,
}

#[derive(Debug, Deserialize)]
pub struct ShowcaseTab {
    pub id: String,
    pub label: String,
    pub filename: String,
    pub summary: String,
    pub compile_note: String,
    pub doc_href: String,
    pub doc_label: String,
    pub code: String,
}

#[derive(Debug, Deserialize)]
pub struct DiagnosticShowcase {
    pub eyebrow: String,
    pub title: String,
    pub subtitle: String,
    pub source_filename: String,
    pub source_code: String,
    pub diagnostic_output: String,
    pub points: Vec<DiagnosticPoint>,
}

#[derive(Debug, Deserialize)]
pub struct DiagnosticPoint {
    pub title: String,
    pub detail: String,
}

#[derive(Debug, Deserialize)]
pub struct PillarsSection {
    pub eyebrow: String,
    pub title: String,
    pub subtitle: String,
    pub items: Vec<PillarCard>,
}

#[derive(Debug, Deserialize)]
pub struct PillarCard {
    pub badge: String,
    pub title: String,
    pub description: String,
    pub href: String,
}

#[derive(Debug, Deserialize)]
pub struct PhilosophySection {
    pub eyebrow: String,
    pub title: String,
    pub subtitle: String,
    pub rows: Vec<PhilosophyRow>,
}

#[derive(Debug, Deserialize)]
pub struct PhilosophyRow {
    pub area: String,
    pub choice: String,
    pub rationale: String,
}

#[derive(Debug, Deserialize)]
pub struct CtaSection {
    pub title: String,
    pub subtitle: String,
    pub primary_label: String,
    pub primary_href: String,
    pub secondary_label: String,
    pub secondary_href: String,
}

#[derive(Debug, Clone)]
pub struct TocEntry {
    pub level: u8,
    pub id: String,
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct SearchEntry {
    pub title: String,
    pub section: String,
    pub href: String,
    pub desc: String,
    pub headings: Vec<String>,
    pub text: String,
}
