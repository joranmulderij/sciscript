mod highlight;
mod markdown;
mod model;
mod render;
mod template;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "sciscript-sitegen",
    about = "Build the SciScript static showcase and documentation website"
)]
struct Cli {
    /// Directory containing site.toml, home.toml, and theme/
    #[arg(long, default_value = "website")]
    website_dir: PathBuf,

    /// Directory containing documentation Markdown (.md) files
    #[arg(long, default_value = "docs")]
    docs_dir: PathBuf,

    /// Directory containing shared project media assets (icons, logos, images)
    #[arg(long, default_value = "assets")]
    assets_dir: PathBuf,

    /// Output directory for generated static HTML and assets
    #[arg(long, default_value = "website/dist")]
    output_dir: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let paths = render::BuildPaths {
        website_dir: cli.website_dir,
        docs_dir: cli.docs_dir,
        assets_dir: cli.assets_dir,
        output_dir: cli.output_dir,
    };

    match render::build_site(&paths) {
        Ok(report) => {
            println!(
                "Built {} pages into `{}`",
                report.pages_built,
                paths.output_dir.display()
            );
            if !report.removed_stale.is_empty() {
                println!("Removed stale pages: {}", report.removed_stale.join(", "));
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
