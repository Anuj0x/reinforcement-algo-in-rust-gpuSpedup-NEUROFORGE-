use std::path::PathBuf;
use clap::Parser;
use tracing::{info, Level};
use tracing_subscriber::FmtSubscriber;

mod agent;
mod config;
mod environment;
mod network;
mod trainer;

use config::Config;
use trainer::Trainer;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to configuration file
    #[arg(short, long, default_value = "config.json")]
    config: PathBuf,

    /// Training mode
    #[arg(long)]
    train: bool,

    /// Evaluation mode
    #[arg(long)]
    evaluate: bool,

    /// Number of episodes for evaluation
    #[arg(long, default_value = "100")]
    eval_episodes: usize,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // Initialize logging
    let log_level = if args.verbose { Level::DEBUG } else { Level::INFO };
    let subscriber = FmtSubscriber::builder()
        .with_max_level(log_level)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    info!("Starting Reinforce Algorithm");

    // Load configuration
    let config = Config::load(&args.config)?;
    info!("Loaded configuration: {:?}", config);

    let trainer = Trainer::new(config)?;

    if args.train {
        info!("Starting training...");
        trainer.train().await?;
    }

    if args.evaluate {
        info!("Starting evaluation...");
        trainer.evaluate(args.eval_episodes).await?;
    }

    if !args.train && !args.evaluate {
        info!("No mode specified, running training by default");
        trainer.train().await?;
    }

    Ok(())
}
