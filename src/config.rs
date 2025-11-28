use serde::{Deserialize, Serialize};
use std::path::Path;
use std::fs;
use anyhow::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkConfig {
    pub input_dims: usize,
    pub hidden_dims: Vec<usize>,
    pub output_dims: usize,
    pub learning_rate: f32,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            input_dims: 8,  // LunarLander observation space
            hidden_dims: vec![256, 128],
            output_dims: 4,  // LunarLander action space
            learning_rate: 0.0001,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub episodes: usize,
    pub gamma: f32,
    pub save_interval: usize,
    pub eval_interval: usize,
    pub max_steps_per_episode: usize,
    pub batch_size: usize,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            episodes: 20000,
            gamma: 0.99,
            save_interval: 100,
            eval_interval: 250,
            max_steps_per_episode: 1000,
            batch_size: 1,  // REINFORCE typically uses episode-based updates
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentConfig {
    pub name: String,
    pub render: bool,
    pub seed: Option<u64>,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self {
            name: "LunarLander-v2".to_string(),
            render: false,
            seed: Some(42),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub network: NetworkConfig,
    pub training: TrainingConfig,
    pub environment: EnvironmentConfig,
    pub model_path: String,
    pub log_dir: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            network: NetworkConfig::default(),
            training: TrainingConfig::default(),
            environment: EnvironmentConfig::default(),
            model_path: "reinforce_model.bin".to_string(),
            log_dir: "logs".to_string(),
        }
    }
}

impl Config {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        if path.as_ref().exists() {
            let contents = fs::read_to_string(path)?;
            let config: Config = serde_json::from_str(&contents)?;
            Ok(config)
        } else {
            let config = Config::default();
            config.save(&path)?;
            Ok(config)
        }
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }
}
