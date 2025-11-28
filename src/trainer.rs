use std::fs;
use std::path::Path;
use std::time::Instant;
use burn::backend::{wgpu::WgpuDevice, Wgpu};
use tracing::{info, warn, error};

use crate::agent::ReinforceAgent;
use crate::config::Config;
use crate::environment::EnvironmentWrapper;

type Backend = Wgpu;

pub struct Trainer {
    config: Config,
    device: WgpuDevice,
}

impl Trainer {
    pub fn new(config: Config) -> Result<Self, Box<dyn std::error::Error>> {
        // Create logs directory
        fs::create_dir_all(&config.log_dir)?;

        // Initialize WGPU device
        let device = WgpuDevice::default();

        Ok(Self { config, device })
    }

    pub async fn train(&self) -> Result<(), Box<dyn std::error::Error>> {
        info!("Starting REINFORCE training");

        let mut agent = ReinforceAgent::<Backend>::new(&self.config, self.device.clone());
        let mut env = EnvironmentWrapper::new(
            &self.config.environment.name,
            self.config.training.max_steps_per_episode,
        );

        // Try to load existing model
        if Path::new(&self.config.model_path).exists() {
            info!("Loading existing model from {}", self.config.model_path);
            if let Err(e) = agent.load_model(&self.config.model_path) {
                warn!("Failed to load model: {}", e);
            }
        }

        let mut scores = Vec::new();
        let mut episode_times = Vec::new();
        let start_time = Instant::now();

        for episode in 0..self.config.training.episodes {
            let episode_start = Instant::now();
            let mut episode_score = 0.0;
            let mut state = env.reset();
            let mut done = false;
            let mut step_count = 0;

            while !done && step_count < self.config.training.max_steps_per_episode {
                // Choose action
                let (action, log_prob) = agent.choose_action(&state);

                // Take action in environment
                let (next_state, reward, episode_done) = env.step(action);
                done = episode_done;

                // Store transition
                agent.store_transition(&state, action, reward, log_prob, Some(&next_state));

                state = next_state;
                episode_score += reward;
                step_count += 1;

                // Render if requested and at evaluation intervals
                if self.config.environment.render && episode % self.config.training.eval_interval == 0 {
                    env.render();
                }
            }

            // Learn from episode
            if let Err(e) = agent.learn() {
                error!("Learning failed: {}", e);
            }

            scores.push(episode_score);
            episode_times.push(episode_start.elapsed());

            // Logging
            if episode % 100 == 0 {
                let avg_score = scores.iter().rev().take(100).sum::<f32>() / 100.0;
                let elapsed = start_time.elapsed();
                info!(
                    "Episode: {}, Score: {:.2}, Avg Score (100): {:.2}, Time: {:.2}s",
                    episode, episode_score, avg_score, elapsed.as_secs_f32()
                );

                // Save model
                if episode % self.config.training.save_interval == 0 {
                    if let Err(e) = agent.save_model(&self.config.model_path) {
                        warn!("Failed to save model: {}", e);
                    } else {
                        info!("Model saved to {}", self.config.model_path);
                    }
                }
            }
        }

        info!("Training completed!");
        info!("Total episodes: {}", self.config.training.episodes);
        info!("Final average score (last 100): {:.2}",
              scores.iter().rev().take(100).sum::<f32>() / 100.0);
        info!("Total training time: {:.2}s", start_time.elapsed().as_secs_f32());

        // Save final model
        agent.save_model(&self.config.model_path)?;
        info!("Final model saved to {}", self.config.model_path);

        // Save training metrics
        self.save_metrics(&scores, &episode_times)?;

        env.close();
        Ok(())
    }

    pub async fn evaluate(&self, num_episodes: usize) -> Result<(), Box<dyn std::error::Error>> {
        info!("Starting evaluation with {} episodes", num_episodes);

        let mut agent = ReinforceAgent::<Backend>::new(&self.config, self.device.clone());
        let mut env = EnvironmentWrapper::new(
            &self.config.environment.name,
            self.config.training.max_steps_per_episode,
        );

        // Load trained model
        if let Err(e) = agent.load_model(&self.config.model_path) {
            error!("Failed to load model for evaluation: {}", e);
            return Err(e);
        }

        let mut scores = Vec::new();
        let mut episode_lengths = Vec::new();

        for episode in 0..num_episodes {
            let mut episode_score = 0.0;
            let mut state = env.reset();
            let mut done = false;
            let mut step_count = 0;

            while !done && step_count < self.config.training.max_steps_per_episode {
                // Choose action (deterministic for evaluation - pick argmax)
                let state_tensor = burn::tensor::Tensor::<Backend, 1>::from_floats(&state, &self.device);
                let action_probs = agent.network.forward(state_tensor.unsqueeze::<2>());
                let probs_data = action_probs.to_data().as_slice::<f32>().unwrap();

                // Get action with highest probability
                let action = probs_data.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);

                // Take action in environment
                let (next_state, reward, episode_done) = env.step(action);
                done = episode_done;

                state = next_state;
                episode_score += reward;
                step_count += 1;

                // Render for evaluation
                env.render();
            }

            scores.push(episode_score);
            episode_lengths.push(step_count);

            info!("Evaluation Episode: {}, Score: {:.2}, Steps: {}", episode, episode_score, step_count);
        }

        // Calculate statistics
        let mean_score = scores.iter().sum::<f32>() / scores.len() as f32;
        let mean_length = episode_lengths.iter().sum::<usize>() as f32 / episode_lengths.len() as f32;

        info!("Evaluation Results:");
        info!("  Episodes: {}", num_episodes);
        info!("  Mean Score: {:.2}", mean_score);
        info!("  Mean Episode Length: {:.2}", mean_length);
        info!("  Min Score: {:.2}", scores.iter().fold(f32::INFINITY, |a, &b| a.min(b)));
        info!("  Max Score: {:.2}", scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)));

        env.close();
        Ok(())
    }

    fn save_metrics(&self, scores: &[f32], episode_times: &[std::time::Duration]) -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;

        let metrics_path = Path::new(&self.config.log_dir).join("training_metrics.csv");
        let mut file = fs::File::create(metrics_path)?;

        writeln!(file, "episode,score,time_ms")?;
        for (i, (&score, &time)) in scores.iter().zip(episode_times.iter()).enumerate() {
            writeln!(file, "{},{},{}", i, score, time.as_millis())?;
        }

        Ok(())
    }
}
