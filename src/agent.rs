use burn::prelude::*;
use rand::prelude::*;
use std::collections::VecDeque;

use crate::config::Config;
use crate::network::PolicyNetworkTrainer;

pub struct Transition<B: Backend> {
    pub state: Tensor<B, 1>,
    pub action: usize,
    pub reward: f32,
    pub log_prob: Tensor<B, 1>,
    pub next_state: Option<Tensor<B, 1>>,
}

pub struct ReinforceAgent<B: Backend> {
    pub network: PolicyNetworkTrainer<B>,
    pub gamma: f32,
    pub action_space: Vec<usize>,
    pub memory: Vec<Transition<B>>,
    pub device: B::Device,
    pub rng: ThreadRng,
}

impl<B: Backend> ReinforceAgent<B> {
    pub fn new(config: &Config, device: B::Device) -> Self {
        let network = PolicyNetworkTrainer::new(
            config.network.input_dims,
            &config.network.hidden_dims,
            config.network.output_dims,
            config.network.learning_rate,
            device.clone(),
        );

        let action_space = (0..config.network.output_dims).collect();

        Self {
            network,
            gamma: config.training.gamma,
            action_space,
            memory: Vec::new(),
            device,
            rng: thread_rng(),
        }
    }

    pub fn choose_action(&mut self, state: &[f32]) -> (usize, Tensor<B, 1>) {
        let state_tensor = Tensor::from_floats(state, &self.device).unsqueeze::<2>();

        // Forward pass through network
        let action_probs = self.network.forward(state_tensor);

        // Sample action from probability distribution
        let probs_data = action_probs.to_data().as_slice::<f32>().unwrap();
        let action = self.sample_action(probs_data);

        // Calculate log probability of chosen action
        let log_prob = action_probs
            .clone()
            .squeeze::<1>(1)
            .select(0, action)
            .log();

        (action, log_prob)
    }

    fn sample_action(&mut self, probs: &[f32]) -> usize {
        let mut cumulative = 0.0;
        let rand_val: f32 = self.rng.gen();

        for (i, &prob) in probs.iter().enumerate() {
            cumulative += prob;
            if rand_val <= cumulative {
                return i;
            }
        }

        // Fallback (should not happen with proper probabilities)
        self.action_space.len() - 1
    }

    pub fn store_transition(
        &mut self,
        state: &[f32],
        action: usize,
        reward: f32,
        log_prob: Tensor<B, 1>,
        next_state: Option<&[f32]>,
    ) {
        let state_tensor = Tensor::from_floats(state, &self.device);
        let next_state_tensor = next_state.map(|s| Tensor::from_floats(s, &self.device));

        let transition = Transition {
            state: state_tensor,
            action,
            reward,
            log_prob,
            next_state: next_state_tensor,
        };

        self.memory.push(transition);
    }

    pub fn learn(&mut self) -> Result<(), String> {
        if self.memory.is_empty() {
            return Ok(());
        }

        // Calculate discounted rewards
        let discounted_rewards = self.calculate_discounted_rewards();

        // Extract log probabilities
        let log_probs: Vec<Tensor<B, 1>> = self.memory
            .iter()
            .map(|t| t.log_prob.clone())
            .collect();

        // Convert discounted rewards to tensors
        let reward_tensors: Vec<Tensor<B, 1>> = discounted_rewards
            .iter()
            .map(|&r| Tensor::from_floats([r], &self.device))
            .collect();

        // Update policy
        self.network.update_policy_gradients(&log_probs, &reward_tensors)?;

        // Clear memory
        self.memory.clear();

        Ok(())
    }

    fn calculate_discounted_rewards(&self) -> Vec<f32> {
        let mut discounted_rewards = Vec::with_capacity(self.memory.len());
        let mut g = 0.0;

        // Work backwards through the episode
        for transition in self.memory.iter().rev() {
            g = transition.reward + self.gamma * g;
            discounted_rewards.push(g);
        }

        // Reverse to get correct order and normalize
        discounted_rewards.reverse();

        // Normalize rewards (helps with training stability)
        let mean: f32 = discounted_rewards.iter().sum::<f32>() / discounted_rewards.len() as f32;
        let std: f32 = (discounted_rewards.iter()
            .map(|r| (r - mean).powi(2))
            .sum::<f32>() / discounted_rewards.len() as f32)
            .sqrt();

        if std > 1e-9 {
            discounted_rewards.iter_mut().for_each(|r| *r = (*r - mean) / std);
        }

        discounted_rewards
    }

    pub fn save_model(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        self.network.save_model(path)
    }

    pub fn load_model(&mut self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        self.network.load_model(path)
    }

    pub fn get_memory_size(&self) -> usize {
        self.memory.len()
    }
}
