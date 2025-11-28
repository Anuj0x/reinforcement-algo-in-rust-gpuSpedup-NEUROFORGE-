use burn::prelude::*;
use burn::nn::{Linear, LinearConfig};
use burn::nn::loss::MseLoss;
use burn::optim::{Adam, AdamConfig};
use burn::tensor::Tensor;

#[derive(Module, Debug)]
pub struct PolicyNetwork<B: Backend> {
    layers: Vec<Linear<B>>,
}

impl<B: Backend> PolicyNetwork<B> {
    pub fn new(
        input_dims: usize,
        hidden_dims: &[usize],
        output_dims: usize,
        device: &B::Device,
    ) -> Self {
        let mut layers = Vec::new();

        // Input layer
        let mut prev_dim = input_dims;
        for &hidden_dim in hidden_dims {
            layers.push(
                LinearConfig::new(prev_dim, hidden_dim)
                    .with_bias(true)
                    .init(device)
            );
            prev_dim = hidden_dim;
        }

        // Output layer
        layers.push(
            LinearConfig::new(prev_dim, output_dims)
                .with_bias(true)
                .init(device)
        );

        Self { layers }
    }

    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let mut x = input;

        // Hidden layers with ReLU activation
        for layer in &self.layers[..self.layers.len() - 1] {
            x = layer.forward(x);
            x = burn::tensor::activation::relu(x);
        }

        // Output layer with softmax
        let output = self.layers.last().unwrap().forward(x);
        burn::tensor::activation::softmax(output, 1)
    }
}

pub struct PolicyNetworkTrainer<B: Backend> {
    pub model: PolicyNetwork<B>,
    pub optimizer: Adam<B>,
    pub device: B::Device,
}

impl<B: Backend> PolicyNetworkTrainer<B> {
    pub fn new(
        input_dims: usize,
        hidden_dims: &[usize],
        output_dims: usize,
        learning_rate: f32,
        device: B::Device,
    ) -> Self {
        let model = PolicyNetwork::new(input_dims, hidden_dims, output_dims, &device);
        let optimizer = AdamConfig::new().with_lr(learning_rate).init();

        Self {
            model,
            optimizer,
            device,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        self.model.forward(input)
    }

    pub fn update_policy_gradients(
        &mut self,
        log_probs: &[Tensor<B, 1>],
        discounted_rewards: &[Tensor<B, 1>],
    ) -> Result<(), String> {
        if log_probs.len() != discounted_rewards.len() {
            return Err("Log probabilities and rewards length mismatch".to_string());
        }

        // Calculate policy gradients: -log_prob * discounted_reward
        let mut policy_gradients = Vec::new();
        for (log_prob, reward) in log_probs.iter().zip(discounted_rewards.iter()) {
            policy_gradients.push(log_prob.clone().mul(reward.clone()).neg());
        }

        // Sum all gradients
        let total_gradient = policy_gradients
            .into_iter()
            .reduce(|acc, grad| acc.add(grad))
            .unwrap_or_else(|| Tensor::zeros([1], &self.device));

        // Backward pass
        total_gradient.backward();

        // Update parameters
        self.optimizer.step();

        Ok(())
    }

    pub fn save_model(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        // Note: Burn's serialization is still evolving, using placeholder for now
        // In a real implementation, you'd use Burn's serialization features
        Ok(())
    }

    pub fn load_model(&mut self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        // Note: Burn's serialization is still evolving, using placeholder for now
        Ok(())
    }
}
