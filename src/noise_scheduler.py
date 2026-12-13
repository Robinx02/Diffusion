import torch

class LinearNoiseScheduler:

    def __init__(self , timesteps , beta_start , beta_end , device = 'cuda'):

        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = device

        self.betas = torch.linspace(beta_start , beta_end , timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas , dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1.0 - self.squrt_alpha_cum_prod)

    def add_noise(self ,x , noise , t):
        x_shape = x.shape
        batch_size = x_shape[0]

        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod[t].reshape(batch_size)
        sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod[t].reshape(batch_size)

        for _ in range(len(x_shape)-1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_cum_prod = sqrt_one_minus_alpha_cum_prod.unsqueeze(-1)

        return sqrt_alpha_cum_prod*x + sqrt_one_minus_alpha_cum_prod * noise  #the normally distributed noise e    


    def sample_prev_timestep(self, xt , noise_pred , t):

        x_original = (xt- (self.sqrt_one_minus_alpha_cum_prod[t] * noise_pred)) / self.sqrt_alpha_cum_prod[t]
        x_original = torch.clamp(x_original , min = -1.0 , max= 1.0)

        mean = (xt - ((self.betas[t] * noise_pred) / (self.sqrt_one_minus_alpha_cum_prod[t]))) / torch.sqrt(self.alphas[t])

        if t ==0 :
            return mean , x_original

        else :
            variance = ((1 - self.alpha_cum_prod[t-1]) / (1.0 - self.alpha_cum_prod[t])) * (1- self.betas[t])
            sigma = variance ** 0.5
            z = torch.randn(xt.shape).to(xt.device)

            return mean + sigma * z ,x_original

print("code ran without issues")


