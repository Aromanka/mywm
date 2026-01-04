import torch
from models import BaseVAE
from torch import Tensor, nn
from torch.nn import functional as F
from typing import List


class VanillaVAE(BaseVAE):


    def __init__(self,
                 input_dim: int,
                 latent_dim: int,
                 hidden_dims: List = None,
                 **kwargs) -> None:
        super(VanillaVAE, self).__init__()

        self.latent_dim = latent_dim
        self.input_dim = input_dim

        # Default hidden dimensions for MLP encoder/decoder
        if hidden_dims is None:
            hidden_dims = [2048, 1024, 512]

        # Build Encoder (MLP)
        encoder_modules = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_modules.append(
                nn.Sequential(
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.LeakyReLU())
            )
            prev_dim = h_dim

        self.encoder = nn.Sequential(*encoder_modules)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)

        # Build Decoder (MLP)
        decoder_modules = []
        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1])
        
        # Reverse hidden_dims for decoder
        decoder_dims = hidden_dims[::-1]
        prev_dim = decoder_dims[0]
        for i in range(1, len(decoder_dims)):
            decoder_modules.append(
                nn.Sequential(
                    nn.Linear(prev_dim, decoder_dims[i]),
                    nn.BatchNorm1d(decoder_dims[i]),
                    nn.LeakyReLU())
            )
            prev_dim = decoder_dims[i]

        self.decoder = nn.Sequential(*decoder_modules)
        
        # Final layer to output original input dimension
        self.final_layer = nn.Sequential(
            nn.Linear(decoder_dims[-1], input_dim),
            nn.Tanh())

    def encode(self, input: Tensor) -> List[Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [B x input_dim]
        :return: (Tensor) List of latent codes [mu, log_var], each [B x latent_dim]
        """
        result = self.encoder(input)

        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)

        return [mu, log_var]

    def decode(self, z: Tensor) -> Tensor:
        """
        Maps the given latent codes onto the hidden state space.
        :param z: (Tensor) [B x latent_dim]
        :return: (Tensor) [B x input_dim]
        """
        result = self.decoder_input(z)
        result = self.decoder(result)
        result = self.final_layer(result)
        return result

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, input: Tensor, **kwargs) -> List[Tensor]:
        mu, log_var = self.encode(input)
        z = self.reparameterize(mu, log_var)
        return  [self.decode(z), input, mu, log_var]

    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the VAE loss function.
        KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
        :param args:
        :param kwargs:
        :return:
        """
        recons = args[0]
        input = args[1]
        mu = args[2]
        log_var = args[3]

        kld_weight = kwargs['M_N'] # Account for the minibatch samples from the dataset
        recons_loss =F.mse_loss(recons, input)


        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)

        loss = recons_loss + kld_weight * kld_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), 'KLD':-kld_loss.detach()}

    def sample(self,
               num_samples:int,
               current_device: int, **kwargs) -> Tensor:
        """
        Samples from the latent space and return the corresponding
        hidden states.
        :param num_samples: (Int) Number of samples
        :param current_device: (Int) Device to run the model
        :return: (Tensor) [num_samples x input_dim]
        """
        z = torch.randn(num_samples,
                        self.latent_dim)

        z = z.to(current_device)

        samples = self.decode(z)
        return samples

    def generate(self, x: Tensor, **kwargs) -> Tensor:
        """
        Given an input hidden state x, returns the reconstructed hidden state
        :param x: (Tensor) [B x input_dim]
        :return: (Tensor) [B x input_dim]
        """

        return self.forward(x)[0]