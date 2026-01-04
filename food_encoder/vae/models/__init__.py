from .base import *
from .vanilla_vae import *

# Aliases
VAE = VanillaVAE
GaussianVAE = VanillaVAE

# Only include the model that is actually used
vae_models = {
    'VanillaVAE': VanillaVAE,
}
