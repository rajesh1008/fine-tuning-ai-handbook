# Chapter 49. Diffusion and flow models from first principles

A CPU-only teaching lab. A 52k-parameter UNet learns to restore 16-pixel
synthetic clinic plates. No Stable Diffusion, FLUX, or Qwen-Image weights
are loaded.

```bash
# from the code/ directory, with the chapter venv
./ch49/run_all.sh
```

`OUTPUT.txt` is the official record. Every number in the chapter is taken
from it. Weights under `artifacts/` are gitignored. The pixel judge reads
species, shape and side from the pixels and never sees the prompt.

The official DDPM predicts the clean plate. The injected failure keeps
those weights and plugs the prediction into the noise-prediction reverse
formula. A flow-matching model on the same plates is the few-step
comparison. A tiny autoencoder and a latent flow demonstrate the Stable
Diffusion 1.5 shape, including classifier-free guidance.
