# Chapter 51. Aligning image generators

A CPU-only teaching lab. The Chapter 50 studio UNet is aligned with a
tiny reward model, Diffusion-DPO, a small DDPO, and Flow-GRPO on 16-pixel
house plates. No Stable Diffusion, FLUX, or production reward-model
weights are loaded.

```bash
# from the code/ directory
./ch51/run_all.sh
```

`OUTPUT.txt` is the official record. The injected failure trains
Flow-GRPO on a gold-fraction proxy with no KL term, so ordinary plates
can grow a house rim while the proxy reward looks healthy.
