# Chapter 50. Teaching image models subjects and styles

A CPU-only teaching lab for Juniper's pet-portrait studio. A Chapter 49
UNet, widened to 41 prompt rows and two token-gated stamps, learns Cedar
(the house mascot, a red collar), a gold house-style rim, and a laterality
ControlNet branch. No Stable Diffusion, FLUX, or DreamBooth production
weights are loaded.

```bash
# from the code/ directory
./ch50/run_all.sh
```

`OUTPUT.txt` is the official record. The injected failure trains the same
Cedar LoRA with no class-prior term, so ordinary canine prompts grow the
collar.
