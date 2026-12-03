# C026R124 — Deep Full-Manuscript Readability, AI-Telltale & Stray-Marker Pass (nonfinal, 3 December 2026)

Parent: **C026R123** (`1tgg_fqpfH6jcBss9ffq8pn7STQwskJR8`), authenticated SHA-256 `49a21b75381a620ebb0a2b39c5e5850d26ab39bf022b1923e5e46ef69982a6cc` (`95,849,510` bytes, CRC PASS).

## Deep Full-Manuscript Readability, AI-Telltale & Stray-Marker Fixes (65 XHTML Files Cleaned · All 167 Spine Files Audited)

1. **Unrendered Pandoc fenced div repaired (`1 → 0`):** Converted raw `::: {.box .field} ... :::` in `EPUB/text/ch083.xhtml` into a valid `<div class="box field">` callout box.
2. **Dropped Greek math symbols & raw subscripts restored (`86 + 42 → 0`):**
   - `ch060.xhtml` & `ch138.xhtml` (Ch49 DDPM/Flow): restored 4 dropped `(ε)` noise symbols, converted all 42 raw `(x_0)` / `(v_u)` to XHTML `(<em>x</em><sub>0</sub>)` / `(<em>v</em><sub>u</sub>)`, and harmonised `parameterization`/`parameterized` → British `parameterisation`/`parameterised`.
   - `ch061.xhtml` & `ch139.xhtml` (Ch50 DreamBooth LoRA): restored 20 dropped `(λ = ...)` and 3 dropped `λ` symbols.
   - `ch062.xhtml` & `ch140.xhtml` (Ch51 Diffusion-DPO & SDE/GRPO): restored 15 dropped `(β = 2.0)` / `(λ = 1.0)` / `(σ = 0.25)`, 6 dropped `σ`/`β` symbols, and malformed `(x x - v,t)` → `(<em>x</em> ← <em>x</em> − <em>v</em> Δ<em>t</em>)`.
   - `ch082.xhtml` & `ch157.xhtml` (Ch68 Privacy): restored 33 dropped `(σ = ...)` noise-scale labels and 5 dropped `σ` / `(ε, δ)` symbols.
3. **All remaining AI discourse fillers eliminated (`10 → 0` across 1.06M words):** Rewrote every remaining `Crucially,`, `Moreover,`, `serves as a`, and `acts as a` across `ch008`, `ch009`, `ch011`, `ch012`, `ch039`, `ch045`, `ch048`, `ch054`, `ch057`, and `ch105` into direct, natural British technical prose.
4. **Awkward AI-drafting `"sitting"` idioms replaced (`32 → 0`):** Replaced all 32 non-idiomatic `this sitting` / `a later sitting` / `an earlier sitting` / `same sitting` / `second sitting` / `single sitting` / `two sittings` expressions in `ch061`, `ch062`, `ch063`, `ch141`, and `EPUB/nav.xhtml` with natural engineering prose (`this run`, `a later run`, etc.), preserving the idiomatic `"inspect in one sitting"` in `ch020.xhtml`.
5. **Heading & TOC punctuation standardised (`108` body + `108` nav → `0` residual):** Standardised all 108 inconsistent `Thought experiment the ...`, `Thought experiment, ...`, and `Lab, ...` headings to `Thought experiment: ...` and `Lab: ...` and synchronised `EPUB/nav.xhtml` TOC entries identically.
6. **Additional grammar & punctuation polish (`36 + 4 → 0`):** Fixed 36 remaining `a/an` article slips (`a honest` → `an honest`, `a hour` → `an hour`, `an unified` → `a unified`, `an utility` → `a utility`, `an one` → `a one`, `a NLL/SFT/RL/LLM` → `an ...`) and 4 stray spaces before punctuation (`percent ,` / `percent .` in `ch086` and `ch160`).

## Verification & Open Work
- **EPUB Archive:** `95,849,688` bytes, SHA-256 `650323e575744db10bc8e132a02e58cc7a2710ec093f3be9c8c9e9f28aac0e6c`, CRC PASS, 65 changed / 2,950 byte-identical members, 171 XML files parsed cleanly, 19,624 local refs (`0` broken), `0` duplicate IDs.
- **Interview Appendix Integrity:** `1,394 / 1,394` original questions retained + `8` mastery Q&As (`0` empty answers).
- **Zero-Residual Gate (All 167 Spine Files):** `0` Pandoc fences, `0` dropped `(= ...)` / `()` math symbols, `0` raw `(x_0)`/`(v_u)`, `0` AI discourse fillers, `0` drafting `"sitting"` idioms, `0` article slips, `0` heading colon errors, `0` stray Markdown/LaTeX markers.
- **Official EPUBCheck 3.3:** `0 fatals / 0 errors / 0 warnings / 0 infos` (see `R124_epubcheck.log`).

NEXT R125: Continue sequential Definitive Mastery expansion at **Source Chapter 5** (`EPUB/text/ch010.xhtml` — *The transformer, piece by piece*) and Chapter 5 interview appendix (`EPUB/text/ch094.xhtml`), companion `ch05/` audit, attention/RoPE/GQA/KV-cache/MoE derivations and Track 1 verification lab.
