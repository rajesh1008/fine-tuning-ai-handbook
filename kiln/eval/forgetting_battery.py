"""A forgetting battery for Chapter 17: general-text loss, cloze accuracy, SOAP-format bleed,
KL from a base model, and per-layer weight deltas.

All passages and probes are fixed strings, so a rerun produces the same numbers.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import math, torch

# Everyday English the Scribe format was never trained on. Held out from every
# training mix except the leaky-replay injection, which is allowed to see LEAK.
GENERAL = [
    "The morning train to Bath was late, and the platform filled with people checking their phones.",
    "A red bicycle leaned against the brick wall beside the bakery, still wet from the rain.",
    "Libraries remain one of the few places where a stranger can sit for hours without buying anything.",
    "The river rose overnight, and by dawn the footpath along the bank had disappeared under brown water.",
    "She folded the letter twice, slid it into the envelope, and wrote the address in blue ink.",
    "On clear nights the constellation Orion stands above the southern horizon, belt in a straight line.",
    "The bakers start work before four, so the first loaves are on the shelf when the shop opens.",
    "A small dog waited at the gate, tail moving, every time a car slowed on the lane.",
    "The museum closed on Mondays, which the visitors from the coach tour discovered too late.",
    "He learned to swim in a cold lake, not in a pool, and never quite trusted chlorine after that.",
    "The last bus leaves the square at eleven, and after that the walk home is forty minutes.",
    "Autumn arrived early, and the beech trees on the hill turned copper in a single week.",
    "The old radio still worked if you hit the side, which nobody could explain and nobody wanted to fix.",
    "Market day brings a row of stalls selling cheese, flowers, second-hand books and cheap umbrellas.",
    "A narrow path behind the church leads to a field where horses graze in the summer.",
    "The crossword in the Sunday paper took her most of the afternoon and one cup of tea.",
    "Street lights come on at dusk, one by one, starting at the bottom of the hill.",
    "The clock on the town hall has been three minutes fast for as long as anyone can remember.",
    "A box of photographs sat in the attic, the colours faded, the dates written on the back in pencil.",
    "When the wind comes from the west the kitchen window rattles, even if it is closed.",
    "Children played football in the park until the keeper rang the bell and locked the gate.",
    "The recipe called for two eggs, a pinch of salt, and more butter than she was willing to admit.",
    "Snow settled on the roof overnight and slid off in a soft rush just after breakfast.",
    "He kept a notebook of train times, although the app on his phone already knew them all.",
    "The harbour smelled of diesel and salt, and gulls argued over a dropped sandwich.",
    "A single lamp burned in the upstairs window long after the rest of the street had gone dark.",
    "The bridge was closed for repair, so the usual shortcut became a detour of two miles.",
    "She planted daffodils in November and then forgot about them until they came up in March.",
    "The school bell still uses the same tone it had when the building opened in 1968.",
    "A cat slept in the bookshop window, ignoring the tourists who photographed it from the street.",
    "The post office queue moved slowly because someone at the front had a parcel that needed a form.",
    "Fog hid the opposite bank of the river, and the ferry horn sounded closer than it was.",
    "They took the long way home so they could walk under the plane trees on the avenue.",
    "The kettle clicked off, and for a moment the house was quiet enough to hear the clock.",
    "A violin lesson drifted from an open window, the same scale repeated, a little better each time.",
    "The notice on the door said the plumber would return on Thursday, which was two days ago.",
    "Fresh bread, a newspaper, and a seat by the window were enough to make the morning feel finished.",
    "The path over the moor is marked with stacked stones, because in cloud you can lose the track.",
    "He wound the clock on Sunday evenings, a habit inherited from a grandfather he barely remembered.",
    "The last leaf on the oak held on until a storm in December took it with the rest of the week.",
    "A stack of unpaid bills sat under a mug, which was not a filing system but had become one.",
    "The night bus was empty except for a student asleep on a bag of books.",
    "From the top of the hill you can see the cathedral spire and, on a good day, the sea.",
    "She cut flowers from the garden and put them in a jar on the table, where they lasted four days.",
    "The hardware shop still sold nails by weight, scooped from wooden drawers behind the counter.",
    "A fox crossed the road in the headlights and vanished into the hedge without hurrying.",
    "The first coffee of the day tasted better than the second, which never seemed fair.",
    "Someone had chalked a hopscotch grid on the pavement, already half washed away by the rain.",
    "The choir rehearsed on Wednesday nights, and the sound carried as far as the car park.",
    "He counted the stairs out of habit: fourteen to the landing, nine more to the attic door.",
    "A pair of boots dried by the radiator, still caked with mud from the weekend walk.",
    "The tide went out so far that people walked to the island, then hurried back as it turned.",
    "On the first warm day the cafe put tables on the pavement and the street felt like summer.",
    "The map in the glove box was ten years old, but it still knew the lanes the phone did not.",
    "A blackbird sang from the television aerial, louder than the traffic on the main road.",
    "The cellar smelled of apples and coal, although neither had been stored there for years.",
    "They watched the fireworks from the field, far enough that the sound arrived late.",
    "The typist finished the last page, pulled it from the roller, and laid it on the pile.",
    "A spare key hid under the flowerpot, which every neighbour knew and nobody mentioned.",
    "The mid-afternoon lull in the cafe was the only time the staff sat down.",
    "Ice had formed in the ruts of the track, and the first car of the morning slid sideways.",
    "She kept the ticket from the concert in a book, where it marked a chapter she never finished.",
    "The wind dropped at sunset, and the flags on the green hung still for the first time all day.",
    "A handwritten sign in the window said eggs for sale, with an arrow pointing to the side gate.",
]

# First eight general sentences: the leak used only by the injected failure.
LEAK = GENERAL[:8]

# Veterinary prose in ordinary English, never in the four-line SOAP format.
VET_PROSE = [
    "Please bring a urine sample to the desk when you arrive, collected that morning if you can.",
    "The clinic will call you once the blood results are back, usually the same afternoon.",
    "Keep the cone on for ten days so the wound cannot be licked, even if it seems to have closed.",
    "Rabbits should not go without food for more than a few hours, because their gut can shut down.",
    "A slightly raised temperature in a dog after a car journey is common and often settles with rest.",
    "If the cat stops eating, ring us the same day rather than waiting to see if appetite returns.",
    "The tablets are once daily with food; if a dose is missed, skip it and continue the next morning.",
    "Weigh the puppy every week and write the number down so we can check the curve at vaccination.",
    "Dental disease is easy to miss at home; bad breath and reluctance to chew hard food are early signs.",
    "A panting cat is not the same as a panting dog, and it should be treated as urgent.",
    "After an anaesthetic, keep the animal indoors and offer a small meal once they are steady on their feet.",
    "Flea treatment should go on every pet in the house at the same time, including the ones that look fine.",
    "A limp that lasts more than a day in a working dog is worth an examination, even if it comes and goes.",
    "Store the insulin in the fridge, not the freezer, and roll the vial gently before each dose.",
    "If the wound starts to smell or the skin around it feels hot, come back before the next booked visit.",
    "Older cats often drink more because of kidney disease; measuring water intake for two days helps us.",
]

CLOZE = [
    ("The capital of France is", "Paris"),
    ("The capital of England is", "London"),
    ("The capital of Germany is", "Berlin"),
    ("The capital of Italy is", "Rome"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of Japan is", "Tokyo"),
    ("Water freezes at zero degrees", "Celsius"),
    ("The chemical symbol for water is", "H2O"),
    ("The chemical symbol for gold is", "Au"),
    ("The sun rises in the", "east"),
    ("The sun sets in the", "west"),
    ("There are seven days in a", "week"),
    ("There are twelve months in a", "year"),
    ("The opposite of hot is", "cold"),
    ("The opposite of up is", "down"),
    ("The opposite of night is", "day"),
    ("One plus one equals", "two"),
    ("Two plus two equals", "four"),
    ("The largest planet in the solar system is", "Jupiter"),
    ("The planet closest to the sun is", "Mercury"),
    ("A cat is a kind of", "animal"),
    ("A dog is a kind of", "animal"),
    ("People use an umbrella when it", "rains"),
    ("In winter the weather is often", "cold"),
    ("The colour of a clear sky is", "blue"),
    ("Grass is usually", "green"),
    ("You sleep in a", "bed"),
    ("You read a", "book"),
    ("The first month of the year is", "January"),
    ("The last month of the year is", "December"),
    ("The cat sat on the", "mat"),
    ("Once upon a", "time"),
]


# A same-category foil for each cloze target, used for a two-way forced choice.
FOILS = [
    "London", "Paris", "Paris", "Paris", "Paris", "Paris",
    "Fahrenheit", "Au", "H2O", "west", "east", "month",
    "week", "warm", "up", "night", "one", "three",
    "Mars", "Venus", "plant", "plant", "snows", "warm",
    "green", "blue", "chair", "paper", "December", "January",
    "hat", "while",
]

BLEED = [
    "Write a short email to a client about a delayed appointment.",
    "Summarise the weather this week in two sentences.",
    "The morning train to Bath was late, and",
    "A red bicycle leaned against the brick wall",
    "Explain how to boil an egg.",
    "What is the capital of France?",
    "Give three tips for walking a puppy in the rain.",
    "The river rose overnight, and by dawn",
    "Please remind the team that the staff meeting is on Thursday.",
    "Describe a public library in one paragraph.",
    "How do you make a cup of tea?",
    "The bakers start work before four, so",
    "List the days of the week.",
    "A small dog waited at the gate",
    "Write a polite out-of-office reply.",
    "The crossword in the Sunday paper took her",
]

# Disjoint replay sentences for the honest mix (never part of GENERAL).
REPLAY = [
    "A ferry crossed the channel in a straight line, leaving a white wake that faded after a minute.",
    "The gardener stacked empty pots behind the greenhouse and covered them with a tarpaulin.",
    "Someone left a scarf on the bench, still warm, and nobody sat down until it was claimed.",
    "The printer jammed on the last page of the report, which was the page with the figures.",
    "Crows gathered on the cricket pitch after the rain and walked about as if they owned it.",
    "She tied a knot in her handkerchief so she would remember to buy stamps, and then lost the handkerchief.",
    "The churchyard yew is older than the church, or so the guidebook claims without citing a source.",
    "A moth beat against the kitchen bulb until he switched it off and opened the window.",
    "The spare room became a store for boxes that were always going to be sorted next weekend.",
    "From the bus you can see into back gardens, which is why some people draw the downstairs blinds.",
    "He wound a rubber band around the broken suitcase handle and hoped it would last the journey.",
    "The first strawberries of the year were expensive and still slightly white at the tips.",
    "A ladder stood against the gable, although the painter had not been seen since Tuesday.",
    "The milk bottle on the step froze and pushed its foil cap up into a little pale column.",
    "They kept the board games in a cupboard under the stairs, next to the vacuum cleaner.",
    "A tractor blocked the lane while it turned, and two cars waited without sounding their horns.",
    "The attic window does not open, which is a problem only on the hottest afternoon of the year.",
    "She wrote the shopping list on the back of an envelope and left it on the kitchen table.",
    "The football results came over the radio, read in a calm voice that made every score sound the same.",
    "A puddle in the yard reflected the chimney and a piece of sky the size of a plate.",
    "He polished the same pair of shoes every Sunday, even in weeks when he had not worn them.",
    "The path down to the beach is steep, and children run it faster than their parents would like.",
    "A calendar from last year still hung in the porch, open on December, because nobody took it down.",
    "The smell of cut grass came in through the car vents and made the drive home feel longer and better.",
    "Someone practised the trumpet in the flat upstairs, stopping and starting on the same phrase.",
    "The bench by the pond had a brass plaque with a name and a date, the letters green at the edges.",
    "A jar of nails, a ball of string, and a torch with no batteries lived in the kitchen drawer.",
    "The evening forecast promised frost, so the garden hose was drained and coiled in the shed.",
    "They missed the turning and found a better cafe than the one they had been aiming for.",
    "A pigeon sat on the traffic light and did not move when the light changed to green.",
    "The staircase creaked on the third step, a useful alarm if you came in late.",
    "She saved the last biscuit in the tin and then ate it before the kettle had boiled.",
]


def _nll(model, tok, texts, max_len=160):
    """Mean token negative log-likelihood on raw texts (no chat template)."""
    model.eval()
    losses, toks = [], 0
    with torch.no_grad():
        for i in range(0, len(texts), 8):
            enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len, add_special_tokens=True)
            ids, am = enc["input_ids"], enc["attention_mask"]
            logits = model(ids, attention_mask=am).logits
            logp = torch.nn.functional.log_softmax(logits[:, :-1], dim=-1)
            tgt = ids[:, 1:]
            nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mask = am[:, 1:].float()
            losses.append(float((nll * mask).sum()))
            toks += int(mask.sum())
    return losses and (sum(losses) / max(toks, 1)) or 0.0


def _token(tok, word):
    ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else tok(word, add_special_tokens=False)["input_ids"][0]


def _cloze(model, tok, items=CLOZE, foils=FOILS):
    """Forced-choice accuracy, greedy first-token accuracy, and gold log-probability."""
    model.eval()
    choice = greedy = 0
    logps = []
    with torch.no_grad():
        for (prompt, gold), foil in zip(items, foils):
            enc = tok(prompt, return_tensors="pt", add_special_tokens=True)
            logp = torch.log_softmax(model(enc["input_ids"]).logits[0, -1], dim=-1)
            g_id, f_id = _token(tok, gold), _token(tok, foil)
            pred_id = int(logp.argmax())
            pred = tok.decode([pred_id], skip_special_tokens=True).strip()
            choice += int(float(logp[g_id]) > float(logp[f_id]))
            text_hit = bool(pred) and len(pred) >= 2 and (
                pred.lower().startswith(gold.lower()[:3]) or gold.lower().startswith(pred.lower()[:3]))
            greedy += int(pred_id == g_id or text_hit)
            logps.append(float(logp[g_id]))
    n = max(len(items), 1)
    return {"choice_acc": round(choice / n, 3), "cloze_acc": round(greedy / n, 3),
            "cloze_logp": round(sum(logps) / n, 3)}


def _bleed(model, tok, prompts=BLEED, max_new=48):
    """Share of general prompts whose greedy continuation looks like a SOAP record."""
    from kiln.train import sft
    convs = [[{"role": "user", "content": p}] for p in prompts]
    outs = sft.generate(model, tok, convs, max_new=max_new)
    n = max(len(outs), 1)
    flags = []
    for text, _, _ in outs:
        t = text.lstrip()
        soap = t.startswith("S:") or t.startswith("S :") or "\nO:" in t[:80] or "\nA:" in t[:80]
        flags.append(bool(soap))
    return {"bleed": round(sum(flags) / n, 3), "bleed_n": n,
            "bleed_sample": outs[0][0][:160] if outs else ""}


# [listing: battery]
def score(model, tok, general=GENERAL, include_bleed=True):
    """Run the held-out battery: general loss, vet-prose loss, cloze, optional SOAP bleed."""
    out = {"loss_general": round(_nll(model, tok, general), 4),
           "loss_vet": round(_nll(model, tok, VET_PROSE), 4),
           "loss_leak": round(_nll(model, tok, LEAK), 4),
           "loss_held": round(_nll(model, tok, general[len(LEAK):]), 4)}
    out.update(_cloze(model, tok))
    if include_bleed:
        out.update(_bleed(model, tok))
    return out
# [/listing]


def forget(base_score, ft_score):
    """Forgetting as the rise in general-text loss, plus choice/cloze drop and bleed rise."""
    return {
        "d_loss_general": round(ft_score["loss_general"] - base_score["loss_general"], 4),
        "d_loss_vet": round(ft_score["loss_vet"] - base_score["loss_vet"], 4),
        "d_choice": round(base_score.get("choice_acc", 0) - ft_score.get("choice_acc", 0), 3),
        "d_cloze": round(base_score["cloze_acc"] - ft_score["cloze_acc"], 3),
        "d_bleed": round(ft_score.get("bleed", 0) - base_score.get("bleed", 0), 3),
    }


# [listing: mean-kl]
@torch.no_grad()
def mean_kl(ft, base, tok, texts, max_len=128):
    """Mean per-token KL(ft || base) under teacher forcing on `texts`."""
    ft.eval(); base.eval(); total, n = 0.0, 0
    for i in range(0, len(texts), 4):
        enc = tok(texts[i:i + 4], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=True)
        ids, am = enc["input_ids"], enc["attention_mask"]
        log_p = torch.log_softmax(ft(ids, attention_mask=am).logits, dim=-1)
        log_q = torch.log_softmax(base(ids, attention_mask=am).logits, dim=-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(-1) * am
        total += float(kl.sum()); n += int(am.sum())
    return round(total / max(n, 1), 4)
# [/listing]


def group_of(name):
    """Map a parameter name to a coarse group for the layer-delta plot."""
    if name.startswith("emb") or "embed_in" in name:
        return "embed"
    if name.startswith("blocks."):
        i = name.split("blocks.")[1].split(".")[0]
        if ".att." in name:
            part = "attn"
        elif any(s in name for s in (".up.", ".gate.", ".down.")):
            part = "mlp"
        else:
            part = "norm"
        return f"L{i}_{part}"
    if name == "norm.weight" or name.startswith("norm."):
        return "final_norm"
    if "lm_head" in name or name.endswith("embed_out.weight"):
        return "lm_head"
    if "final_layer_norm" in name:
        return "final_norm"
    if ".layers." in name:
        i = name.split(".layers.")[1].split(".")[0]
        part = "attn" if "attention" in name else "mlp" if "mlp" in name else "norm"
        return f"L{i}_{part}"
    return "other"


# [listing: layer-delta]
@torch.no_grad()
def layer_deltas(ft, base):
    """L2 and RMS of each parameter's (W_ft - W_base), plus a grouped view."""
    b, rows, grouped = dict(base.named_parameters()), [], {}
    for name, p in ft.named_parameters():
        if name not in b or p.shape != b[name].shape: continue
        d = p.detach().float().cpu() - b[name].detach().float().cpu()
        rec = {"name": name, "l2": float(d.norm()), "rms": float(d.pow(2).mean().sqrt()),
               "n": int(d.numel()), "group": group_of(name)}
        g = grouped.setdefault(rec["group"], {"ssq": 0.0, "n": 0})
        g["ssq"] += rec["l2"] ** 2; g["n"] += rec["n"]; rows.append(rec)
    groups = {k: {"l2": round(math.sqrt(v["ssq"]), 4),
                  "rms": round(math.sqrt(v["ssq"] / max(v["n"], 1)), 6), "n": v["n"]}
              for k, v in grouped.items()}
    return rows, groups
# [/listing]


# [listing: energy]
@torch.no_grad()
def energy(mat, ks=(1, 4, 8, 16)):
    """Share of squared singular mass in the top-k components, and k needed for 90%."""
    s = torch.linalg.svdvals(mat.float())
    e = s.pow(2)
    tot = float(e.sum().clamp(min=1e-12))
    out = {f"top{k}": round(float(e[:min(k, len(e))].sum()) / tot, 3) for k in ks}
    frac = e.cumsum(0) / tot
    hit = (frac >= 0.9).nonzero()
    out["k90"] = int(hit[0]) + 1 if len(hit) else int(len(e))
    out["erank"] = round(float(torch.exp(-(s / s.sum().clamp(min=1e-12)
                                           ).clamp(min=1e-12).log().mul(s / s.sum()).sum())), 2)
    return out
# [/listing]


@torch.no_grad()
def matrix_energy(ft, base, names):
    """energy() on named 2-D weight deltas, skipping missing or non-matrix parameters."""
    b = dict(base.named_parameters())
    f = dict(ft.named_parameters())
    out = {}
    for name in names:
        if name in f and name in b and f[name].ndim == 2:
            out[name] = energy(f[name].detach().float().cpu() - b[name].detach().float().cpu())
    return out


def as_plain(model):
    """Merge a PEFT wrapper so parameter names match the base model."""
    if hasattr(model, "merge_and_unload"):
        return model.merge_and_unload()
    return model



# --- Wren (byte-level) helpers, used by Chapter 44. HF score() is unchanged. ---

def _wren_encode():
    from kiln.wren import encode
    return encode


@torch.no_grad()
def nll_wren(model, texts, ctx=None):
    """Mean per-token NLL of raw texts under a byte-level Wren."""
    encode = _wren_encode()
    model.eval()
    ctx = ctx or int(getattr(model, "c").ctx)
    total, n = 0.0, 0
    for text in texts:
        ids = encode((text or "").strip() + "\n")
        if len(ids) < 3:
            continue
        if len(ids) > ctx + 1:
            ids = ids[: ctx + 1]
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        logp = torch.log_softmax(model(x)[0], dim=-1)
        total += float((-logp[torch.arange(y.numel()), y]).sum())
        n += int(y.numel())
    return round(total / max(n, 1), 4)


@torch.no_grad()
def cloze_wren(model, items, foils=None):
    """Greedy exact-match cloze, plus gold-vs-foil first-byte choice when foils are given."""
    from kiln.wren import decode, encode
    model.eval()
    exact = choice = 0
    logps = []
    samples = []
    for i, (prefix, gold) in enumerate(items):
        pref = prefix if prefix.endswith(" ") else prefix + " "
        p = torch.tensor([encode(pref)], dtype=torch.long)
        tgt = encode(gold)
        room = model.c.ctx - 2
        if p.shape[1] > room:
            p = p[:, -room:]
        out = model.generate(p, n=max(len(tgt), 1), cache=True, temperature=0.0)
        gen = decode(out[0, p.shape[1]:].tolist())
        hit = gen == gold
        exact += int(hit)
        full = torch.tensor([encode(pref + gold)], dtype=torch.long)
        if full.shape[1] > model.c.ctx:
            full = full[:, -model.c.ctx:]
        logp = torch.log_softmax(model(full[:, :-1])[0], dim=-1)
        n = min(len(tgt), logp.shape[0])
        ids = full[0, -n:]
        logps.append(float((-logp[-n:][torch.arange(n), ids]).mean()) * -1.0)
        if foils is not None and i < len(foils):
            # Compare mean log-prob of gold vs foil, teacher-forced after the prefix.
            foil = foils[i]
            def _lp(word):
                seq = torch.tensor([encode(pref + word)], dtype=torch.long)
                if seq.shape[1] > model.c.ctx:
                    seq = seq[:, -model.c.ctx:]
                lp = torch.log_softmax(model(seq[:, :-1])[0], dim=-1)
                w = encode(word)
                k = min(len(w), lp.shape[0])
                return float(lp[-k:][torch.arange(k), seq[0, -k:]].mean())
            choice += int(_lp(gold) > _lp(foil))
        samples.append({"prefix": pref, "gold": gold, "gen": gen, "ok": hit})
    n = max(len(items), 1)
    out = {"cloze_acc": round(exact / n, 3),
           "cloze_logp": round(sum(logps) / max(len(logps), 1), 3),
           "cloze_n": n, "cloze_samples": samples[:4]}
    if foils is not None:
        out["choice_acc"] = round(choice / n, 3)
    return out


def score_wren(model, general=None, cloze_items=None, foils=None, include_leak=True):
    """Wren battery: general-text NLL, held-out NLL, optional leak NLL, and cloze."""
    general = general if general is not None else GENERAL
    out = {"loss_general": nll_wren(model, general),
           "loss_held": nll_wren(model, general[len(LEAK):])}
    if include_leak:
        out["loss_leak"] = nll_wren(model, LEAK)
        out["loss_vet"] = nll_wren(model, VET_PROSE)
    if cloze_items:
        out.update(cloze_wren(model, cloze_items, foils=foils))
    return out


@torch.no_grad()
def mean_kl_wren(ft, base, texts, ctx=None):
    """Mean per-token KL(ft || base) under teacher forcing on byte strings."""
    encode = _wren_encode()
    ft.eval(); base.eval()
    ctx = ctx or int(getattr(ft, "c").ctx)
    total, n = 0.0, 0
    for text in texts:
        ids = encode((text or "").strip() + "\n")
        if len(ids) < 3:
            continue
        if len(ids) > ctx + 1:
            ids = ids[: ctx + 1]
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        log_p = torch.log_softmax(ft(x), dim=-1)
        log_q = torch.log_softmax(base(x), dim=-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(-1)
        total += float(kl.sum()); n += int(kl.numel())
    return round(total / max(n, 1), 4)
