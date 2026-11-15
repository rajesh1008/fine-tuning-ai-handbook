"""Seed-based generation: attribute-conditioned prompts and a Self-Instruct loop (Chapter 10)."""
import random, re
from .filters import rouge_l

SEEDS = [
 "My dog has been sick three times since breakfast but is still drinking. Should I bring her in today?",
 "Can I give my cat paracetamol for a sore leg?", "How soon after spaying can my rabbit eat normally?",
 "Our puppy swallowed a sock about an hour ago. What should we do?", "Is it normal for my cat to sleep 18 hours a day?",
 "When is my Labrador's next booster due? He had one last March.", "My elderly cat is drinking much more than usual. Is that a worry?",
 "Can I change my appointment on Thursday to next week?", "What does the 'POM-V' on my dog's medicine label mean?",
 "My rabbit hasn't produced any droppings since yesterday. Is this urgent?", "How do I give a tablet to a cat that spits everything out?",
 "Do you see guinea pigs at the Harrogate clinic?", "My dog ate some grapes at a picnic. He seems fine. Do I need to worry?",
 "How much does a dental under anaesthetic usually cost?", "Is it safe to walk my dog the day after his vaccination?",
 "My Cavalier has a cough that's worse at night. Should he be seen?", "Can I get a repeat prescription for Metacam without an appointment?",
 "Why is my cat licking the fur off her belly?", "We're going to France in June. What does my dog need?",
 "My kitten has runny eyes and is sneezing. Is this cat flu?"]
SPECIES = ["dog", "cat", "rabbit", "guinea pig", "ferret"]
TOPICS = ["vomiting or diarrhoea", "toxin or foreign-body ingestion", "medication and repeat prescriptions", "vaccination and travel",
          "behaviour", "appointments and admin", "costs and insurance", "post-operative care", "breathing or coughing",
          "skin, ears or eyes", "urinary problems", "elderly-pet care", "diet and weight", "dental care", "lameness or injury"]
PERSONAS = ["an anxious first-time owner", "a retired farmer with decades of experience", "a busy parent typing on a phone",
            "a student who just adopted a rescue", "a breeder with several animals", "an owner whose first language is not English",
            "an owner who is annoyed about a previous visit", "a teenager writing on behalf of their family"]
URGENCY = ["clearly an emergency", "possibly urgent", "routine", "not clinical at all"]

# [listing: attributes]
def attribute_prompts(n, seed=0):
    """Sample a different combination of species, topic, persona and urgency for every request."""
    r = random.Random(seed); out = []
    for _ in range(n):
        a = dict(species=r.choice(SPECIES), topic=r.choice(TOPICS), persona=r.choice(PERSONAS), urgency=r.choice(URGENCY))
        out.append((a, f"Write one message that {a['persona']} might send to a UK veterinary practice's online "
                       f"messaging service about their {a['species']}. Topic: {a['topic']}. The situation is {a['urgency']}. "
                       "Write it the way that person would actually type it. Reply with the message only."))
    return out
# [/listing]

# [listing: self-instruct]
def self_instruct_prompt(pool, r, k=4):
    shots = r.sample(pool, k)
    lines = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(shots))
    return ("Here are messages that pet owners sent to a UK veterinary practice:\n" + lines +
            f"\nWrite 5 new messages, numbered {k + 1} to {k + 5}, about different animals, problems and situations from those above. "
            "Messages only, one per line.")

def parse_numbered(text):
    return [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in text.splitlines() if re.match(r"^\s*\d+[.)]\s+\S", l)]

def accept(cand, pool, max_sim=0.7):
    return all(rouge_l(cand, p) < max_sim for p in pool)
# [/listing]
