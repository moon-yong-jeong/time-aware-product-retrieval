"""Label sentiment by aspect in earbud reviews.

Score each clause separately so a review like "Great battery, doesn't cancel
noise" can get different labels for battery life and noise cancellation.

Add 0.5 times the difference between positive and negative domain cue counts
to the VADER compound score. Match and mask positive phrases first so
"never disconnects" does not also count as a negative cue. Scores at or above
0.2 are positive, and scores at or below -0.2 are negative. Neutral clauses
do not count toward either total.
"""
import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ASPECTS = {
    "anc": r"noise[- ]?cancel\w*|cancel\w* (?:out )?(?:the )?(?:outside |background )?noise|\banc\b|noise[- ]?isolat\w*|block\w*(?: out)?(?: the)? (?:noise|sound)|"
           r"blocks? out|outside noise|background noise",
    "battery": r"batter(?:y|ies)|playtime|play time|charge lasts|hours? of (?:play|listen|use|music)",
    "comfort": r"comfort\w*|uncomfortable|hurts?|painful|\bsore\b|ear ?aches?|\bpressure\b",
    "fit": r"\bfit(?:s|ting)?\b|stay(?:s|ed)? in|fall(?:s|ing)? out|fell out|\bsecure\w*|snug\w*|ear ?tips?|wing ?tips?",
    "sound": r"\bsound(?:s|ing)?\b|audio|treble|clarity|\bmids?\b|\bhighs\b|music quality",
    "bass": r"\bbass\w*|\blow end\b|\bsub ?bass\b",
    "mic": r"microphone|\bmics?\b|call quality|phone calls?|\bcalls?\b|hear me\b",
    # Skip bare "pair" to avoid matching phrases like "a pair of earbuds".
    "pairing": r"\bpair(?:ed|ing)\b|\bto pair\b|\bpairs? (?:it|them|with|to|up|easily|quickly|instantly|automatically|right)\b|"
               r"\bset ?up\b|\bsetup\b|easy to connect",
    "connection": r"connect\w*|bluetooth|disconnect\w*|cut(?:s|ting)? out|\bsignal\b|\bsync\w*",
    "sport": r"waterproof|water[- ]?resist\w*|\bsweat\w*|\bipx?\d\b|work ?outs?|\bgym\b|running|\bjog\w*|exercis\w*",
    "price": r"\bprice\w*|\bvalue\b|\bmoney\b|\bcheap\b|affordable|budget|inexpensive|\bworth\b|\bcost\w*",
    "latency": r"latency|\blag\w*|\bdelay\w*|out of sync|\bin sync\b",
    "case": r"\bcase\b|\blid\b|\bhinge\b|charging case",
}
ASPECT_RE = {a: re.compile(p) for a, p in ASPECTS.items()}
ANY_ASPECT = re.compile("|".join(f"(?:{p})" for p in ASPECTS.values()))

POS_CUES = re.compile(
    r"\bno (?:lag|delay|latency|issues?|problems?|complaints?|static|hiss)\b|"
    r"\bnever (?:fall|fell|falls|drop|drops|dropped|disconnect\w*|cut\w* out|had an issue)\b|"
    r"\bfits? (?:snug\w*|perfect\w*|well|great|nicely|securely|comfortabl\w*)|\bsnug\w*|"
    r"stay(?:s|ed)? (?:in|put|secure\w*)|lasts? (?:all day|forever|long|for hours|for days|\d+)|"
    r"long[- ]lasting|\bcrisp\b|crystal clear|\bclear\b|\brich\b|deep bass|\bpunchy\b|"
    r"blocks? (?:out )?(?:all|most|everything)|blocks? out|blocking out|drowns? out|\bseamless\w*|\binstantly\b|\bquiet\b|"
    r"\bwaterproof\b|holds? up|\bdurable\b|\bsturdy\b|\bsolid\b|\bworth (?:it|every)|"
    r"\bbang for\b|\bsteal\b|without (?:any )?(?:issues?|problems?)|"
    r"\bnot (?:at all )?(?:difficult|hard|a problem|an issue|a hassle)\b|\bno hassle\b")
NEG_CUES = re.compile(
    r"\b(?:does ?n[o']?t|do ?n[o']?t|did ?n[o']?t|is ?n[o']?t|wo ?n[o']?t|ca ?n[o']?t|would ?n[o']?t|"
    r"could ?n[o']?t|should ?n[o']?t|not|no longer)\b"
    r"(?: \w+){0,2}? (?:cancel\w*|block\w*|work\w*|last\w*|stay\w*|fit\w*|charg\w*|connect\w*|"
    r"hold\w*|good|great|loud|clear|comfortable|worth|pair\w*|hear)|"
    r"\b(?:dies|died|dying|dead|drain\w*)\b|disconnect\w*|\bdrops?\b|dropping|cut(?:s|ting)? out|"
    r"fall(?:s|ing)? out|fell out|keeps? falling|\bloose\b|\bhurts?\b|painful|\bsore\b|uncomfortable|"
    r"stopped (?:working|charging)|\bbroke\b|broken|defective|\bmuffled\b|tinny|static|crackl\w*|"
    r"\bhiss\w*|\becho\w*|\blag\w*|\bdelay\w*|out of sync|\bmeh\b|mediocre|\bweak\b|\bpoor\b|"
    r"terrible|awful|horrible|\bworst\b|cheaply made|flimsy|can ?n[o']?t hear|hard to hear|"
    r"\bwaste\b|overpriced|not worth|\bjunk\b|returned|\breturn(?:ing)? (?:it|them)\b|"
    r"\bissues?\b|\bproblems?\b|could be better|could use|needs? (?:to be )?improv\w*|"
    r"\bi (?:do |really )?wish\b|\bwish (?:it|they|the|there)\b|\bnightmare\b|\bhassle\b|"
    r"frustrat\w*|annoying|difficult|struggl\w*|hard to (?:pair|connect|use|hear|fit|keep)")

CLAUSE_SPLIT = re.compile(r"[.!?;\n]+|,|\b(?:but|however|although|though|except|whereas)\b")
_vader = None


def _analyzer():
    global _vader
    if _vader is None:
        _vader = SentimentIntensityAnalyzer()
    return _vader


def clause_score(clause):
    text = clause.lower()
    n_pos = len(POS_CUES.findall(text))
    masked = POS_CUES.sub(" _ ", text)
    n_neg = len(NEG_CUES.findall(masked))
    return _analyzer().polarity_scores(clause)["compound"] + 0.5 * (n_pos - n_neg)


def label(score, threshold=0.2):
    return 1 if score >= threshold else (-1 if score <= -threshold else 0)


def review_aspects(text):
    """{aspect: (n_positive_clauses, n_negative_clauses)} for one review / passage."""
    out = {}
    for clause in CLAUSE_SPLIT.split(text):
        low = clause.lower()
        if len(low) < 3 or not ANY_ASPECT.search(low):
            continue
        lab = None
        for aspect, rx in ASPECT_RE.items():
            if rx.search(low):
                if lab is None:
                    lab = label(clause_score(clause))
                if lab:
                    p, n = out.get(aspect, (0, 0))
                    out[aspect] = (p + (lab > 0), n + (lab < 0))
    return out


if __name__ == "__main__":  # quick sanity check
    for t in ["Great battery, doesn't cancel noise.", "Noise cancellation - meh",
              "Battery dies after 2 hours", "The left earbud keeps disconnecting",
              "They fall out of my ears when running", "Fits snug and stays in during workouts",
              "No lag when gaming", "Mic is clear, people hear me fine on calls",
              "Great value for the price", "Weak bass", "Excellent sound and battery life"]:
        print(f"{t:55s} {review_aspects(t)}")
