"""Builds the labelled Task A datasets (JSON + CSV) from the lists below.

Each entry: (category, original sentence, expected corrected sentence).
Token-level error labels (position, original, expected, error type) are
derived automatically by aligning the two sentences token by token; the
script refuses to write a dataset whose sentences do not align.

    python data/build_task_a_datasets.py

Two disjoint sets are produced:
* dev_task_a.json  - used ONLY for tuning ranking parameters
* eval_task_a.json - held-out test set used for all reported results
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from speller.tokenizer import tokenize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Held-out evaluation set (48 sentences, 6 categories x 8)
# ---------------------------------------------------------------------------
EVAL = [
    # --- 1. non-word spelling errors (insertion, deletion, substitution, transposition)
    ("non_word", "I recieved the package yesterday afternoon.",
                 "I received the package yesterday afternoon."),
    ("non_word", "The goverment announced a new policy today.",
                 "The government announced a new policy today."),
    ("non_word", "She is a very inteligent student.",
                 "She is a very intelligent student."),
    ("non_word", "We need to buy some vegetabels for dinner.",
                 "We need to buy some vegetables for dinner."),
    ("non_word", "The restaraunt was closed on Monday.",
                 "The restaurant was closed on Monday."),
    ("non_word", "He forgot his umbrela at the office.",
                 "He forgot his umbrella at the office."),
    ("non_word", "It was a beatiful morning in the village.",
                 "It was a beautiful morning in the village."),
    ("non_word", "Please acknowlege receipt of this letter.",
                 "Please acknowledge receipt of this letter."),
    # --- 2. real-word contextual errors
    ("real_word", "I would like a piece of cake for desert.",
                  "I would like a piece of cake for dessert."),
    ("real_word", "Their going to the market this evening.",
                  "They're going to the market this evening."),
    ("real_word", "She is quiet sure about the answer.",
                  "She is quite sure about the answer."),
    ("real_word", "Please except my apology for the delay.",
                  "Please accept my apology for the delay."),
    ("real_word", "The dog wagged it's tail happily.",
                  "The dog wagged its tail happily."),
    ("real_word", "He is taller then his brother.",
                  "He is taller than his brother."),
    ("real_word", "I need to by some milk on the way home.",
                  "I need to buy some milk on the way home."),
    ("real_word", "We where very happy with the results.",
                  "We were very happy with the results."),
    # --- 3. multiple errors in one sentence
    ("multiple", "Teh studnets were very exited about the trip.",
                 "The students were very excited about the trip."),
    ("multiple", "I beleive that the commitee will aprove the plan.",
                 "I believe that the committee will approve the plan."),
    ("multiple", "My freind sent me a mesage last nite.",
                 "My friend sent me a message last night."),
    ("multiple", "The wether forecast sais it will rain tomorow.",
                 "The weather forecast says it will rain tomorrow."),
    ("multiple", "Their is no reason to worry about the experiment resluts.",
                 "There is no reason to worry about the experiment results."),
    ("multiple", "She definately wants to visit the musuem again.",
                 "She definitely wants to visit the museum again."),
    ("multiple", "We should of finished the asignment yesterday.",
                 "We should have finished the assignment yesterday."),
    ("multiple", "The childern were playng in the garden.",
                 "The children were playing in the garden."),
    # --- 4. ambiguous correction candidates (several plausible corrections)
    ("ambiguous", "I will mail the leter tomorrow morning.",
                  "I will mail the letter tomorrow morning."),
    ("ambiguous", "She fell down and hurt her hed badly.",
                  "She fell down and hurt her head badly."),
    ("ambiguous", "Turn rigt at the next traffic signal.",
                  "Turn right at the next traffic signal."),
    ("ambiguous", "The wnd was blowing very hard last night.",
                  "The wind was blowing very hard last night."),
    ("ambiguous", "He cought the ball with one hand.",
                  "He caught the ball with one hand."),
    ("ambiguous", "Please send me the fial report by Friday.",
                  "Please send me the final report by Friday."),
    ("ambiguous", "The hous on the corner was sold last year.",
                  "The house on the corner was sold last year."),
    ("ambiguous", "I need to chek the results again.",
                  "I need to check the results again."),
    # --- 5. proper nouns and domain-specific terminology
    ("proper_domain", "Dr. Ramanujan presented the results in Hyderabad last Febuary.",
                      "Dr. Ramanujan presented the results in Hyderabad last February."),
    ("proper_domain", "We fine-tuned a BERT tokenizer using PyTorch on two GPUs.",
                      "We fine-tuned a BERT tokenizer using PyTorch on two GPUs."),
    ("proper_domain", "Priyanka deployed the microservice to Kubernetes on Tuesday.",
                      "Priyanka deployed the microservice to Kubernetes on Tuesday."),
    ("proper_domain", "The NLP team uses spaCy and NetworkX for preprocessing.",
                      "The NLP team uses spaCy and NetworkX for preprocessing."),
    ("proper_domain", "Satya Nadella spoke about Azure at the conference in Seattle.",
                      "Satya Nadella spoke about Azure at the conference in Seattle."),
    ("proper_domain", "Our chatbot calls the OpenAI API through a Flask backend.",
                      "Our chatbot calls the OpenAI API through a Flask backend."),
    ("proper_domain", "The meeting with Ms. Okonkwo is scheduled for Wensday.",
                      "The meeting with Ms. Okonkwo is scheduled for Wednesday."),
    ("proper_domain", "The embeddings were trained with word2vec on the Wikipedia dump.",
                      "The embeddings were trained with word2vec on the Wikipedia dump."),
    # --- 6. correct sentences (must not be modified)
    ("correct", "The weather is lovely and the children are playing outside.",
                "The weather is lovely and the children are playing outside."),
    ("correct", "She bought fresh bread and cheese from the local market.",
                "She bought fresh bread and cheese from the local market."),
    ("correct", "The committee will review the proposal next week.",
                "The committee will review the proposal next week."),
    ("correct", "They're planning to travel to Spain in the summer.",
                "They're planning to travel to Spain in the summer."),
    ("correct", "Its color changed from green to bright yellow.",
                "Its color changed from green to bright yellow."),
    ("correct", "He read the book quietly in the corner of the room.",
                "He read the book quietly in the corner of the room."),
    ("correct", "The quick brown fox jumps over the lazy dog.",
                "The quick brown fox jumps over the lazy dog."),
    ("correct", "I would rather walk than wait for the bus.",
                "I would rather walk than wait for the bus."),
]

# ---------------------------------------------------------------------------
# Development set (disjoint from EVAL; used only for parameter tuning)
# ---------------------------------------------------------------------------
DEV = [
    ("non_word", "I hope you have a wonderfull holiday.", "I hope you have a wonderful holiday."),
    ("non_word", "The libary opens at nine.", "The library opens at nine."),
    ("non_word", "He was very embarassed by the mistake.", "He was very embarrassed by the mistake."),
    ("non_word", "This is a seperate issue.", "This is a separate issue."),
    ("non_word", "The temprature dropped sharply overnight.", "The temperature dropped sharply overnight."),
    ("non_word", "We visited a famous histroic castle.", "We visited a famous historic castle."),
    ("real_word", "Their are many books on the shelf.", "There are many books on the shelf."),
    ("real_word", "I can not here you very well.", "I can not hear you very well."),
    ("real_word", "The whether is nice today.", "The weather is nice today."),
    ("real_word", "You should loose some weight.", "You should lose some weight."),
    ("real_word", "He past the exam easily.", "He passed the exam easily."),
    ("real_word", "I have to right a report tonight.", "I have to write a report tonight."),
    ("real_word", "This is to expensive for me.", "This is too expensive for me."),
    ("multiple", "Teh cat was sleping on the sofa.", "The cat was sleeping on the sofa."),
    ("multiple", "I realy enjoyed the concrt last weekend.", "I really enjoyed the concert last weekend."),
    ("multiple", "Your welcome to joyn us for diner.", "You're welcome to join us for dinner."),
    ("multiple", "The goverment should adress the probelm.", "The government should address the problem."),
    ("ambiguous", "The prise of gold has increased.", "The price of gold has increased."),
    ("ambiguous", "Can you hep me with this box?", "Can you help me with this box?"),
    ("ambiguous", "She wore a beautiful dres to the party.", "She wore a beautiful dress to the party."),
    ("ambiguous", "We should met at the station.", "We should meet at the station."),
    ("proper_domain", "Anand trained the LSTM model with TensorFlow.", "Anand trained the LSTM model with TensorFlow."),
    ("proper_domain", "The conference in Tokyo starts next Thrusday.", "The conference in Tokyo starts next Thursday."),
    ("proper_domain", "Mr. Venkataraman reviewed the GitHub repository.", "Mr. Venkataraman reviewed the GitHub repository."),
    ("proper_domain", "Our frontend sends JSON requests to the backend.", "Our frontend sends JSON requests to the backend."),
    ("correct", "The children walked to school together.", "The children walked to school together."),
    ("correct", "It is too cold to swim in the lake.", "It is too cold to swim in the lake."),
    ("correct", "Whether we go depends on the weather.", "Whether we go depends on the weather."),
    ("correct", "There is a piece of paper on the desk.", "There is a piece of paper on the desk."),
    ("correct", "I accept your offer with pleasure.", "I accept your offer with pleasure."),
    ("correct", "Your report was better than mine.", "Your report was better than mine."),
    ("correct", "The new manager spoke to the staff.", "The new manager spoke to the staff."),
]


def label(entries, prefix, language="en"):
    out = []
    for i, (cat, orig, exp) in enumerate(entries, 1):
        to = [t.text for t in tokenize(orig)]
        te = [t.text for t in tokenize(exp)]
        if len(to) != len(te):
            raise ValueError(f"Token mismatch in {prefix}{i}: {to} vs {te}")
        errors = [{"position": k, "original": a, "expected": b}
                  for k, (a, b) in enumerate(zip(to, te)) if a != b]
        out.append({"id": f"{prefix}{i:02d}", "category": cat, "language": language,
                    "original": orig, "expected": exp, "errors": errors})
    return out


def write(records, name):
    with open(os.path.join(HERE, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(HERE, name + ".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "language", "original", "expected", "n_errors", "errors"])
        for r in records:
            w.writerow([r["id"], r["category"], r["language"], r["original"], r["expected"],
                        len(r["errors"]),
                        "; ".join(f"{e['original']}->{e['expected']}" for e in r["errors"])])
    print(f"wrote {name}: {len(records)} sentences, "
          f"{sum(len(r['errors']) for r in records)} labelled errors")


if __name__ == "__main__":
    write(label(EVAL, "A"), "eval_task_a")
    write(label(DEV, "D"), "dev_task_a")
