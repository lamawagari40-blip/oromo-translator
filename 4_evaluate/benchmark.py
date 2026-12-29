"""Quick benchmark — 10 samples per direction, neural + dictionary check.

Usage:
    python -m 4_evaluate.benchmark
"""

import json
import time
from pathlib import Path

from .evaluate import load_model_and_vocab, evaluate_heldout

DEVICE = None  # handled inside load_model_and_vocab

# 10 items per direction — small curated held-out set
HELDOUT = {
    "om|en": [
        ("Boru guyyaan baayyee ho'aa ta'a.", "Tomorrow the day will be very hot."),
        ("Ani kitaaba haaraa bitadhe.", "I bought a new book."),
        ("Maatii koo waliin nyaata nyaadha.", "I eat food with my family."),
        ("Doktora koo waliin wal arge.", "I met with my doctor."),
        ("Hojii koo kaleessa xumure.", "I finished my work yesterday."),
        ("Intala koo mana barumsaa deemti.", "My daughter goes to school."),
        ("Saree koo nyaata kenne.", "I gave food to my dog."),
        ("Boru wal argina gara galgala.", "We will meet tomorrow evening."),
        ("Ani afaan Ingiliffaa barachaa jira.", "I am learning English."),
        ("Bishaan qulqulluu dhuguu barbaada.", "I want to drink clean water."),
    ],
    "en|om": [
        ("The children are playing outside.", "Ijoolleen alatti taphaa jiru."),
        ("Please close the window.", "Maaloo foddaa cufi."),
        ("I will visit my grandmother tomorrow.", "Boru akkaakayyuu koo daawwadha."),
        ("The market is very crowded today.", "Suuqaan har'a baayyee guutameera."),
        ("We need more water.", "Bishaan dabalataa barbaanna."),
        ("The teacher gave us homework.", "Barsiisaan hojii manaa nuuf kenne."),
        ("Where did you buy this shirt?", "Shamiizii kana eessaa bitatte?"),
        ("He works at the hospital.", "Inni hospitaalatti hojjeta."),
        ("I don't have enough money.", "Maallaqa gahaa hin qabu."),
        ("Can you help me with this?", "Kanaan na gargaaruu dandeessaa?"),
    ],
    "am|en": [
        ("ተማሪዎቹ በክፍል ውስጥ ናቸው።", "The students are in the classroom."),
        ("እናቴ ገበያ ሄደች።", "My mother went to the market."),
        ("ቡና መጠጣት እወዳለሁ።", "I like to drink coffee."),
        ("ዛሬ ዝናብ ይዘንባል።", "It is raining today."),
        ("ወንድሜ በባንክ ውስጥ ይሰራል።", "My brother works in a bank."),
        ("ነገ ወደ ጅማ እሄዳለሁ።", "Tomorrow I will go to Jimma."),
        ("ይህን መጽሐፍ አንብቤያለሁ።", "I have read this book."),
        ("እባክህ ቀስ ብለህ ተናገር።", "Please speak slowly."),
        ("ቤተሰቤ በአዲስ አበባ ይኖራል።", "My family lives in Addis Ababa."),
        ("ስልኬ ላይ አልደወለልኝም።", "You did not call my phone."),
    ],
    "en|am": [
        ("The students are studying for their exam.", "ተማሪዎቹ ለፈተናቸው እያጠኑ ነው።"),
        ("My sister lives in Addis Ababa.", "እህቴ አዲስ አበባ ትኖራለች።"),
        ("Please bring me some water.", "እባክህ ጥቂት ውሃ አምጣልኝ።"),
        ("I am very tired today.", "ዛሬ በጣም ደክሜአለሁ።"),
        ("The weather is very cold.", "አየሩ በጣም ቀዝቃዛ ነው።"),
        ("He works at a hospital in Jimma.", "እሱ በጅማ ሆስፒታል ውስጥ ይሰራል።"),
        ("Can you help me?", "ልትረዳኝ ትችላለህ?"),
        ("We will meet tomorrow morning.", "ነገ ጠዋት እንገናኛለን።"),
        ("This food is very delicious.", "ይህ ምግብ በጣም ጣፋጭ ነው።"),
        ("I want to buy a new phone.", "አዲስ ስልክ መግዛት እፈልጋለሁ።"),
    ],
    "om|am": [
        ("Boru guyyaan baayyee ho'aa ta'a.", "ነገ ቀኑ በጣም ሞቃት ይሆናል።"),
        ("Ani kitaaba haaraa bitadhe.", "እኔ አዲስ መጽሐፍ ገዛሁ።"),
        ("Maatii koo waliin nyaata nyaadha.", "ከቤተሰቤ ጋር ምግብ እበላለሁ።"),
        ("Doktora koo waliin wal arge.", "ከዶክተሬ ጋር ተገናኘሁ።"),
        ("Hojii koo kaleessa xumure.", "ሥራዬን ትናንት ጨርሼያለሁ።"),
        ("Intala koo mana barumsaa deemti.", "ሴት ልጄ ትምህርት ቤት ትሄዳለች።"),
        ("Saree koo nyaata kenne.", "ለውሻዬ ምግብ ሰጠሁት።"),
        ("Boru wal argina gara galgala.", "ነገ ማታ እንገናኛለን።"),
        ("Ani afaan Ingiliffaa barachaa jira.", "እኔ እንግሊዝኛ እየተማርኩ ነኝ።"),
        ("Bishaan qulqulluu dhuguu barbaada.", "ንጹህ ውሃ መጠጣት እፈልጋለሁ።"),
    ],
    "am|om": [
        ("ተማሪዎቹ በክፍል ውስጥ ናቸው።", "Barattoonni daree keessa jiru."),
        ("እናቴ ገበያ ሄደች።", "Haati koo suuqaa deemte."),
        ("ቡና መጠጣት እወዳለሁ።", "Buna dhuguu nan jaaladha."),
        ("ዛሬ ዝናብ ይዘንባል።", "Har'a roobni rooba."),
        ("ወንድሜ በባንክ ውስጥ ይሰራል።", "Obboleessi koo baankii keessa hojjeta."),
        ("ነገ ወደ ጅማ እሄዳለሁ።", "Boru gara Jimmaa nan deema."),
        ("ይህን መጽሐፍ አንብቤያለሁ።", "Kitaaba kana dubbiseera."),
        ("እባክህ ቀስ ብለህ ተናገር።", "Maaloo suuta dubbadhu."),
        ("ቤተሰቤ በአዲስ አበባ ይኖራል።", "Maatiin koo Finfinnee jiraata."),
        ("ስልኬ ላይ አልደወለልኝም።", "Bilbila kootti naaf hin bilbilne."),
    ],
}


def run():
    t0 = time.time()
    model, vocab = load_model_and_vocab()
    results, errors, _ = evaluate_heldout(HELDOUT, model, vocab)

    print("\n=== Benchmark summary ===")
    for d, r in results.items():
        print(f"{d:6} | n={r['n']:2} | BLEU {r['bleu']:5.2f} | "
              f"chrF++ {r['chrfpp']:5.2f} | TER {r['ter']:6.1f} | "
              f"conf {r['mean_conf']:4.1f}%")

    Path("4_evaluate/results").mkdir(parents=True, exist_ok=True)
    with open("4_evaluate/results/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nElapsed: {time.time() - t0:.1f}s")
    print("Saved: 4_evaluate/results/benchmark_results.json")


if __name__ == "__main__":
    run()
