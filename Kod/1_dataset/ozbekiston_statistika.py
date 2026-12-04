"""O'zbekiston mobil aloqa bozori bo'yicha ochiq statistika grafigi (hujjatning 1-bobi uchun).

Manbalar:
  - Developing Telecoms, 10.06.2025: "Uzbekistan begins privatisation process for Mobiuz"
    (Statistika agentligi: 01.10.2024 holatiga 35,5 mln abonent; operatorlar bo'yicha UzDaily baholari;
     Mobiuz 2024-yil natijalari: 7,8 mln foydalanuvchi)
    https://developingtelecoms.com/telecom-business/telecom-investment-mergers/18605-uzbekistan-begins-privatisation-process-for-mobiuz.html
  - Kun.uz, 17.07.2025: "Uzbekistan expects to raise $300 million from Mobiuz sale"
    (Fitch Solutions BMI: 2024-yil oxirida 35,6 mln abonent, Mobiuz ulushi 20,9 %)
    https://kun.uz/en/news/2025/07/17/uzbekistan-expects-to-raise-300-million-from-mobiuz-sale
Operatorlar bo'yicha raqamlar rasmiy emas, turli manbalarda farq qiladi - grafikda shunday belgilangan.
Ishga tushirish (Kod papkasidan):  python 1_dataset/ozbekiston_statistika.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LILAC, PICTURES, PINK, PURPLE

# operatorlar bo'yicha abonentlar, mln (baholar; UzMobile uchun 8-12 mln oraliq berilgan)
OPERATORS = {"Ucell": (9.5, 0), "Beeline": (8.2, 0), "Mobiuz": (7.8, 0), "UzMobile": (10.0, 2.0)}


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(OPERATORS)
    values = [v for v, _ in OPERATORS.values()]
    errors = [e for _, e in OPERATORS.values()]
    ax.bar(names, values, yerr=errors, capsize=6, color=[PURPLE, PINK, LILAC, "#B39DDB"])
    for i, (v, e) in enumerate(OPERATORS.values()):
        label = f"{v - e:.0f}-{v + e:.0f}" if e else f"{v:.1f}"
        ax.text(i, v + e + 0.3, label, ha="center", fontsize=10)
    ax.set(title="O'zbekiston mobil operatorlari abonentlari, mln (baholar, 2024-2025)",
           ylabel="mln abonent", ylim=(0, 14))
    ax.text(0.99, 0.95, "Jami: 35,5 mln (Statistika agentligi, 01.10.2024)",
            transform=ax.transAxes, ha="right", fontsize=9, color="#555")
    plt.tight_layout()
    out = PICTURES / "1_Dataset" / "07_ozbekiston_mobil_bozor.png"
    plt.savefig(out, dpi=130)
    print("Saqlandi:", out)


if __name__ == "__main__":
    main()
