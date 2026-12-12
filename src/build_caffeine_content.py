"""FitGraph research — FG-P2-003 Task C: build the caffeine content table for KNHANES food codes.

Takes the candidate food codes (local/caffeine_content_template.csv, made from the
KNHANES 영양조사 코드자료집 food names) and assigns caffeine (mg/100 g) by ordered, auditable
keyword rules that point to USDA FoodData Central SR Legacy (CC0) reference foods.

Every mapping is status "category": a value borrowed from a similar reference food. That is
an assumption, recorded with the FDC id and description. Ambiguous or mixed products stay
"unknown", so they are never 0. Herbal, fruit and other caffeine-free items get "category" 0,
with the note "assumed caffeine-free by composition". The rules are deliberately conservative,
and the researcher should review the output table.

Foods outside the candidate list aren't in the table. The pipeline reports them as
"not_reviewed" unless their food group is declared caffeine-free on the command line.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

FDC_CAFFEINE_ID = 1057

# Ordered rules: (pattern on Korean food name, fdc_id or None, value override, note).
# The first match wins. fdc_id=None with value=0 marks an item assumed caffeine-free by composition.
RULES = [
    (r"콜라비|콜라겐|피냐콜라다|미닛메이드|사이다|환타|암바사|파워에이드|탄산수", None, 0.0, "caffeine-free by composition (name only contains a brand or 'cola' substring)"),
    (r"계피차|구기자차|생강차|쌍화차|인삼차|홍삼차|유자차|대추차|천마차|율무차, 가루|율무차,담터|호두아몬드", None, 0.0, "herbal or grain tea, caffeine-free by composition"),
    (r"크리머|프림|프리마", None, 0.0, "creamer without coffee"),
    (r"화이트 초콜릿", 167571, None, "white chocolate"),
    (r"디카페인커피믹스|디카페인.*믹스", 174127, None, "decaffeinated instant mix with whitener"),
    (r"디카페인", 174133, None, "instant coffee, decaffeinated, powder"),
    (r"물에 탄것", 174130, None, "instant coffee prepared with water"),
    (r"커피믹스|커피가루, 설탕|맥심모카골드\(|카페믹스", 174135, None, "sweetened instant coffee mix (mocha, sweetened) as proxy"),
    (r"커피음료.*(아메리카노|더블랙|원두커피|오리지날원두)", 171890, None, "RTD black coffee approximated by brewed coffee"),
    (r"커피음료|커피, 캔|커피우유|가공우유, 커피맛|모카치노", 171880, None, "RTD milk-based sweetened coffee"),
    (r"에스프레소", 171891, None, "espresso"),
    (r"아메리카노\(2샷\)", 171890, None, "brewed coffee (Korean americano assumed similar strength)"),
    (r"^커피, 원두$", 171890, None, "brewed coffee (unit check recorded in the local report: the recorded amount is the brewed beverage, not beans)"),
    (r"커피분말|커피,분말|커피가루, 인스턴트", 171893, None, "instant coffee, regular, powder"),
    (r"에너지드링크|고카페인|핫식스", 174821, None, "energy drink"),
    (r"레드불", 173210, None, "Red Bull"),
    (r"저칼로리콜라|제로", 175099, None, "low-calorie cola with caffeine"),
    (r"^탄산 음료, 콜라|^콜라,", 174852, None, "cola, regular"),
    (r"녹차, 현미", 171917, None, "green tea brewed (genmaicha likely lower; assumption)"),
    (r"^녹차$", 171917, None, "green tea, brewed"),
    (r"우롱차", 174120, None, "oolong tea, brewed"),
    (r"보이차", 173227, None, "pu-erh approximated by black tea, brewed"),
    (r"홍차, 복숭아, 가루|홍차음료,분말", 175089, None, "instant tea, sweetened powder"),
    (r"홍차, 복숭아, 캔|홍차음료|아이스캔", 174144, None, "black tea, ready to drink"),
    (r"^홍차", 173227, None, "black tea, brewed"),
    (r"드림카카오72|카카오72", 170273, None, "dark chocolate 70–85%"),
    (r"56%드림카카오", 170271, None, "dark chocolate 45–59%"),
    (r"다크 초콜릿", 170274, None, "dark chocolate NFS"),
    (r"^초콜릿|^초콜렛|^초콜릿,|^초콜렛,", 167587, None, "milk chocolate"),
    (r"시럽, 초콜릿", 168835, None, "chocolate syrup"),
    (r"케이크, 초콜릿", 174934, None, "chocolate cake"),
    (r"아이스크림, 초콜릿맛", 168809, None, "chocolate ice cream"),
    (r"셰이크, 초콜릿맛", 170883, None, "chocolate milk shake"),
    (r"오레오", 172718, None, "chocolate sandwich cookie"),
    (r"초콜렛드링크|우유속에코코아", 170879, None, "chocolate milk"),
    (r"코코아", 174122, None, "cocoa mix powder (pure cocoa powder would be higher; assumption)"),
]


def load_fdc(zip_path: Path) -> pd.DataFrame:
    z = zipfile.ZipFile(zip_path)
    d = [n for n in z.namelist() if n.endswith("/")][0]
    fn = pd.read_csv(z.open(d + "food_nutrient.csv"), usecols=["fdc_id", "nutrient_id", "amount"])
    food = pd.read_csv(z.open(d + "food.csv"), usecols=["fdc_id", "description"])
    c = fn[fn.nutrient_id == FDC_CAFFEINE_ID].merge(food, on="fdc_id")
    return c.set_index("fdc_id")


def build(template: pd.DataFrame, fdc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in template.itertuples():
        name = str(r.food_name)
        out = {"food_code": str(r.food_code).zfill(5), "food_name": name, "caffeine_mg_per_100g": None,
               "status": "unknown", "source": "", "note": "no rule matched; content not established"}
        for pat, fid, val, note in RULES:
            if re.search(pat, name):
                if fid is None:
                    out.update(caffeine_mg_per_100g=val, status="category", source="composition", note=note)
                else:
                    out.update(caffeine_mg_per_100g=float(fdc.loc[fid, "amount"]), status="category",
                               source=f"USDA FDC SR Legacy fdc_id {fid}: {fdc.loc[fid, 'description']}", note=note)
                break
        rows.append(out)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", type=Path, default=Path("local/caffeine_content_template.csv"))
    ap.add_argument("--fdc-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("local/caffeine_content.csv"))
    a = ap.parse_args(argv)
    t = pd.read_csv(a.template, dtype={"food_code": str}, encoding="utf-8-sig")
    tab = build(t, load_fdc(a.fdc_zip))
    tab.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(tab.status.value_counts().to_dict(), f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
