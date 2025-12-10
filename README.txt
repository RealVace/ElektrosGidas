Problema ir tikslai:
Sukurti interaktyvią interneto aplikaciją, kuri padėtų elektros vartotojams analizuoti savo vartojimo duomenis. Pagrindiniai tikslai:
1) vizualizuoti istorines vartojimo tendencijas ir išlaidas; 
2) automatiškai aptikti neįprastus vartojimo šuolius (anomalijas); 
3) prognozuoti ateinančių metų vartojimą ir kaštus naudojant ML modelį; 
4) suteikti vartotojui automatizuotas įžvalgas ir atsakymus į klausimus per Q&A sąsają.

Idėja yra, kad šitas app būtu naudojamas pavyzdžiui "ignitis" puslapyje, kur kompanija jau turi duomenis apie naudotoją ir jie tiesiog yra atvaizuojami, kad vartotojas galėtu domėtis duomenimis.

Duomenų paruošimas:
Duomenys yra nuskaitomi iš parquet failo.

Konvertuojami stulpelių tipai, ypač 'date_time' į datetime objektą.

Pašalinamas 2023 m. rugpjūčio mėnesio duomenys nes jie dažnai yra tušti.

Sukuriami papildomi stulpeliai analizei: 'Mėnuo_Nr', 'Metai', 'Laikotarpis', 'SortKey', 'Valanda'.

Trūkstamos generacijos reikšmės ('g_kwh') užpildomos nuliu, laikoma, kad jokia generacija nedaroma.


NLP metodų pasirinkimai

Pasirinktas modelis ('paraphrase-multilingual-MiniLM-L12-v2'). Tai yra modernus metodas, kuris tekstą paverčia vektoriais (embeddings), kurie yra apskaičiuojami ir pagal patį kontekstą, o ne tik paviršinius raktinius žodžius.

Buvo galima naudoti klasikinius metodus kaip TF-IDF. Tačiau šie metodai yra paremti raktinių žodžių atitikimu ir neatsižvelgia į kontekstą ar sinonimus. Jie būtų neefektyvūs, jei vartotojas užduotų klausimą savais žodžiais.

Sistemos paleidimo metu visa žinių bazė ('ziniu_baze.txt') yra perleidžiama per Sentence Transformer modelį, ir gauti vektoriai išsaugomi.

Kai vartotojas įveda klausimą, jo tekstas taip pat paverčiamas vektoriumi.

Vartotojo klausimo vektorius yra lyginamas su visais žinių bazės vektoriais naudojant kosinusų panašumą. Atsakymas, kurio vektorius yra artimiausias klausimo vektoriui, yra grąžinamas vartotojui. Nustatytas 0.25 panašumo slenkstis, kad sistema negrąžintų visiškai nesusijusių atsakymų.

Antrasis NLP komponentas yra taisyklėmis paremtas NLG (Natural Language Generation), kuris naudojamas automatiškai generuoti tekstines įžvalgas ir pilną .docx ataskaitą, paverčiant skaitinius duomenis (pvz., anomalijų skaičių, prognozes) į žmogui suprantamą tekstą.

Papildomas AI/ML modulis

Anomalijų detektorius: Naudojamas nesupervizuoto mokymosi algoritmas IsolationForest. Modelis apmokomas kiekvieno mėnesio duomenims atskirai, kad identifikuotų statistiškai neįprastus elektros suvartojimo šuolius. Rezultatai papildomai filtruojami, kad anomalijomis būtų laikomi tik tie šuoliai, kurie viršija mėnesio vidurkį bent du kartus.

Prognozavimo sistema: Naudojamas supervizuoto mokymosi algoritmas RandomForestRegressor. Modelis apmokomas su istoriniais duomenimis, naudojant laiko eilutės požymius (paros, savaitės, metų cikliškumas, paverstas į sin/cos reikšmes), kad prognozuotų elektros suvartojimą 2026 metams 15 minučių intervalu.

Išvados

Sistemos ribos:
AI prognozė yra tik spėjimas, kuris negali numatyti gyvenimo būdo pokyčių ar ekstremalių oro sąlygų. Taip pat Q&A asistento žinios yra apribotos ziniu_baze.txt failo turiniu, jis yra labai primityvus ir tikrai reikėtu jį ženkliai tobulinti.

Tobulinimo galimybės:

Išplėsti Q&A asistento žinių bazę, arba naudoti API.

Atlikti formalų Q&A modelio vertinimą ir parinkti optimalų panašumo slenkstį. Taip pat reiktu vertinimo ir kitiems modeliams (pvz. RandomForestRegressor naudoja 200 medžių, reiktu įdėti testą, kad pažiūrėtu ar kitoks medžių kiekis yra optimalesnis)

Reikia daugiau dinamiškumo, kad pavyzdžiui modelis galėtu atsakyti į klausymus atsižiūrint į naudotojo duomenis

Reikėtu panaudoti normalų NLG ai modeli ataskaitų generacijai.