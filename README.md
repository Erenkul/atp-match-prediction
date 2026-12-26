# ATP Maç Sonucu Tahmini

CMPE363 dersi için bir makine öğrenmesi çalışması: bir ATP tenis maçını hangi oyuncunun
kazanacağını, maç başlamadan bilinen bilgilerle (turnuva, zemin, tur, oyuncuların
sıralaması ve ATP puanı) tahmin etmek.

## İçerik

- **Veri hazırlama:** Eksik puanlar (`-1`) boş değer sayılır; oyuncular adlarına göre A ve B
  olarak sıralanır, böylece hedef ("A kazandı mı?") ilk sütundaki oyuncuya göre kaymaz.
- **Zamana göre ayırma:** Maçlar tarihe göre dizilir; ilk ~%80 eğitim, kalanı test. Aynı
  günün maçları hep aynı tarafta kalır, gelecekten bilgi sızmaz.
- **Ön işleme:** medyanla doldurma ve eksiklik işareti, kategoriler için one-hot,
  sıralama ve puan için standartlaştırma (`ColumnTransformer` + `Pipeline`).
- **Modeller:** "daha iyi sıralı oyuncu kazanır" kuralına karşı k-NN, Gaussian Naive Bayes,
  Logistic Regression, Decision Tree, Random Forest ve Linear SVM; hiperparametre denemeleri
  ve karışıklık matrisleri.
- **Ek deneme:** oyuncunun son 5 maçtaki formu (genel ve zemine göre) girdi olarak eklenir.

Sonuç: Modellerin hepsi sıralama kuralının (~%64 doğruluk) çevresinde kalıyor. Maç öncesi
bu bilgilerle ondan belirgin biçimde iyi tahmin zor.

## Web sitesi

**https://erenkul.github.io/atp-match-prediction/**

Modelin test dönemindeki (Haziran 2021 – Kasım 2026, 13.819 maç) her tahmini gerçek sonuçla yan
yana gösterir: tahmin edilen kazanan, modelin güveni, gerçek kazanan ve tutup tutmadığı. Oyuncu,
turnuva, zemin ve yıla göre süzülebilir; "sürpriz" süzgeci modelin %70'ten fazla emin olup
yanıldığı maçları listeler. Kasım 2026 Davis Cup maçları ayrı bir tabloda durur. "Kendi maçını
dene" kutusu tarayıcıda yeni bir tahmin yapar: oyuncunun adının bir kısmını yazmak yeter, sıralama
ve puan son maçından gelir ve değiştirilebilir. Etkenler seçilebilir: yalnız sıralama, ATP puanı
ve maç koşulları (zemin, salon ya da açık hava, turnuva seviyesi, tur, set sayısı, turnuva). Her
seçim, not defterindeki gibi yalnız o sütunlarla eğitilmiş ayrı bir modelle hesaplanır.

Site `docs/` klasöründedir ve GitHub Pages ile yayınlanır. Verisini `build_site.py` üretir: not
defterindeki seçili modeli (Logistic Regression, C=0,1, sıralama + ATP puanı) aynı zamana göre
ayrımla eğitir ve `docs/data/` içine yazar. Veri değişirse yeniden çalıştırın:

```bash
python build_site.py
```

## Klasörler

| Yol | Ne |
|---|---|
| `analysis.ipynb` | Bütün çalışma: veri inceleme, ön işleme, modeller, sonuçlar |
| `data/raw/atp_tennis.csv` | 2000'den Kasım 2026'ya ATP maçları (~69 bin satır) |
| `data/processed/davis_cup_test.csv` | Modeli yeni maçlarda denemek için Kasım 2026 Davis Cup maçları, form sütunlarıyla |
| `build_site.py` | Web sitesinin tahmin verisini üretir (`docs/data/*.json`) |
| `docs/` | Web sitesi: `index.html`, `app.js`, `style.css` ve veri |
| `train.py` | Eğitimi betik olarak çalıştırmak için ayrılmış yer (şimdilik boş) |
| `requirements.txt` | Sürümleri sabitlenmiş paketler |

## Çalıştırma

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Sonra `analysis.ipynb` dosyasını Jupyter ya da VS Code ile açıp çekirdek olarak `.venv`'i
seçin ve hücreleri sırayla çalıştırın. Not defteri veriyi `data/` klasöründen göreli yolla
okur, bu yüzden depo kökünden açılmalıdır.
