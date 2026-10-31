# Desain Eksperimen

Turunan dari bagian *Evaluasi dan Pengujian* di [proposal.pdf](proposal.pdf). Dokumen ini menetapkan apa yang dibandingkan,
pada data apa, dan dengan metrik apa, sebelum implementasi DTE dimulai.

## Research questions

| RQ | Pertanyaan | Dijawab dengan |
|---|---|---|
| RQ1 | Seberapa jauh graph-conditioned stateful LM-DTE meningkatkan *contextual naturalness* dan koherensi antargiliran decoy? | Human evaluation + FED |
| RQ2 | Seberapa tahan skema HE ini terhadap distinguishability attack dan key-guessing attack dibanding baseline? | Attack suite (B1, B2 vs A4) |
| RQ3 | Bagaimana kontribusi graph dan stateful update, sendiri-sendiri dan bersama, terhadap naturalness dan keamanan? | Ablation A1–A5 dengan metrik RQ1 + RQ2 |

## Data

Hasil `notebooks/02_preprocessing.ipynb` (`data/processed/`):

| Split | Dialog | Dipakai untuk |
|---|---|---|
| `train` | 8.779 | Fine-tuning LoRA |
| `validation` | 970 | Early stopping / tuning LoRA |
| `attack_train` | 966 | Melatih distinguisher dan attacker; tidak pernah dilihat LoRA |
| `test` | 996 | Semua evaluasi akhir (RQ1–RQ3) |

Tidak ada utterance ≥ 8 kata yang dibagi antar split.

## Ablation (RQ3)

| Varian | Riwayat teks | Dialogue graph | Konteks LM di giliran *i* | Tujuan |
|---|---|---|---|---|
| A1. Stateless | Tidak | Tidak | Header | Titik nol |
| A2. Stateful (text) | Jendela *k*, diperbarui | Tidak | Header + *k* giliran terakhir | Efek stateful |
| A3. Static graph | Tidak | Dibangun dari giliran 1 hasil dekode, lalu dibekukan | Header + graf beku | Efek graf tanpa update |
| A4. Proposed | Jendela *k*, diperbarui | Diperbarui tiap giliran | Header + graf terkini + *k* giliran terakhir | Metode lengkap |
| A5. Full history (referensi) | Seluruh riwayat | Tidak | Header + semua giliran | Batas atas konteks teks |

Definisi:
- **Stateful update:** konteks (jendela teks dan/atau graf, mana yang ada) diperbarui dengan setiap giliran hasil dekode.
- **Graph:** representasi terstruktur (speaker, entitas, topik) yang **selalu dibangun dari pesan hasil dekode dengan kunci
  yang sama**, tidak pernah dari plaintext asli. Pada A3 graf dibangun dari giliran pertama sehingga tetap deterministik
  dari output dan tidak butuh bit seed tambahan.

Aturan yang sama untuk semua varian:
- *k* sama untuk A2 dan A4. Default *k* = 2 (EDA: 18,7% giliran merujuk ke luar jendela); *k* = 4 sebagai uji sensitivitas.
- Model (Qwen2.5 + LoRA yang sama), panjang seed, dan sampel dialog test sama. Yang berubah hanya konteks.
- LoRA dilatih dengan *context dropout* (graf dan/atau riwayat kadang dihilangkan) supaya satu adapter melayani semua varian
  dengan adil.

### Dialogue graph

Implementasi di `src/graph.py`, perbandingan intrinsik di `notebooks/03_graph_extraction.ipynb`.

- **Konstruksi:** fakta diekstrak per pesan tanpa melihat pesan lain, lalu graf diperbarui secara append-only. Graf untuk
  giliran *i* hanya memakai giliran < *i*. Ekstraktor harus deterministik (sudah diuji: antar proses, invariansi batch,
  round-trip penyimpanan). Exact recovery seluruh sistem tetap diuji terpisah setelah DTE ada.
- **Ekstraktor:** `rule` (baseline: span kapital + akronim, topik non-stopword, tanpa relasi) vs `spacy` (utama: NER,
  lemma nomina, relasi subjek–verba–objek). Subjek relasi: I/we → pembicara, you → lawan bicara, kalimat perintah →
  lawan bicara, selain itu subjek gramatikal.
- **Format di prompt** (blok dihilangkan sama sekali kalau graf kosong atau varian tanpa graf):

  ```
  [DialogueGraph]
  Topics: bus, line, stop
  Entities:
  - Georgetown | speaker=A | turn=9
  Relations:
  - (B, wait in, line)
  - (B, see, White House)
  [/DialogueGraph]
  ```

  Entitas yang sudah muncul sebagai objek relasi tidak ditulis ulang. Topik: 5 lemma paling sering.
- **Batas ukuran** (jumlah entitas dan relasi terbaru): G1 = 5, G2 = 10, G3 = 20. G4 (tanpa batas) tidak dipakai karena
  identik dengan G3 di 99,5% giliran. G0 (tanpa graf) = A2. Dipilih dengan A4 di `validation`.
- **Hasil intrinsik (validation, k=2, G2):** cakupan kata jarak jauh spaCy 65,7% vs rule 34,9%; token graf 59 vs 27.

Cara membaca hasil:

| Perbandingan | Yang dijawab |
|---|---|
| A2 vs A1 | Kontribusi riwayat teks |
| A3 vs A1 | Kontribusi graf statis |
| A4 vs A2 | Kontribusi graf di atas riwayat teks (inti RQ3) |
| A4 vs A3 | Kontribusi pembaruan state saat graf sudah ada |
| (A4 − A3) vs (A2 − A1) | Interaksi graf × stateful ("jointly") |
| A4 vs A5 | Apakah graf + jendela pendek menyamai riwayat penuh dengan konteks lebih kecil |

## DTE

Implementasi di `src/dte.py` (coder) dan `src/context.py` (prompt per varian), validasi di `notebooks/04_dte.ipynb`.
Mekanisme coding tidak bergantung pada model: model base dan model hasil LoRA dipakai lewat antarmuka yang sama.

- **Seed:** integer *n* bit (`n/8` byte big-endian), tanpa header, panjang, padding, atau checksum, sehingga setiap string
  *n* bit adalah seed valid. Panjang tetap per pesan, jadi panjang ciphertext tidak membocorkan panjang pesan.
- **Coding:** arithmetic coding di interval integer eksak `[L, L+R)` dalam `[0, 2^n)`. Distribusi LM dikuantisasi ke
  frekuensi integer dengan total `2^32` (minimal 1 per token yang diizinkan). Encode memilih seed seragam di interval
  akhir pesan; decode memilih token yang sub-intervalnya memuat seed.
- **Bagian yang di-encode:** `" {text}\n"` dengan tokenisasi kanonik Qwen. Akhir pesan = token terminal (byte-nya
  diakhiri tepat satu newline, mis. `.Ċ`), karena Qwen menggabungkan newline dengan tanda baca. Token yang tidak mungkin
  muncul di pesan ternormalisasi berfrekuensi 0.
- **Kapasitas:** langkah hanya diambil selama `R ≥ 2^16`, maks. 256 token. Pesan yang tidak muat → error; tidak ada
  truncation diam-diam atau seed berpanjang variabel. Decoder yang kehabisan seed mengembalikan teks terpotong.
- **Exact recovery:** encoder dan decoder menjalankan loop yang sama (prefill + satu forward ber-KV-cache per token,
  batch 1, deterministic algorithms) dan konteks dibangun dari teks hasil dekode. Asumsi: encode dan decode di
  lingkungan software dan hardware yang sama, karena logits lintas GPU tidak dijamin bit-identik.
- **Hasil (base, validation, n = 256):** exact recovery 100% (A1–A5, 1.040 pesan) termasuk lintas proses; cakupan 99,06%;
  latency ±0,4 s per pesan di RTX 3060.
- **Leakage decoy yang ikut diukur** (sinyal penolakan kunci tanpa model): decoy terpotong (4,4% A4, 7,5% A1 pada base),
  tokenisasi non-kanonik, dan teks tidak ternormalisasi. Ketiganya dilaporkan bersama metrik leakage RQ2.
- **AES** (`src/cipher.py`, validasi `notebooks/05_aes.ipynb`): AES-256-CTR di atas seed, nonce 16 byte acak per giliran,
  ciphertext selalu 48 byte (nonce + seed), tanpa tag, MAC, atau padding, karena keduanya membuat kunci salah terdeteksi
  tanpa melihat decoy. Kunci 32 byte dari Argon2id (t = 3, m = 64 MiB, p = 4) dengan salt 16 byte per percakapan
  (publik); parameter KDF adalah konstanta skema. Kunci salah selalu menghasilkan seed 32 byte yang seragam, apa pun seed
  aslinya, lalu DTE men-decode-nya menjadi decoy. Konsekuensi yang disengaja: ciphertext malleable (tanpa integritas).

## Baseline eksternal (RQ2)

Diimplementasi ulang pada `test` DailyDialog dengan normalisasi yang sama.

| Baseline | Pendekatan | Kelemahan yang diuji |
|---|---|---|
| B1. Firza & Barmawi (2026) | Decoy chat berbasis KeyBERT + ELECTRA, identifier dari pesan asli | Kebocoran struktur pesan asli (leakage), ketahanan terhadap distinguisher |
| B2. Liu et al. (2025) | GPT-2 medium + SAAC (δ = 0.01), tanpa konteks percakapan | Koherensi antargiliran, distinguishability level percakapan, cakupan pesan nyata |

Label "A" dipakai untuk varian ablation dan "B" untuk baseline eksternal, supaya keduanya tidak tertukar di bab hasil.

### Implementasi B2

Liu et al. menguji empat skema (SAAC, bin, Huffman, arithmetic). Yang dipakai hanya SAAC, skema terbaik di Tabel I
mereka. Bin dan Huffman hanya memakai sebagian kecil vocabulary (token paling probable per bin, atau pohon dengan
kedalaman 7), sehingga sebagian besar pesan nyata tidak bisa di-encode. Arithmetic tanpa truncation sudah tercakup oleh
DTE varian A. Parameter mengikuti implementasi SAAC asli (Shen et al., 2020, repo StegaText) yang memakai model dan δ
yang sama dengan Liu et al.

- **Model:** `gpt2-medium` tanpa fine-tuning. **Prompt:** hanya token `<|endoftext|>`, tanpa header, speaker tag, atau
  riwayat (varian `B2` di `src/context.py`).
- **Truncation per langkah** (`saac_mask` di `src/dte.py`): dari token yang diizinkan `MessageVocab`, ambil top
  max(50, nucleus) token, dengan nucleus = prefix terkecil yang massanya ≥ 2^-δ. Akibatnya KL distribusi terpotong
  terhadap LM ≤ δ bit. Sisanya sama dengan DTE varian A: kuantisasi integer 2^32, seed 256 bit, AES-256-CTR.
- **Beda dengan aslinya:** (1) cutoff 1/R di StegaText tidak dipakai, karena kuantisasi di sini sudah memberi slot
  tidak kosong ke setiap token yang tersisa; (2) token yang melewati batas nucleus ikut disimpan supaya batas KL ≤ δ
  terpenuhi; (3) format pesan `" {text}\n"` dan token terminal sama dengan varian A, supaya decoy dibandingkan dengan
  aturan yang sama.
- **Pesan di luar support:** pesan yang salah satu tokennya terpotong tidak bisa di-encode dengan seed apa pun
  (`OutOfSupportError`). `scripts/eval_dte.py --saac-delta 0.01` melaporkan persentasenya sebagai `saac_support`, dan
  angka ini ikut dilaporkan sebagai kelemahan B2.

## Metrik

| Kelompok | Metrik | Varian |
|---|---|---|
| Naturalness: human eval | Grammar, continuity, clarity, ambiguity | A1, A2, A4, B1, B2 + percakapan asli |
| Naturalness: FED (DialoGPT) | Turn-level: interesting, coherent, relevant, understandable. Dialogue-level: topic depth, diversity, flexibility, error recovery | Semua A dan B + percakapan asli (referensi) |
| Indistinguishability attack | ROC-AUC, balanced accuracy, adversarial advantage | Semua A dan B |
| Key-guessing attack | Success@1, MRR, Success@k (rank kunci benar di antara *N* kandidat) | Semua A dan B |
| Leakage | Plaintext distinguishability, context leakage, key recovery | Semua A dan B |

Semua hasil dilaporkan keseluruhan **dan** per kelompok panjang dialog: 8 giliran vs 10 giliran.
Efek graf diharapkan baru terlihat pada dialog panjang.

### Implementasi FED

`scripts/eval_fed.py` mengikuti implementasi referensi FED (Mehri & Eskenazi, 2020; `fed.py` di repo Shikib/fed) dengan
`microsoft/DialoGPT-large`: daftar follow-up positif/negatif yang sama, giliran dipisah `<|endoftext|>`, dan skor kualitas
= loss rata-rata follow-up negatif − loss rata-rata follow-up positif (makin tinggi makin baik; daftar kosong bernilai 0).
Kualitas turn-level dihitung per giliran i ≥ 1 dengan konteks giliran ≤ i lalu dirata-rata; dialog-level dihitung
sekali per percakapan. Semua 18 kualitas disimpan; yang dilaporkan di bab hasil adalah delapan kualitas di tabel atas.

- **Skor utama = kondisional:** loss = rata-rata NLL token follow-up saja, dengan percakapan sebagai konteks, sesuai
  definisi di paper FED. Kode referensi (`fed.py`) memakai loss seluruh string *termasuk konteks*. Untuk kualitas
  yang daftar positifnya kosong (relevant, correct, coherent, error recovery, consistent, diverse, depth, understand),
  skor referensi lalu hampir sama dengan perplexity percakapan itu sendiri, sehingga teks yang aneh bagi DialoGPT
  justru mendapat skor *lebih tinggi*. Di smoke test, decoy B2 (teks web acak) mendapat coherent +2,6 di atas
  percakapan asli. Skor referensi tetap dihitung (`scores_reference.csv`) hanya sebagai pembanding.
- **Coherent** di FED hanya ada di level dialog, jadi "coherent" di tabel atas memakai skor dialog-level.
- **Input:** decoy dari `scripts/eval_dte.py` (`decoys.jsonl`, termasuk `--decoys-only`) dan percakapan asli `test`
  dengan ≥ *n* giliran yang dipotong menjadi *n* giliran. Skor FED bergantung pada panjang, jadi yang dibandingkan
  selalu percakapan dengan jumlah giliran sama (`--turns`, default 8, sama dengan `--decoy-turns`). Untuk kelompok
  10 giliran, decoy dan referensi dibuat ulang dengan `--decoy-turns 10` dan `--turns 10`.
- **Ukuran sampel:** *n* = semua dialog `test` yang memenuhi syarat panjang (478 untuk 8 giliran), dan jumlah decoy per
  sumber disamakan dengan *n*. Hasil 8 giliran ada di `outputs/fed_478`. Run ini memperluas `outputs/fed_final`
  (300 per sumber) tanpa menghitung ulang: decoy 0–299 dibuat dengan `--seed 42` dan decoy 300–477 dengan
  `--seed 1042` (`decoys_*_extra`). Decoy tambahan dibuat terpisah karena `eval_dte.py` mengambil seed semua varian dari
  satu RNG, sehingga `--n-decoy 478` akan mengubah decoy A2–A4 lama. Penggabungan ada di `scripts/merge_fed_478.py`.
- **Kelompok panjang:** 8 dan 10 giliran, masing-masing dengan semua dialog `test` yang memenuhi syarat dan jumlah
  decoy per sumber yang sama: *n* = 478 (`outputs/fed_478`) dan 322 (`outputs/fed_t10`). Decoy 10 giliran dibuat dengan
  `--seed 42` dan pengaturan lain sama dengan 8 giliran. Selisih A4 − A2 per panjang ada di
  `outputs/length_analysis` (`scripts/length_analysis.py`, T = 1) dan `outputs/temperature/length_analysis` (pada T*,
  metode akhir; ditambah selisih AUC S1/S2/S4, lihat *Kalibrasi temperatur*).
- **Beda lain dengan referensi:** percakapan dijalankan sekali dan KV cache-nya dipakai bersama oleh semua follow-up
  (loss referensi identik dengan perhitungan string penuh di smoke test). Konteks yang tidak muat 1024 token bersama
  follow-up terpanjang dipotong dari kiri. Persentase konteks terpotong dilaporkan per sumber.
- **Uji statistik:** rata-rata per sumber dengan CI 95% bootstrap, dan selisih decoy − asli dengan CI 95% bootstrap
  (tidak berpasangan).

### Metrik leksikal jarak jauh (eksploratif)

Ditambahkan setelah hasil FED 8 giliran, jadi bersifat eksploratif, bukan bagian dari rencana awal. Tujuannya mengukur
tanpa model apakah decoy merujuk kembali ke isi yang sudah keluar dari jendela teks k = 2, yang hanya bisa dibawa oleh
graf. Dihitung per dialog oleh `scripts/lexical_longrange.py`:

- **Content word:** token huruf kecil `[a-z']+`, panjang > 2, bukan stopword (`ENGLISH_STOP_WORDS` sklearn), sebagai
  himpunan per giliran.
- **adj:** proporsi giliran i ≥ 2 (1-based) yang berbagi ≥ 1 content word dengan giliran i − 1.
- **lr_any:** proporsi giliran i ≥ 4 yang memuat content word yang tidak ada di giliran i − 1 dan i − 2 tetapi ada di
  salah satu giliran ≤ i − 3 (rujukan di luar jendela k = 2).
- **lr_share:** untuk tiap giliran i ≥ 4 yang punya content word, proporsi content word-nya yang memenuhi syarat lr_any;
  dirata-rata per dialog.
- **Pelengkap:** kata per giliran, distinct-1, distinct-2 (bigram di dalam giliran), dan proporsi giliran yang diakhiri
  "?".

Dialog asli adalah dialog yang sama dengan yang dinilai FED pada panjang itu, dipotong ke panjang yang sama. Yang
dilaporkan adalah rata-rata per sumber dan selisih A4 − A2, A2 − asli, A4 − asli dengan CI 95% bootstrap (5000
resample, tidak berpasangan, seed tetap).

### Evaluasi keamanan (RQ2, bagian keamanan RQ3)

`scripts/eval_security.py`, hasil di `outputs/security` (`summary.md`, `scores.csv` skor per dialog per penyerang,
`kg.csv` rank per percakapan asli). Penyerang mengoperasionalkan tiga strategi Liu et al. (2025) ditambah satu
penyerang yang mengetahui skema (prinsip Kerckhoffs; Juels & Ristenpart, 2014). Tidak ada data baru: yang diserang
adalah decoy A1–A4 dan B2 yang sama dengan evaluasi FED, pada 8 giliran (utama, *n* = 478) dan 10 giliran (*n* = 322),
melawan dialog asli `test` yang sama dengan FED pada panjang itu. Daftar sumber adalah argumen (`--sources`), jadi B1
bisa ditambahkan setelah diimplementasi.

- **S1 statistik (Liu #1):** kata per giliran, distinct-1, distinct-2, proporsi giliran berakhiran "?", rata-rata
  panjang kata (karakter), proporsi tanda baca.
- **S2 kelancaran (Liu #2):** log-perplexity dialog menurut `gpt2-large` (LM independen) atas transkrip
  "A: …\nB: …", NLL dirata-rata atas token isi pesan saja.
- **S3 divergensi (Liu #3):** D_KL distribusi unigram (token huruf kecil) korpus asli vs korpus decoy per sumber,
  add-one smoothing atas vocab gabungan, kedua arah. D_KL adalah ukuran korpus, jadi dibandingkan terhadap distribusi
  nol, bukan diberi CI. Distribusi nol didapat dari uji permutasi: dialog asli dan decoy digabung, label diacak 1000 kali
  dengan ukuran kelompok tetap. Yang dilaporkan adalah D_KL observasi, persentil 95% distribusi nol, dan p-value
  (1 + #nol ≥ observasi) / 1001. Lantai noise: D_KL antara dua belahan acak berukuran sama dari dialog asli, dirata-rata
  atas 1000 pembagian, dengan vocab dan smoothing yang sama. Tiap belahan berisi setengah jumlah dialog kelompok
  observasi. CI bootstrap tidak dipakai karena D_KL plug-in bias ke atas saat dialog di-resample dengan pengembalian.
  S3 bukan penyerang per kandidat, jadi tidak dipakai untuk key-guessing.
- **S4 likelihood DTE (penyerang tahu skema):** rata-rata bits per pesan dan bits per token kandidat menurut model dan
  konteks skema yang diserang (A1–A4: Qwen2.5-0.5B + LoRA `lora_base_r16_lr0.0001`, konteks varian masing-masing, k = 2,
  G = 10, spaCy; B2: `gpt2-medium` tanpa konteks). Konteks dibangun dari riwayat kandidat itu sendiri, dan percakapan
  asli diskor ulang di bawah konteks tiap varian. Bits memakai mask pesan dan kuantisasi 2^-32 yang sama dengan
  `src/dte.py`, dengan logits dari satu forward pass per pesan (selisih terhadap `DTE.encode` < 0,001 bit pada sampel).
  Untuk B2, distribusinya `gpt2-medium` *tanpa* truncation SAAC. Ini pendekatan, dan dicatat di summary bersama
  persentase SAAC support yang sudah ada.
- **Distinguisher (S1, S2, S4):** logistic regression dengan standardisasi fitur, 5-fold stratified CV (seed 42),
  kelas seimbang (label 1 = decoy). Scaler dan model hanya di-fit di fold latih, dan semua skor yang dilaporkan adalah
  prediksi out-of-fold. Metrik: ROC-AUC dan akurasi, masing-masing dengan CI 95% bootstrap (1000 resample). Nilai ideal
  0,5, sesuai metrik akurasi dengan ideal 50% di Xu et al. (2025, *Computers & Security* 157:104592). Ditambah
  balanced accuracy dan adversarial advantage = TPR − FPR pada ambang 0,5 dari probabilitas out-of-fold
  (= 2 × balanced accuracy − 1, ideal 0), serta advantage maksimum (Youden, ambang terbaik di data yang dievaluasi)
  sebagai batas atas, semuanya dengan CI 95% bootstrap (generator terpisah, jadi CI metrik lain tidak berubah;
  `distinguish.csv`).
- **Key-guessing (S1, S2, S4):** untuk setiap percakapan asli, kandidatnya adalah percakapan itu ditambah 99 decoy dari
  sumber yang sama, diambil acak dari pool (seed 42 + indeks). Pool bersama sah karena decoy tidak bergantung pada
  plaintext (seed kunci salah seragam). Kandidat diurutkan menurut probabilitas out-of-fold "asli", dan nilai seri
  dihitung merugikan penyerang. Metrik: Success@1, Success@10 dan MRR, dengan nilai penyerang acak untuk N = 100:
  0,01, 0,10 dan H_100/100 ≈ 0,052. Asumsi: semua kunci kandidat sama mungkin.
- **Tingkat 0 (tanpa model):** persentase dialog decoy yang bisa ditolak (`dialog_rejectable_pct` dari `report.json`
  decoy), untuk 8 dan 10 giliran.
- **Pekerjaan lanjutan:** distinguisher classifier fine-tuned (dilatih pada `attack_train`) dan serangan terhadap B1.

Validasi implementasi (bukan RQ, tetapi wajib lolos): exact recovery 100% dengan kunci benar, latency encode/decode, dan
cakupan panjang seed.

### Kalibrasi temperatur

Hipotesis: decoy mudah dibedakan karena distribusi DTE terlalu datar, sehingga T < 1 (logits / T sebelum mask dan
kuantisasi, `DTEConfig.temperature`, di encode dan decode) membuat decoy lebih sulit dibedakan. Support tidak berubah
(`quantize` tetap memberi setiap token yang diizinkan frekuensi ≥ 1). T dipilih di `validation` saja; `test` hanya untuk
evaluasi akhir. Semua output di `outputs/temperature/` (ringkasan angka di `summary.md`); hasil lama tidak diubah.

- **Cek implementasi:** T = 0,8 exact recovery 100% (A1, A4, 30 dialog `validation`, termasuk decode di proses baru);
  T = 1,0 bit-identik dengan kode tanpa temperatur.
- **Kriteria level token (ditolak sebagai pemilih):** `scripts/temperature_select.py`, teacher-forced pada pesan asli
  `validation`, T* di mana entropi q_T = NLL token asli. Hasilnya T* ≈ 1 (A2–A4 0,997–0,998; A1 tanpa titik potong di
  [0,60; 1,00]): per token, dengan konteks asli, model sudah terkalibrasi.
- **Diagnosis (test, T = 1, A1 dan A4):** `scripts/temperature_decoy.py diag`, bits/token DTE asli vs decoy per posisi
  token di dalam pesan dan per indeks giliran (`diag/by_position.csv`, `diag/by_turn.csv`).
- **Kriteria level decoy (dipakai):** `scripts/temperature_decoy.py select`, 200 decoy `validation` per T ∈ {1,0; 0,9;
  0,8; 0,7} per varian (seed 2042, sama di setiap T; A2/A4 dalam satu run, A1/A3 dalam run lain di
  `decoy_select/a1a3`). T* = T di mana rata-rata bits/token decoy menurut DTE pada T itu sama dengan rata-rata
  bits/token 490 dialog `validation` asli (≥ 8 giliran, dipotong 8), interpolasi linear; tanpa titik potong di grid
  dipakai T = 1 (tanpa ekstrapolasi). Kriteria ini ditetapkan sebelum seleksi. Hasil (dibulatkan 3 desimal untuk test):
  A1 0,966, A2 0,925, A3 0,941, A4 0,922; keempatnya punya titik potong di grid. Titik potong log-PPL `gpt2-large`
  dicatat sebagai pengecekan saja (A1 0,725, A2 0,865, A3 0,759, A4 0,873).
- **Evaluasi keamanan test (8 giliran):** 478 decoy per varian pada T* (`outputs/temperature/decoys_a/{A1..A4}`, seed 42,
  pengaturan lain sama dengan `outputs/fed_478`), `eval_security.py --decoys … --temperature …` dengan S4 pada T yang
  sama (`outputs/temperature/security` untuk A2/A4, `security_a1a3` untuk A1/A3). Perbandingan dengan T = 1
  (`scripts/temperature_compare.py`): AUC S1/S2/S4 dengan CI, selisih AUC (T* − T = 1) dan selisih antar-skenario pada
  T* (A4 − A2, A2 − A1, A4 − A3) dari satu set 2000 resample bootstrap (dialog asli dipasangkan antar-run dan
  antar-skema, decoy di-resample terpisah), key-guessing S@1 dan MRR, D_KL S3, panjang decoy (token per pesan) vs asli,
  dan `dialog_rejectable_pct`.
- **FED test:** decoy T* A1–A4 ditambah decoy B2 lama, 478 per sumber, `eval_fed.py --reuse-real
  outputs/fed_478/progress.jsonl` (skor 478 percakapan asli dipakai ulang), output `outputs/temperature/fed`. Skor
  asli dan B2 identik dengan `outputs/fed_478`. Tabel selisih terhadap asli (CI 95% seperti summary FED lama) untuk
  turn/relevant, turn/understandable, turn/correct, turn/fluent, dialog/coherent, dialog/error recovery, dialog/depth,
  dialog/diverse.
- **Metrik leksikal (8 giliran):** `lexical_longrange.py --run outputs/temperature/fed …`, output `outputs/temperature/lexical`;
  tabel T = 1 vs T* untuk lr_any, lr_share, adj, kata per pesan dan distinct-2.
- **10 giliran:** T* hasil seleksi 8 giliran dipakai apa adanya (tidak dipilih ulang). 322 decoy per varian pada T*
  (`outputs/temperature/t10/decoys_a/{A1..A4}`, `--decoy-turns 10`, seed 42, pengaturan lain sama dengan
  `outputs/temperature/decoys_a`); B2 memakai decoy `outputs/fed_t10` (tidak dibuat ulang). Dialog asli = ID
  `outputs/fed_t10`. Keamanan A1–A4 (S4 pada T*) dan B2 di `outputs/temperature/t10/security`: AUC, balanced
  accuracy, advantage dan advantage maksimum dengan CI, key-guessing, tingkat 0; T = 1 vs T* (pembanding
  `outputs/security`) dan selisih antar-skenario dengan 2000 resample bootstrap seperti 8 giliran. FED di
  `outputs/temperature/t10/fed` (`--reuse-real outputs/fed_t10/progress.jsonl --turns 10 --n-real 322`). Metrik
  leksikal 8 dan 10 giliran pada T* dan tabel A4 − A2 per panjang (8 dimensi FED, lr_any, lr_share, adj, AUC
  S1/S2/S4; plot lr_any dan AUC S2) di `outputs/temperature/length_analysis`.

## Keputusan yang masih terbuka

- [x] Format graf di prompt LM dan cara ekstraksinya dari pesan hasil dekode (lihat *Dialogue graph*)
- [ ] Batas ukuran graf final (G1–G3), dipilih setelah DTE dan LoRA tersedia
- [ ] Ekstraktor graf final: spaCy unggul secara intrinsik; konfirmasi secara ekstrinsik (koherensi, leakage) dengan A4
- [x] Format seed, terminasi, dan penanganan overflow (lihat *DTE*)
- [ ] Panjang seed final (base: 256 bit mencakup 99,06%, 384 bit 100% sampel validation), dipilih ulang setelah LoRA
- [ ] Penanganan decoy yang kehabisan seed (terpotong): ukur ulang setelah LoRA; opsi *n* lebih besar atau aturan terminasi lain
- [x] Mode AES dan derivasi kunci (lihat *DTE*: AES-256-CTR, Argon2id)
- [x] *N* kandidat kunci untuk key-guessing, dan skor ranking attacker (likelihood LM, output distinguisher): N = 100,
  ranking menurut probabilitas out-of-fold "asli" dari S1, S2 dan S4 (lihat *Evaluasi keamanan*)
- [x] Arsitektur distinguisher (fitur statistik, MGT detector, classifier fine-tuned) dan rasio real:decoy di `attack_train`:
  logistic regression atas fitur S1, S2 dan S4, dengan 5-fold CV dan kelas seimbang 1:1 pada dialog `test`.
  Classifier fine-tuned di `attack_train` menjadi pekerjaan lanjutan
- [ ] Human eval: jumlah dialog dan evaluator, skala (Likert 1–5?), blind dan acak (asli dicampur decoy), inter-rater agreement (Krippendorff's α)
- [ ] Detail implementasi B1 dan B2 dari paper aslinya (bahasa data, hyperparameter, kode tersedia atau tidak)
- [ ] Adapter format transkrip ke input FED/DialoGPT (separator `<|endoftext|>`)
