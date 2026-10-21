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
| B2. Liu et al. (2025) | GPT-2 + steganographic coding, tanpa konteks percakapan | Koherensi antargiliran, distinguishability level percakapan |

Label "A" dipakai untuk varian ablation dan "B" untuk baseline eksternal, supaya keduanya tidak tertukar di bab hasil.

## Metrik

| Kelompok | Metrik | Varian |
|---|---|---|
| Naturalness: human eval | Grammar, continuity, clarity, ambiguity | A1, A2, A4, B1, B2 + percakapan asli |
| Naturalness: FED (DialoGPT) | Turn-level: interesting, coherent, relevant, understandable. Dialogue-level: topic depth, diversity, flexibility, error recovery | Semua A dan B + percakapan asli (referensi) |
| Indistinguishability attack | ROC-AUC, balanced accuracy, adversarial advantage | Semua A dan B |
| Key-guessing attack | Success@1, MRR, Success@k (rank kunci benar di antara *N* kandidat) | Semua A dan B |
| Leakage | Plaintext distinguishability, context leakage, key recovery | Semua A dan B |

Semua hasil dilaporkan keseluruhan **dan** per kelompok panjang dialog: pendek (≤ 6 giliran) vs panjang (≥ 10 giliran).
Efek graf diharapkan baru terlihat pada dialog panjang.

Validasi implementasi (bukan RQ, tetapi wajib lolos): exact recovery 100% dengan kunci benar, latency encode/decode, dan
cakupan panjang seed.

## Keputusan yang masih terbuka

- [x] Format graf di prompt LM dan cara ekstraksinya dari pesan hasil dekode (lihat *Dialogue graph*)
- [ ] Batas ukuran graf final (G1–G3), dipilih setelah DTE dan LoRA tersedia
- [ ] Ekstraktor graf final: spaCy unggul secara intrinsik; konfirmasi secara ekstrinsik (koherensi, leakage) dengan A4
- [x] Format seed, terminasi, dan penanganan overflow (lihat *DTE*)
- [ ] Panjang seed final (base: 256 bit mencakup 99,06%, 384 bit 100% sampel validation), dipilih ulang setelah LoRA
- [ ] Penanganan decoy yang kehabisan seed (terpotong): ukur ulang setelah LoRA; opsi *n* lebih besar atau aturan terminasi lain
- [x] Mode AES dan derivasi kunci (lihat *DTE*: AES-256-CTR, Argon2id)
- [ ] *N* kandidat kunci untuk key-guessing, dan skor ranking attacker (likelihood LM, output distinguisher)
- [ ] Arsitektur distinguisher (fitur statistik, MGT detector, classifier fine-tuned) dan rasio real:decoy di `attack_train`
- [ ] Human eval: jumlah dialog dan evaluator, skala (Likert 1–5?), blind dan acak (asli dicampur decoy), inter-rater agreement (Krippendorff's α)
- [ ] Detail implementasi B1 dan B2 dari paper aslinya (bahasa data, hyperparameter, kode tersedia atau tidak)
- [ ] Adapter format transkrip ke input FED/DialoGPT (separator `<|endoftext|>`)
