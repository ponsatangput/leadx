# leadx — Fast LSH Ensemble Classifier

> **รุ่นทดลองแบบเลือกเปิด (0.6.0a1):** `leadx.preview.MultiViewBackbone` ใช้เวกเตอร์ 12/6/6 ซ้ำได้หลายโจทย์ PU ดู [คู่มือและข้อจำกัด](RELEASE-PREVIEW.md) ค่าเริ่มต้นและการถอนคำกล่าวอ้างเดิมใน v0.5.0 ไม่เปลี่ยน

> **LEAD** = **L**SH **E**nsemble **A**pproximate **D**ensity

Fast classification บนข้อมูลขนาดใหญ่ (ระดับ 10M rows) ด้วย **Locality-Sensitive Hashing (LSH)** + **seed-based bucket scoring** — เหมาะกับงาน lead scoring / PU ranking ที่มี positive ยืนยันไม่กี่ตัวแต่ข้อมูลมหาศาล

แทนที่จะเรียนรู้ decision boundary แบบ model ทั่วไป `leadx` ใช้ LSH แบ่งข้อมูลเป็น bucket แล้วให้คะแนนแต่ละ bucket จากสัดส่วนของ "seeds" (ตัวอย่างที่มี label) ที่ตกลงไปในนั้น — ทำให้ **fit และ predict เป็น batch operation ล้วน** (matrix multiply + group-by) ไม่มี loop ต่อแถว จึง scale ได้ถึงหลักสิบล้านแถว (วัดจริงที่ 10M: backbone 51s ครั้งเดียว, จัดอันดับประชากรทั้งก้อน ~31s ต่อโจทย์) เชิงทฤษฎีมันคือ **approximate soft-kNN**: bucket-density ในละแวกรหัสเดียวกัน ≈ soft kNN ที่แลกความแม่นของ neighbor จริงกับความเร็วของ hash lookup

```
fit 20,000 seeds × 50 features → 0.4s
predict 1,000,000 rows        → 1.4s
```

## สารบัญ

- [When to use leadx](#when-to-use-leadx) — เลือกให้ถูกงาน (สำคัญ อ่านก่อน)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Modes & options](#modes--options)
- [Auto-tuning](#auto-tuning)
- [Backbone reuse](#backbone-reuse--hash-ครั้งเดียว-หลายโจทย์)
- [Diagnostics](#diagnostics)
- [Save / Load](#save--load)
- [API reference](#api-reference)
- [Benchmarks](#benchmarks)
- [Architecture](#architecture)
- [Known limitations & failure modes](#known-limitations--failure-modes)
- [Examples](#examples)
- [Development](#development)

---

## When to use leadx

leadx ไม่ใช่เครื่องมือทั่วไปที่ชนะทุกงาน — มันแลกความแม่นเล็กน้อยกับความเร็ว, ความเรียบง่ายของโครงสร้าง (model = hash tables), และความสามารถ reuse ข้ามโจทย์ ตัดสินใจตามตารางนี้:

| สถานการณ์ | ใช้ leadx? |
|---|---|
| **PU learning** — มีแต่ positive ยืนยันแล้ว + unlabeled ไม่มี labeled negative | ⚠️ **พิจารณาตาม seed regime** — task-specific LeadX เด่นในบาง few-seed regimes แต่ linear/bagged PU แข็งแรงเมื่อ seeds มากขึ้น; ดู Criteo benchmark |
| **หลายโจทย์บน feature space เดียว** (multi-label, ทดลองหลายนิยาม target, re-score รายวัน) | ⚠️ **เหมาะเมื่อ task-head construction คือคอขวด** — `LeadXBackbone` hash ครั้งเดียว แต่ละโจทย์ ~30ms; scoring ยังคิดแยก และ frozen geometry ไม่ได้ชนะ accuracy อัตโนมัติ |
| ต้อง **deploy เป็น hash table ธรรมดา** ไม่มี model server | ✅ **ใช่** — scoring = bucket lookup บนตารางเล็ก (hyperplane: matmul → lookup; rpforest: traverse tree ~b ชั้นก่อน lookup) |
| ข้อมูล **ใหญ่มาก** ต้องการ predict latency ต่ำ + accuracy พอใช้ | ⚠️ **พิจารณา** — เร็วกว่า kNN มาก แต่ HistGradientBoosting ก็เร็วและแม่นกว่า |
| **two-class มี label ครบและ imbalance รุนแรง** | ⚠️ ไม่เด่นที่ 1:338 หรือ 1:1,000; **preliminary crossover ที่ 1:10,000**: PR +3.3% และ Recall@0.5% +0.5 pp, ชนะ 2/3 splits แต่ interval คร่อมศูนย์; Recall@0.01% ยังแพ้ |
| **imbalanced สุดโต่ง** (positive < ~0.3%) | ⚠️ **ยังไม่ยืนยัน**: Criteo 20 seeds เมื่อเพิ่ม Bagging-SVM และ 5 splits ใหม่ เหลือ PR +1.8% [−8.5,+9.3] และ Recall@0.5% +3.7% [−1.0,+11.9]. Rarity stress test เดิมชนะ PU-naive 5/7 regimes แต่ยังไม่มี independent-dataset confirmation; frozen reuse ยังไม่ใช่ accuracy moat |
| **imbalanced ปานกลาง** (1–10%) ที่มี labeled negatives | ❌ **ไม่** — boosting ยังชนะ (PR-AUC สูงกว่า) |

รายละเอียดตัวเลขดู [Benchmarks](#benchmarks) และเหตุผลเชิงลึกดู [Known limitations](#known-limitations--failure-modes)

---

## Installation

Package ใช้ [uv](https://docs.astral.sh/uv/) เป็นตัวจัดการ environment:

```bash
cd sandbox/data_science/leadx
uv run python -c "from leadx import LeadX; print('ok')"
```

Dependencies: `numpy`, `polars`, `scikit-learn` (metrics เท่านั้น)

---

## Quickstart

### Two-class (มี label ทั้งสอง class)

```python
import polars as pl
from leadx import LeadX

# X เป็น Polars DataFrame (numeric และ/หรือ categorical columns), y เป็น array ของ 0/1
clf = LeadX(mode="two_class")           # auto-tune เปิดโดย default
clf.fit(X_seed, y)
proba = clf.predict_proba(X_large)      # (n, 2) — proba[:, 1] คือ P(positive)
```

### PU learning (มีแต่ positive ที่ยืนยันแล้ว)

```python
# config ธง (opt-in — ไม่ใช่ default/auto): bits ต่ำ + tables เยอะ + rpforest + hier
# (แม่นสุดที่วัดได้บน home-credit PU: 0.208 vs hyperplane 0.196 — preliminary,
#  วัดจาก prototype harness; ดู provenance ใน DESIGN_NOTES §8f)
# หมายเหตุ: contrast+rpforest ทำ geometry เป็น task-specific — คนละ configuration
# กับ reusable backbone (จุดขาย build-once/reuse) ซึ่งวัดแยกกัน ยังไม่พิสูจน์พร้อมกัน
# ถ้าต้องการ fit เร็ว/model เล็ก/reuse: ตัด engine/hier/contrast ออก
clf = LeadX(mode="pu", tune=False, n_bits=10, n_tables=80,
            score_type="lift", agg="log", feature_weighting="contrast",
            engine="rpforest", hier_depths="auto")
clf.fit(X_positive, background=X_unlabeled)   # ไม่ต้องส่ง y (ถือว่า positive ทั้งหมด)
# parity contract: ใน PU mode encoder + geometry จะ fit จาก background (population)
# ไม่ใช่จาก seeds — สถิติของโมเดล (mean/std, thresholds, whitening) สะท้อน
# ประชากรจริงแบบเดียวกับ benchmark ที่ validate ไว้
scores = clf.score_samples(X_large)           # ranking score (lift scale)

# หมายเหตุ: contrast/whiten เป็น dataset-specific (fraud temporal: whiten -36%!) —
# validate กับข้อมูลของคุณก่อนใช้ (ดู DESIGN_NOTES §8)
```

### Noisy data (feature ที่ไม่เกี่ยวเยอะ) → เปิด feature weighting

```python
clf = LeadX(mode="two_class", feature_weighting="corr")   # ถ่วง feature ตาม |corr กับ y|
clf.fit(X_seed, y)
```

### หลายโจทย์บน rows เดียว → backbone reuse

```python
from leadx import LeadXBackbone

bb = LeadXBackbone(n_bits=16, n_tables=15).fit(X)   # hash ครั้งเดียว
churn = bb.fit_task(y_churn)                         # ~30ms (task head — ไม่รวม scoring)
fraud = bb.fit_task(y_fraud)
churn.predict_proba(X_new)
```

---

## How it works

### 1. Encoding ด้วย random hyperplane (SimHash)

สุ่ม projection vectors หลายตัว dot กับข้อมูลแต่ละแถว เก็บ **sign** เป็น bit:

```
bit_j(x) = 1 if (x · p_j) > 0 else 0
```

`B` bits ต่อกันเป็นรหัส bucket (uint64) — คู่จุดที่ทำมุม θ กันชนกัน (ได้ bit เดียวกัน) ด้วยความน่าจะเป็น `1 − θ/π` จุดใกล้กันจึงมีโอกาสสูงที่จะได้รหัสเดียวกัน *(สูตรนี้เป็นของ SimHash ผ่าน origin — `hash_mode="median"` (default) เลื่อนจุดตัดตามข้อมูล พฤติกรรมใกล้เคียงแต่ไม่ exact; ส่วน `engine="rpforest"` เป็นคนละกลไก: recursive tree ที่ data-dependent ไม่มีสูตร collision รูปปิด)*

### 2. Ensemble ของ K hash tables

table เดียวหยาบมาก (แต่ละ bucket คือกรวยกว้างผ่าน feature space) — **K tables ต่างหากที่กู้ resolution กลับมา**: สัดส่วน table ที่คู่จุดชนกัน = ตัวประมาณแบบ smooth ของ `(1 − θ/π)^B` *(เช่นเดิม: รูปปิดนี้ของ origin SimHash — median/rpforest ให้ kernel ลักษณะเดียวกันแต่ไม่มีสูตรรูปปิด)* → ensemble แปลง partition หยาบหลายอันให้เป็น **similarity kernel ต่อเนื่อง** (นี่คือ soft-kNN) คะแนนสุดท้ายเฉลี่ยข้ามทุก table

### 3. Seed-based scoring

Seeds (ข้อมูลมี label) hash ลง bucket → แต่ละ bucket เก็บสถิติ `(n_positive, n_total)` เท่านั้น (ไม่เก็บสมาชิก จึงเล็กมาก — 10M seeds → ตารางไม่กี่แสนแถว) คะแนน bucket ใช้ **m-estimate smoothing**:

```
score(bucket) = (n_pos + m·π) / (n_total + m)
```

π = สัดส่วน positive ทั้งชุด, m = smoothing strength — bucket ที่มี seeds มากคะแนนวิ่งเข้าหาสัดส่วนจริง, bucket ที่มี seeds น้อยถูกดึงเข้าหา prior (กันคะแนนสุดโต่งที่เป็นแหล่ง variance หลัก)

อีกทางเลือกคือ **lift** (`score_type="lift"`) — density ratio เทียบ reference population:

```
lift(bucket) = (n_pos + α) / (E[n_pos | เป็นกลาง] + α)
```

lift = 3 อ่านว่า "bucket นี้ positive เข้มข้นกว่าค่าเฉลี่ย 3 เท่า" — **class prior ไม่อยู่ในสูตร**
→ ranking ไม่สะเทือนตามความ imbalance (จุดแข็งหลักบนข้อมูล rare-positive), กล่องหลักฐานน้อย
ถูก shrink เข้า 1, fallback = 1 (เป็นกลาง)

**แถวที่ตก bucket ไม่มี seed** → multi-probe (มอง bucket เพื่อนบ้าน Hamming-1) → prior/1 fallback

### 4. Type-aware bits สำหรับ categorical

hyperplane bit ปกติแทบมองไม่เห็น one-hot (contribution `w_j/√k` จิ๋วเทียบมิติ numeric รวมกัน —
วัดจริง: P(bit เปลี่ยน|เปลี่ยน category) = 3.6%) — `cat_bit_frac` จึงจัดสรร bits ส่วนหนึ่ง
project เฉพาะ categorical blocks (+tie-aware threshold = bipartition ของ categories
ที่ balance ดีสุดเท่าที่ความถี่ categories อนุญาต — median ดิบบน atoms เบ้ให้ bit ตายได้)
ผลบนข้อมูล cat-signal: 0.53 → 0.93; tuner เลือกสัดส่วนให้อัตโนมัติ (0 เมื่อ cat เป็น noise)

---

## Modes & options

| option | ค่า | ความหมาย |
|---|---|---|
| `mode` | `"two_class"` / `"pu"` | label สองฝั่ง / positive-unlabeled |
| `strategy` | `"unsupervised"` (default) / `"supervised"` | คัด projection vectors แบบไม่ใช้ / ใช้ label (auto-tune ลองทั้งคู่) |
| `weights` | `"mean"` (default) / `"coverage"` | รวม score ข้าม tables แบบเฉลี่ยตรง / ถ่วงให้ table ที่ miss เยอะพูดเบาลง |
| `engine` | `"auto"` (default) / `"hyperplane"` / `"rpforest"` | วิธีสร้าง codes: hyperplanes (SimHash-LSH, single-matmul) / **rpTree forest** — data-dependent recursive tree (ไม่ใช่ LSH ตระกูล SimHash): ทิศสุ่ม+median ท้องถิ่นต่อ node → bucket *balanced โดยประมาณบน fit sample* (≤200k แถว; ties/unseen data/drift ทำให้เบี่ยงได้) — ผลวัด PU 10% seeds เป็น **regime-dependent**: paired per-draw fraud 0.3% +11%, HC 0.3% +38%, natural +5% แต่ fraud 0.1% −2%, HC 1% +2% → จึงเป็น opt-in และให้ tuner เลือกต่อ dataset; fit ~2-4x, model ใหญ่กว่า — `"auto"` + `tune=True` ประเมิน**ทั้งสอง engine** จาก OOF (forest depth ≤ 12 ใน grid), `"auto"` + `tune=False` = hyperplane |
| `hier_depths` | `None` (default) / `"auto"` / tuple | hierarchical shrinkage ข้าม prefix depths (lift เท่านั้น): bucket ลึกที่หลักฐานบาง inherit lift จาก bucket แม่ — **+6-41% rel PR-AUC ที่ imbalance 1%-0.1%** (seeds หลักสิบ), natural rate ไม่ regress; **เปิดเมื่อ seeds น้อย** — ที่ seeds หลักร้อยขึ้นไป (fraud allseeds) hier dilute ~10-19% ปิดดีกว่า; `"auto"` = (4,6,...,n_bits) |
| `feature_weighting` | `"none"` (default) / `"corr"` / `"contrast"` | ถ่วง feature ก่อน hash: `"corr"` = \|corr กับ y\| (two_class); `"contrast"` = \|mean(seeds)−mean(bg)\| (pu + background — **+26-30% rel PR-AUC บน home-credit PU**) — ทั้งคู่ task-aware ปิด reuse |
| `score_type` | `"prop"` (default) / `"lift"` | สัดส่วน smoothed / density ratio (lift) — lift เป็น **imbalance-invariant**: prior ไม่อยู่ในสูตร, fallback = 1 (เป็นกลาง), สเกลตีความได้ ("เข้มข้นกว่าค่าเฉลี่ย 3 เท่า") |
| `alpha` | float (default 2) | shrink-toward-1 strength ของ lift — กล่องหลักฐานน้อยถูกดึงเข้า 1 (กัน outlier กล่องจิ๋ว) |
| `agg` | `"mean"` (default) / `"log"` | รวม lift ข้าม tables แบบ arithmetic / geometric (NB-style) |
| `m` | float (default 10) | smoothing strength (สำหรับ `"prop"`) |
| `whiten` | `False` (default) / `True` | PCA-whitening พับเข้า projections — decorrelate features ก่อนสุ่มทิศ (**data-dependent**: +16-21% บน home-credit แต่ทำร้ายข้อมูลที่ residual เป็น noise ล้วน — อยู่ใน tuner grid ให้ตัดสินเอง); unsupervised → ใช้กับ backbone ได้ |
| `cat_bit_frac` | `"auto"` / float 0–1 | สัดส่วน bits ที่ project เฉพาะ categorical blocks — แก้ปัญหา hyperplane bits มองไม่เห็น one-hot (cat-signal: 0.53→0.93); tuner เลือก 0.0 อัตโนมัติเมื่อ cat เป็น noise |
| `hash_mode` | `"median"` (default) / `"origin"` | จุดตัดของ hyperplane: tie-aware threshold ~median ของ `w·x` (split ใกล้ 50/50 สุดเท่าที่ค่าอนุญาต, fit เร็วกว่า ~15x, robust ต่อ input ไม่ centered; **AUC เสมอ origin** — paired 25 คู่ diff +0.001±0.015) / ตัดที่ 0 (ดั้งเดิม + balance-select) |
| `chunk_size` | int (default 1M) | ขนาด chunk ตอน predict — คุม peak memory |

---

## Auto-tuning

```python
clf = LeadX(mode="two_class", tune=True)   # default
clf.fit(X_seed, y)
clf.config_            # config ที่ชนะ: {strategy, n_bits, n_tables, m, weights}
clf.tuning_results_    # Polars DataFrame — ทุก config เรียงตาม OOF score
```

**Trick ที่ทำให้ tuning เร็ว:** hash ด้วย `B_max` bits และ `K_max` tables เพียงครั้งเดียว แล้ว

- **n_bits น้อยลง** = mask เอา prefix bits (`code >> shift`) — bits เรียงจากคุณภาพสูงสุดไว้แล้ว
- **n_tables น้อยลง** = ใช้ subset แรก

prefix reuse ทำให้ scoring configs ทั้งชุด (n_bits × n_tables × m × ...) ประเมินได้
จาก hash ชุดเดียว **ภายใน geometry เดียวกัน** — แต่ engine / strategy / whiten /
label-dependent folds (feature weighting, supervised) ยังต้องสร้าง geometry แยก
ของใครของมัน — และสำหรับ winner แบบ label-free **โมเดลสุดท้ายคือ prefix ของ
bank ที่ถูกประเมินจริง** (ไม่ refit ใหม่: สิ่งที่ deploy = สิ่งที่วัด; winner แบบ
label-dependent จะ refit เต็ม) ปิด auto-tune แล้วกำหนดเองได้:

```python
clf = LeadX(tune=False, n_bits=14, n_tables=10, m=10.0)
```

---

## Backbone reuse — hash ครั้งเดียว, หลายโจทย์

จุดแข็งเชิงสถาปัตยกรรมที่ boosting เลียนแบบไม่ได้: projections เป็น **y-independent** → encode+project+hash ครั้งเดียว แล้วแต่ละ labeling ใหม่เหลือแค่ group-by บน codes ที่ cache ไว้

```python
from leadx import LeadXBackbone

bb = LeadXBackbone(n_bits=16, n_tables=15, random_state=0).fit(X)   # แพงครั้งเดียว
# หรือ: .fit(X, y_ref=y_first_task) — shared feature weights: เรียน relevance จาก
# โจทย์อ้างอิง แชร์กับทุกโจทย์ (โจทย์ที่แชร์ signal features ได้ +0.25 AUC บนข้อมูล noisy;
# โจทย์ที่ signal คนละชุดจะแย่ลง — y_ref ต้อง represent กลุ่มโจทย์จริง)
churn = bb.fit_task(y_churn)                    # ~30ms task head — คืน TaskModel
fraud = bb.fit_task(y_fraud)
# PU บนประชากรเดียวกับที่ fit: seed_rows + background="cached" — ไม่ re-hash เลย
# (สถิติ background ถูก memoize — โจทย์ที่สองเป็นต้นไป ~40ms แม้ที่ 10M แถว)
leads = bb.fit_task(mode="pu", seed_rows=pos_indices, background="cached",
                    score_type="lift", agg="log", hier_depths="auto")
ranking = leads.score_cached()                  # จัดอันดับประชากรจาก cached codes
new_codes = bb.transform(X_new)                 # batch ใหม่ hash ครั้งเดียว
churn_score = churn.score_codes(new_codes)      # reuse codes เดิมข้าม task
fraud_score = fraud.score_codes(new_codes)
bb.save(path); LeadXBackbone.load(path)         # แชร์ projections ข้ามทีม/เวลา
```

per-task ปรับ granularity ได้ถูกๆ: `fit_task(y, n_bits=b, n_tables=k)` โดย `b ≤` backbone (prefix mask) และ `k ≤` backbone (subset) — ไม่ต้อง re-hash (วัดจริงที่ 10M แถว: backbone 51s ครั้งเดียว → โจทย์ถัดไป 0.04s — ดู outputs/SCALE_VALIDATION_REPORT.md)

**ข้อแลก:** backbone ใช้ unsupervised projections เท่านั้น → ใช้ `feature_weighting` ไม่ได้ (weights ใช้ y → codes task-specific → ปิด reuse) เลือกอย่างใดอย่างหนึ่งตาม use case

---

## Diagnostics

```python
clf.diagnostics_["projections"]   # balance, redundancy, n_eff, diversity ต่อ table
                                  # (หลัง tune: คำนวณจาก prefix ที่ deploy จริง ไม่ใช่ bank เต็ม)
clf.diagnostics_["scoring"]       # miss_rate_join, miss_rate_final (หลัง predict)
```

`miss_rate_final > 30%` → warning (สัญญาณว่า `n_bits` มากไปจน bucket ว่าง หรือ seeds น้อยไป)

---

## Save / Load

```python
clf.save("model_dir")               # projections.npy + tables.parquet + meta.json
clf2 = LeadX.load("model_dir")

bb.save("backbone_dir")             # projections.npy + seed_codes.npy + meta.json
bb2 = LeadXBackbone.load("backbone_dir")
```

> Caveat: hashed categorical ใช้ polars hash — โหลดข้าม polars major version อาจได้ hash ต่างกัน (version บันทึกใน `meta.json`)
>
> **Legacy artifacts:** โมเดลที่ save ก่อนมี `hash_mode` ใน metadata จะถูก infer ตอน load:
> ไม่มี `thresholds.npy` หรือ thresholds เป็นศูนย์ล้วน → `origin`; ไม่เป็นศูนย์ → `median`
> — predictions ไม่เปลี่ยน (P/thresholds ถูกใช้ตรงๆ) แต่ attribute สะท้อน algorithm จริง
> กัน refit เปลี่ยน mode เงียบๆ

---

## API reference

### `LeadX` — facade โจทย์เดียวจบ

```python
LeadX(mode="two_class", tune=True, n_bits=16, n_tables=10, m=10.0,
      strategy="unsupervised", weights="mean", grid=None,
      feature_weighting="none", score_type="prop", alpha=2.0, agg="mean",
      hash_mode="median", cat_bit_frac="auto", whiten=False,
      hier_depths=None, engine="auto", chunk_size=1_000_000, random_state=0)
```

> หมายเหตุ: `strategy`, `hash_mode`, `cat_bit_frac`, `whiten` **ไม่มีผลกับ
> `engine="rpforest"`** (forest กำหนด geometry ของตัวเองต่อ node)

| method / attr | คำอธิบาย |
|---|---|
| `.fit(df, y=None, background=None)` | train; PU ไม่ต้องส่ง y; background สำหรับ PU |
| `.predict_proba(df) → (n, 2)` | class probability — two_class เท่านั้น |
| `.score_samples(df) → (n,)` | ranking score — ทั้งสอง mode |
| `.save(path)` / `LeadX.load(path)` | serialize / deserialize |
| `.config_` | config ที่ใช้จริงหลัง fit |
| `.tuning_results_` | Polars DataFrame ทุก config (None ถ้า tune=False) |
| `.diagnostics_` | projection quality + scoring miss rate |
| `.feature_weights_` | น้ำหนักต่อ feature (None ถ้า feature_weighting="none") |

### `LeadXBackbone` — hash ครั้งเดียว reuse หลายโจทย์

```python
LeadXBackbone(n_bits=16, n_tables=15, hash_mode="median", cat_bit_frac="auto",
              whiten=False, engine="hyperplane", random_state=0,
              chunk_size=1_000_000)
```

| method / attr | คำอธิบาย |
|---|---|
| `.fit(df, y_ref=None)` | encode + unsupervised projections + cache seed codes; `y_ref` = shared feature weights จากโจทย์อ้างอิง |
| `.fit_task(y=None, mode="two_class", m=10.0, weights="mean", n_bits=None, n_tables=None, seeds=None, seed_rows=None, background=None, score_type="prop", alpha=2.0, agg="mean", hier_depths=None) → TaskModel` | สร้างโมเดลต่อโจทย์จาก cached codes; `seed_rows` = indices เข้า cached codes (ไม่ re-hash), `background="cached"` = ใช้ประชากรที่ fit เป็น background ผ่าน stats cache (โจทย์ 2+ = ~40ms ที่ 10M แถว) |
| `.transform(df) → (n, n_tables) uint64` | hash rows ใหม่ผ่าน projections เดิม |
| `.save(path)` / `LeadXBackbone.load(path)` | serialize / deserialize |
| `.diagnostics_` | projection quality |
| `.feature_weights_` | shared weights (None ถ้าไม่ส่ง y_ref) |

### `TaskModel` — โมเดลต่อโจทย์ (คืนจาก `fit_task`)

| method / attr | คำอธิบาย |
|---|---|
| `.predict_proba(df) → (n, 2)` | two_class เท่านั้น |
| `.score_samples(df) → (n,)` | ทั้งสอง mode (re-hash df ผ่าน projections ร่วม) |
| `.score_codes(codes) → (n,)` | score codes จาก `backbone.transform(df)` — batch ใหม่ hash ครั้งเดียวแล้ว reuse ข้ามหลาย task; task ทำ prefix mask/table subset ให้เอง |
| `.score_cached() → (n,)` | จัดอันดับ *ประชากรที่ fit backbone* จาก cached codes — ไม่ re-encode/re-hash (path มาตรฐานของ "โจทย์ใหม่บนประชากรเดิม") |
| `.backbone` | reference ไป backbone ที่แชร์ projections |

---

## Benchmarks

> **Note — ทำไม baseline หลักคือ HistGradientBoosting (HistGB):** คือ gradient boosting
> (ensemble ของ trees ที่สร้างทีละต้น แต่ละต้น fit ความผิดพลาดของต้นก่อน — แชมป์ของ
> tabular data ตระกูลเดียวกับ XGBoost/LightGBM) เวอร์ชัน histogram-binned ของ sklearn
> ที่เร็วพอจะเทียบบนข้อมูลล้านแถว — เป็น baseline ที่**แข็งที่สุดที่ scale ได้**โดยไม่ต้อง
> ติดตั้งอะไรเพิ่ม: ชนะมันที่ไหน = ชนะของจริง ความต่างเชิงโครงสร้างกับ leadx: HistGB
> เลือก split โดยดู y (กรอง noise เองได้ แม่นกว่าบน tabular ทั่วไป) แต่ราคาคือ เปลี่ยน y
> = เทรนใหม่ทั้งป่า, ต้องมี labeled negatives, และ gradient ถูก majority กลืนเมื่อ
> imbalance สุดโต่ง — สามข้อนี้คือช่องที่ leadx ชนะพอดี
>
> **กติกาเลือกใช้ใน 1 บรรทัด:** มี label ครบ + โจทย์เดียว + imbalance ไม่สุดโต่ง →
> boosting; เป็น PU / rare-positive < 0.3% / หลายโจทย์บน space เดียว / ต้อง deploy
> เป็น hash table → leadx

### Accuracy vs other algorithms (5-fold CV AUC)

leadx เปิด auto-tune, kNN/LogReg ใส่ StandardScaler:

| dataset | leadx | HistGradBoost | RandomForest | kNN | LogReg |
|---|---|---|---|---|---|
| breast_cancer (real) | 0.991 | 0.994 | 0.992 | 0.991 | **0.995** |
| synthetic linear | 0.974 | **0.992** | 0.987 | 0.989 | 0.889 |
| two_moons (non-linear) | 0.913 | 0.984 | 0.980 | **0.986** | 0.943 |
| synthetic hard | 0.860 | **0.926** | 0.925 | 0.902 | 0.834 |

สูสีบน dataset ที่แยกได้ดี ตามหลัง tree-based 2–6 points บนข้อมูล signal กระจาย/boundary โค้ง

### สถานะปัจจุบันบนข้อมูลจริง — โจทย์ธง PU + imbalance (อัปเดต 2026-07-21)

**External check — Criteo Uplift v2.1:** รอบแรก fixed split ให้ PR +20.4%
เทียบ linear-PU envelope แต่รอบ gate ใหม่ใช้ 5 feature-group splits × 10 draws
และเพิ่ม Bagging Linear SVM แล้ว เหลือ PR **+1.8% [−8.5,+9.3]**, ชนะ 26/50
และ split median ชนะ 2/5. Recall@0.5% = **+3.7% [−1.0,+11.9]**, median เป็นบวก
5/5 splits แต่ interval ยังคร่อมศูนย์. จึงสรุปว่า accuracy **สูสี ยังไม่ชนะ**.
รายละเอียดใหม่ดู `outputs/CRITEO_MULTISPLIT_GATE_REPORT.md`; รายงาน fixed split,
100-seed, frozen transfer และ full 13.98M เดิมอยู่ใน `outputs/CRITEO_UPLIFT_REPORT.md`.

**Imbalance-only check:** เมื่อให้ labels positive/negative ครบเท่ากันบน Criteo
0.3% แล้วแข่ง 5 splits, two-class RPForest แพ้ strongest supervised baseline
ทุก split: PR −4.2% และ Recall@0.5% −3.9% แบบ paired. จึงสรุปว่า prevalence ต่ำ
ระดับ 1:338 อย่างเดียวไม่ใช่จุดแข็ง. Stress ต่อบน 10M rows พบว่ายังแพ้ชัดที่
1:1,000 แต่ที่ **1:10,000** เริ่ม crossover: PR +3.3% และ Recall@0.5% +0.5 pp,
ชนะ 2/3 splits (ยัง preliminary; tight Recall@0.01% แพ้). ดู
`outputs/CRITEO_SUPERVISED_IMBALANCE_REPORT.md` และ
`outputs/CRITEO_ULTRA_IMBALANCE_REPORT.md`.

เส้นทางตัวเลขธง **home-credit PU, seeds 10% ของ positives (~2,000), PR-AUC**
(ทุกตัวเลขภายใต้ parity contract — ไม่มี leakage):

| config | PR-AUC | Δ |
|---|---|---|
| bank b10K80 + contrast (baseline หลังปิด leakage) | 0.194 | — |
| + `hier_depths` | 0.196 | +1% |
| + `engine="rpforest"` | **0.208** | **+7% รวม** (preliminary — prototype harness, ดู provenance §8f) |

โซน extreme imbalance ที่ข้อมูลเท่ากัน (10% seeds, ไม่มี negative label) —
เทียบ HistGB PU-naive ที่จูนแล้ว:

| cell | leadx (rpf+hier) | PU-naive | oracle label เต็ม |
|---|---|---|---|
| home-credit 3% / 1% / 0.3% | **.078 / .024 / .0066** | .074 / .018 / .0035 | .092 / .032 / .0074 |
| fraud 0.3% / 0.1% | **.060 / .011** | .037 / .0025 | .159 / .055 |

- ชนะ PU-naive **5/7 regimes**: home-credit ทุก ratio ที่วัด, fraud 0.3%/0.1%
  (0.1% ชนะ 2/3 draws — variance สูง); **แพ้ fraud 3%/1%**
- allseeds เทียบ oracle: home-credit 91–95% ที่ 3–1% และชนะที่ 0.3% —
  **เฉพาะ allseeds, split เดียว** (ที่ 10% seeds = 29 ตัว ยังแพ้ .0066 vs .0074)
- ขอบเขตหลักฐาน: rarity stress test บน fixed split เดียว (downsample positives),
  3 seed draws, ยังไม่เทียบ strong PU methods; config นี้ task-specific
  (contrast) — ไม่ใช่ reusable backbone
- รายละเอียด+raw: outputs/IMBALANCE_FOCUS_REPORT.md (ตาราง Large+imbalanced
  ด้านล่างเป็นผลยุคแรกก่อน lift/contrast/rpforest — เก็บไว้เป็นประวัติ)

### Scale (วัดจริง 1M-10M แถว × 100 features, laptop 24GB)

| n | backbone ครั้งเดียว | โจทย์ PU ถัดไป | score ประชากร | HistGB ต่อโจทย์ |
|---|---|---|---|---|
| 1M | 9.6s | 0.02s | 3.0s | 10.7s |
| 10M | 50.8s | **0.04s** | 31.2s | ~115s (extrapolate) |

หลายโจทย์บนประชากรเดียว: `bb.fit_task(seed_rows=..., background="cached")` +
`task.score_cached()` — **~40ms คือสร้าง task head** จาก cached codes เท่านั้น
(จัดอันดับประชากร 10M เพิ่ม ~31s ต่อโจทย์ — ดูคอลัมน์แยกในตาราง); benchmark นี้ใช้
backbone ล้วน (ไม่มี contrast/rpforest) — คนละ config กับผล rare-event ด้านบน
สองจุดขายจึงพิสูจน์แยกกัน ยังไม่ได้พิสูจน์พร้อมกัน; ดู outputs/SCALE_VALIDATION_REPORT.md

### Large + imbalanced (PR-AUC — เหมาะ imbalanced กว่า ROC-AUC)

| train / test | metric | **leadx** | HistGradBoost | LogReg |
|---|---|---|---|---|
| 100k / 500k (2% pos) | PR-AUC | 0.21 | **0.63** | 0.13 |
| 500k / 1M (1% pos) | PR-AUC | 0.23 | **0.50** | 0.20 |
| 500k / 1M | fit time | 18s | **2s** | 0.2s |

> ⚠️ บน imbalanced ที่มี labeled negatives — **gradient boosting ชนะขาด** leadx niche จริงคือ **PU** (ไม่มี labeled negative ให้ boosting ใช้): จัดอันดับ rare positives ได้ PR-AUC 0.23 **เท่ากับตอนมี label ครบ** เพราะ density approach เป็น PU โดยธรรมชาติ

### Imbalance invariance ของ `score_type="lift"`

ตรึง positive สัมบูรณ์ 2,000 ตัว แล้วไล่ imbalance 100 เท่า (test balanced, ROC-AUC) —
[examples/imbalance_invariance.py](examples/imbalance_invariance.py):

| pos rate | leadx lift(log) | HistGradBoost |
|---|---|---|
| 10% | 0.880 | **0.909** |
| 1% | 0.889 | 0.901 |
| 0.3% | **0.889** | 0.879 |
| 0.1% | **0.883** | 0.846 |

**leadx แบนราบตลอด** (prior ไม่อยู่ในสูตร lift) ขณะ boosting ทรุดตาม imbalance —
**จุดตัด ~0.3%**: ต่ำกว่านั้น leadx ชนะแม้ใน two-class ที่มี label ครบ นี่คือ niche
ที่สองของ leadx (คู่กับ PU): **rare-positive สุดโต่ง**

### Real-data validation (telco / adult / home-credit)

| dataset | leadx (tuned) | +feature_weighting | HistGB | gap |
|---|---|---|---|---|
| telco 7k (cat หนัก) | 0.833 | 0.839 | 0.845 | **−0.006** |
| adult 32k | 0.883 | 0.892 | 0.921 | −0.029 |
| home-credit 307k (weak signal, 122 feat) | 0.703 | 0.722 | 0.752 | −0.030 |

- **PU บนข้อมูลจริง (home-credit):** เห็น positive 30% (5,923 seeds) ไม่มี negative →
  AUC 0.643, PR-AUC 0.143 (baseline 0.083), recall@top10% 21.3% — setting ที่
  supervised ตรงๆ ใช้ไม่ได้ (ไม่มี labeled negatives; ใช้ได้ผ่าน PU-naive conversion
  — เทียบภายหลังใน IMBALANCE_FOCUS_REPORT)
- **Invariance บนข้อมูลจริง:** ตรึง 789 positives, ratio 7.3%→0.35% → leadx แบนราบ
  (0.604→0.608) ตามทฤษฎี; แต่ HistGB บน weak signal ทรุดน้อย (0.712→0.700) และยังนำ —
  **crossover ขึ้นกับความชัดของ signal** ไม่ใช่กฎตายตัว
- feature_weighting ช่วยสม่ำเสมอทุกชุด (+0.006 ถึง +0.019)

### Noise features & `feature_weighting`

signal 8 features คงที่ เติม noise จน D โต:

| D | leadx ดิบ | `feature_weighting="corr"` | HistGB |
|---|---|---|---|
| 50 | 0.927 | 0.974 | 0.990 |
| 100 | 0.889 | 0.976 | 0.990 |
| 200 | 0.791 | **0.973** | 0.989 |

feature weighting ปิด gap ~95% ด้วยต้นทุนแทบศูนย์ (แต่ปิด reuse — ดู [failure modes](#known-limitations--failure-modes))

### Backbone reuse (200k × 40 features, 6 โจทย์บน rows เดียว)

| | เวลา | AUC |
|---|---|---|
| `backbone.fit` (ครั้งเดียว) | 2.5s | — |
| `fit_task` (ต่อโจทย์ — task-head construction only) | **36ms** | 0.94–0.97 |
| HistGradBoost (fit เต็มต่อโจทย์) | 1.3s | 0.996 |

boosting เทรนใหม่ทั้งต้นทุกครั้งที่ y เปลี่ยน — leadx marginal cost ต่อโจทย์แทบเป็นศูนย์

---

## Architecture

Modular core + thin facade — ทุก component ทดสอบแยกได้:

```
LeadX (facade โจทย์เดียว)         LeadXBackbone (reuse หลายโจทย์)
    │                                 │  ├── fit() → cache codes
    ├── FeatureEncoder    numeric standardize + categorical (one-hot / hashing)
    ├── ProjectionBank    คัด projection vectors ตามเกณฑ์ (unsupervised/supervised)
    ├── HashEnsemble      Z @ P → sign → bit-pack เป็น uint64 (K tables); prefix-mask
    ├── RPForest          engine ทางเลือก: recursive tree (ทิศ+median ท้องถิ่นต่อ node)
    │                     → leaf codes ที่ prefix = tree path (แทน ProjectionBank+HashEnsemble)
    ├── SeedScorer        bucket → score (Polars), multi-probe, PU/two-class
    └── Tuner             nested prefix-masked OOF grid search
```

---

## Known limitations & failure modes

จุดอ่อนที่ **วัดจริงแล้ว** (รายละเอียด + ตัวเลขเต็มใน [DESIGN_NOTES.md](DESIGN_NOTES.md)):

1. **Noise-feature dilution (เพดาน accuracy จริง)** — random projection คลุกทุก feature เท่ากัน; noise เยอะ → AUC ทรุด (0.99→0.79 เมื่อ D=8→200) แก้ด้วย `feature_weighting="corr"` (แลก reuse) หรือ `backbone.fit(df, y_ref=...)` (แลกบางส่วน) หรือใช้ boosting
1b. ~~**Categorical blindness**~~ — **แก้แล้ว** ด้วย type-aware bits (`cat_bit_frac`): เดิม signal ใน categorical ให้ AUC ≈ สุ่ม (0.53) ปัจจุบัน 0.91–0.93
2. **Coverage collapse ในมิติสูง** — B มากไป → bucket ว่าง → miss rate พุ่ง → score หล่นเป็น prior (จัดการได้ด้วย tuner ที่เลือก B ในโซนปลอดภัย)
3. **Seed ต้องเป็นตัวแทน distribution จริง** — score = density ratio; selection bias / covariate shift ทำให้เพี้ยน (miss rate ช่วยตรวจ shift)
4. **Calibration** — score เป็น ranking ที่ monotone-ish ไม่ใช่ P(y|x) จริง (ดีสำหรับ AUC/AP; ถ้าต้อง probability ให้ต่อ isotonic บน OOF)
5. **ยังไม่รองรับ** multi-class (>2), GPU/out-of-core (data-dependent geometry มีแล้ว: `whiten` และ `engine="rpforest"`)

---

## Examples

```bash
uv run python examples/worked_example.py   # end-to-end: categorical + missing → fit/tune/predict/diagnostics/save-load
uv run python examples/benchmark.py        # AUC + เวลา เทียบ kNN หลายขนาดข้อมูล
uv run python examples/auc_comparison.py   # AUC เทียบ 5 algorithms บน 4 dataset (5-fold CV)
uv run python examples/large_imbalanced.py # large + imbalanced: PR-AUC + PU niche demo
uv run python examples/backbone_reuse.py   # hash ครั้งเดียว, reuse หลายโจทย์ (~30ms/โจทย์)
uv run python examples/imbalance_invariance.py  # lift แบนราบตาม ratio, จุดตัด vs boosting ~0.3%
uv run python examples/real_data_benchmark.py   # ข้อมูลจริง: telco/adult/home-credit + PU + invariance
```

---

## Development

```bash
uv run pytest tests/ -m "not slow"   # unit + property + integration (เร็ว)
uv run pytest tests/ -m slow -s      # 1M-row scale test
```

เอกสารเพิ่มเติม:
- [DESIGN_NOTES.md](DESIGN_NOTES.md) — failure modes, design tensions, สิ่งที่วัดจริง
- [design spec](../../../docs/superpowers/specs/2026-07-10-leadx-design.md) — สเปกออกแบบเดิม
