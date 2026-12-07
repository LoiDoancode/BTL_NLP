# 📊 Tổng hợp Đánh giá Toàn diện (1,779 mẫu Test — WebNLG+ 2020)

> Tự động tổng hợp bằng `scripts/evaluate_all_models.py` sử dụng bộ đo chính thức `eval/metrics.py`.

## 1. Bảng Tổng hợp Full-Triple Metrics (n = 1,779)

| Mô hình | Mẫu | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Unparseable | TB Gold | TB Pred |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scratch Beam (B=4)** | 1,779 | `0.3002` | `0.3188` | **`0.3092`** | `0.2528` | `0.1237` | `6/1,779` | `3.17` | `3.02` |
| **Qwen3-4B CoT** | 1,779 | `0.5733` | `0.5633` | **`0.5683`** | `0.5575` | `0.3485` | `1/1,779` | `3.17` | `3.23` |
| **Qwen3-4B Std** | 1,779 | `0.5700` | `0.5473` | **`0.5584`** | `0.5522` | `0.3558` | `0/1,779` | `3.17` | `3.30` |
| **Nemotron-4B Std** | 1,779 | `0.5506` | `0.5320` | **`0.5411`** | `0.5306` | `0.3142` | `0/1,779` | `3.17` | `3.28` |

## 2. Phân tầng theo Số lượng Bộ ba (Micro F1)

| Mô hình | 1 triple *(n=369)* | 2 triples *(n=349)* | ≥3 triples *(n=1,061)* |
| :--- | :---: | :---: | :---: |
| **Scratch Beam (B=4)** | `0.0354` | `0.2676` | `0.3411` |
| **Qwen3-4B CoT** | `0.4467` | `0.6064` | `0.5727` |
| **Qwen3-4B Std** | `0.4671` | `0.5800` | `0.5627` |
| **Nemotron-4B Std** | `0.4416` | `0.5467` | `0.5486` |

## 3. Phân tầng Seen vs. Unseen Category (Micro F1)

| Mô hình | Seen Categories *(n=966)* | Unseen Categories *(n=813)* | Khoảng cách (Seen − Unseen) |
| :--- | :---: | :---: | :---: |
| **Scratch Beam (B=4)** | `0.5239` | `0.0079` | `+0.5160` |
| **Qwen3-4B CoT** | `0.7485` | `0.3167` | `+0.4318` |
| **Qwen3-4B Std** | `0.7302` | `0.3190` | `+0.4112` |
| **Nemotron-4B Std** | `0.7334` | `0.2732` | `+0.4602` |

### Phân rã chi tiết Scratch theo Triple Count × Seen/Unseen (Giải thích mốc `1 triple = 0.0354`)

| Nhóm | Loại Category | Số mẫu | % Subject có trong Train | Scratch Micro F1 | Qwen3-4B CoT Micro F1 | Nemotron-4B Micro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 triple | `SEEN` | 128 | `20.3%` | `0.0916` | `0.6031` | `0.5969` |
| 1 triple | `UNSEEN` | 241 | `15.4%` | `0.0075` | `0.3675` | `0.3647` |
| 2 triples | `SEEN` | 209 | `50.2%` | `0.4549` | `0.7518` | `0.7094` |
| 2 triples | `UNSEEN` | 140 | `4.6%` | `0.0162` | `0.4000` | `0.3189` |
| >=3 triples | `SEEN` | 629 | `66.2%` | `0.5561` | `0.7549` | `0.7434` |
| >=3 triples | `UNSEEN` | 432 | `3.5%` | `0.0065` | `0.2960` | `0.2527` |

## 4. Phân tầng theo Domain / Category (19 Categories — Micro F1)

| Domain / Category | Trạng thái | Số mẫu | Scratch Beam | Qwen3-4B CoT | Qwen3-4B Std | Nemotron-4B Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Artist` | Seen | 109 | `0.2222` | `0.4710` | `0.3568` | `0.6309` |
| `Airport` | Seen | 95 | `0.3597` | `0.8183` | `0.8069` | `0.7187` |
| `University` | Seen | 90 | `0.5670` | `0.7601` | `0.7735` | `0.7160` |
| `City` | Seen | 83 | `0.0043` | `0.5697` | `0.5777` | `0.4008` |
| `Astronaut` | Seen | 82 | `0.6053` | `0.9088` | `0.8929` | `0.8440` |
| `Company` | Seen | 66 | `0.8705` | `0.9439` | `0.9361` | `0.9109` |
| `MeanOfTransportation` | Seen | 58 | `0.4913` | `0.5485` | `0.6910` | `0.6577` |
| `Athlete` | Seen | 50 | `0.4931` | `0.6403` | `0.6426` | `0.6139` |
| `CelestialBody` | Seen | 49 | `0.0000` | `0.4695` | `0.0426` | `0.6444` |
| `Building` | Seen | 46 | `0.7885` | `0.8134` | `0.8067` | `0.7530` |
| `Food` | Seen | 46 | `0.8071` | `0.9596` | `0.9671` | `0.9479` |
| `Monument` | Seen | 46 | `0.9095` | `0.9082` | `0.9356` | `0.8558` |
| `SportsTeam` | Seen | 44 | `0.7582` | `0.8371` | `0.8829` | `0.9200` |
| `WrittenWork` | Seen | 43 | `0.0980` | `0.4455` | `0.5314` | `0.3153` |
| `ComicsCharacter` | Seen | 30 | `0.8696` | `0.9302` | `0.9390` | `0.9005` |
| `Politician` | Seen | 29 | `0.7941` | `0.8835` | `0.9057` | `0.8558` |
| `MusicalWork` | **Unseen** | 290 | `0.0036` | `0.0894` | `0.1288` | `0.0615` |
| `Film` | **Unseen** | 264 | `0.0013` | `0.3477` | `0.3444` | `0.3121` |
| `Scientist` | **Unseen** | 259 | `0.0199` | `0.5612` | `0.5251` | `0.4924` |

## 5. Ví dụ Định tính & Error Analysis (Qualitative Examples)

### Ví dụ 1: Seen 1-Triple Exact Match
- **Metadata:** `id=test_30` | Category: `Company` (Seen) | `1` triple(s)
- **Nhận xét:** Thực thể và quan hệ quen thuộc trong tập train: cả 3 mô hình đều trích xuất chính xác 100%.
- **Input:** "Chinabank's location is the Philippines."
- **Gold:** `(Chinabank | location | Philippines)`
- **Scratch Beam:** `(Chinabank | location | Philippines)`
- **Qwen3-4B CoT:** `(Chinabank | location | Philippines)`
- **Nemotron-4B Std:** `(Chinabank | location | Philippines)`

### Ví dụ 2: Seen Multi-Triple (>=3) Success
- **Metadata:** `id=test_14` | Category: `Airport` (Seen) | `3` triple(s)
- **Nhận xét:** Câu phức hợp nhiều bộ ba thuộc domain quen: Transformer From-Scratch đạt Exact Match ngang LLM.
- **Input:** "ENAIRE is the operating organisation for Adolfo Suarez Madrid-Barajas airport. This airport is situated 610 meters above sea level in Alcobendas."
- **Gold:** `(Adolfo Suárez Madrid–Barajas Airport | operatingOrganisation | ENAIRE)`; `(Adolfo Suárez Madrid–Barajas Airport | location | Alcobendas)`; `(Adolfo Suárez Madrid–Barajas Airport | elevationAboveTheSeaLevel | 610.0)`
- **Scratch Beam:** `(Adolfo Suárez Madrid–Barajas Airport | location | Alcobendas)`; `(Adolfo Suárez Madrid–Barajas Airport | elevationAboveTheSeaLevel | 610.0)`; `(Adolfo Suárez Madrid–Barajas Airport | operatingOrganisation | ENAIRE)`
- **Qwen3-4B CoT:** `(Adolfo Suárez Madrid–Barajas Airport | elevationAboveTheSeaLevel | 610.0)`; `(Adolfo Suárez Madrid–Barajas Airport | location | Alcobendas)`; `(Adolfo Suárez Madrid–Barajas Airport | operatingOrganisation | ENAIRE)`
- **Nemotron-4B Std:** `(Alcobendas | isPartOf | Community of Madrid)`; `(Adolfo Suárez Madrid–Barajas Airport | elevationAboveTheSeaLevel | 610.0)`; `(Adolfo Suárez Madrid–Barajas Airport | location | Alcobendas)`; `(Adolfo Suárez Madrid–Barajas Airport | operatingOrganisation | ENAIRE)`

### Ví dụ 3: Unseen Category (1-Triple) — Entity Memorization
- **Metadata:** `id=test_7` | Category: `Scientist` (Unseen) | `1` triple(s)
- **Nhận xét:** Domain & thực thể chưa từng thấy: Scratch bịa thực thể từ tập train, trong khi cả 2 LLM khái quát hóa đúng tuyệt đối.
- **Input:** "Olga Bondareva died on December 9, 1991."
- **Gold:** `(Olga Bondareva | deathDate | 1991-12-09)`
- **Scratch Beam:** `(AIDAstella | shipLaidDown | 9-12-09)`
- **Qwen3-4B CoT:** `(Olga Bondareva | deathDate | 1991-12-09)`
- **Nemotron-4B Std:** `(Olga Bondareva | deathDate | 1991-12-09)`

### Ví dụ 4: Seen Category / Unseen Entity — Right Predicate, Hallucinated Entity
- **Metadata:** `id=test_99` | Category: `Astronaut` (Seen) | `1` triple(s)
- **Nhận xét:** Scratch đoán đúng quan hệ (predicate) nhưng thay thực thể mới bằng thực thể quen trong tập train.
- **Input:** "Nie Haisheng was born in Hubei."
- **Gold:** `(Nie Haisheng | birthPlace | Hubei)`
- **Scratch Beam:** `(N. R. Pogson | birthPlace | Nottingham)`
- **Qwen3-4B CoT:** `(Nie Haisheng | birthPlace | Hubei)`
- **Nemotron-4B Std:** `(Nie Haisheng | birthPlace | Hubei)`

### Ví dụ 5: Unseen Multi-Triple — CoT Generalization Advantage
- **Metadata:** `id=test_8` | Category: `Scientist` (Unseen) | `3` triple(s)
- **Nhận xét:** Câu nhiều bộ ba thuộc domain mới: Qwen3-4B CoT trích đúng hoàn toàn, Nemotron thiếu/lệch nhẹ, Scratch thất bại.
- **Input:** "Saint Petersburg was founded on May 27, 1703 and has a total area of 1439.0, Olga Bondareva passed away at Saint Petersburg."
- **Gold:** `(Saint Petersburg | foundingDate | 1703-05-27)`; `(Olga Bondareva | deathPlace | Saint Petersburg)`; `(Saint Petersburg | areaTotal | 1439.0)`
- **Scratch Beam:** `(AIDAstella | christeningDate | 2013-03-27)`; `(AIDAstella | length | 253260.0 (millimetres))`; `(AIDAstella | deathPlace | Chennai)`; `(Siege of Petersburg | isPartOfMilitaryConflict | American Civil War)`
- **Qwen3-4B CoT:** `(Saint Petersburg | foundingDate | 1703-05-27)`; `(Saint Petersburg | areaTotal | 1439.0)`; `(Olga Bondareva | deathPlace | Saint Petersburg)`
- **Nemotron-4B Std:** `(Saint Petersburg | foundingDate | 1703-05-27)`; `(Saint Petersburg | areaTotal | 1439.0)`; `(Oleg Bondarev | deathPlace | Saint Petersburg)`

### Ví dụ 6: Scratch Unparseable Output
- **Metadata:** `id=test_429` | Category: `MusicalWork` (Unseen) | `1` triple(s)
- **Nhận xét:** Ví dụ hiếm gặp (6/1,779 mẫu, 0.34%) mà Scratch sinh sai cú pháp dấu ngoặc/phân cách không parse được.
- **Input:** "The Year of No Light album Nord's record label is E-Vinyl."
- **Gold:** `(Nord (Year of No Light album) | recordLabel | E-Vinyl)`
- **Scratch Beam:** `[]` *(unparseable/empty)*
- **Qwen3-4B CoT:** `(Year of No Light | recordLabel | Evinyl)`; `(Year of No Light | recordLabel | Nord (rapper))`
- **Nemotron-4B Std:** `(Year of No Light | recordLabel | E-Vinyl)`

### Ví dụ 7: Qwen3-4B CoT Unparseable Output (1/1,779)
- **Metadata:** `id=test_1695` | Category: `Film` (Unseen) | `1` triple(s)
- **Nhận xét:** Trường hợp duy nhất (1/1,779) Qwen3-4B CoT không parse được bộ ba.
- **Input:** "The language code (ISO 639-2) of the English language is eng."
- **Gold:** `(English language | iso6392Code | eng)`
- **Scratch Beam:** `(Paraguay | language | English language)`; `(Atlas II | countryOrigin | 9)`
- **Qwen3-4B CoT:** `[]` *(unparseable/empty)*
- **Nemotron-4B Std:** `(English language | iso6392Code | eng)`
