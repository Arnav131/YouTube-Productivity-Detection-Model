# Dataset Documentation

## Selected Source

- **Identifier:** `Rodrigo-Martin/productivity_enhancer_common_pile`
- **URL:** https://huggingface.co/datasets/Rodrigo-Martin/productivity_enhancer_common_pile
- **License:** `Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/` (all `6,000` records)
- **Immutable Snapshot:** `data/original/youtube_productivity.parquet` (gitignored)
- **SHA256:** `b562f7959bfb165218d3d5fd37372639ebc156c0e37508e05b15848627eb9d79`
- **Format:** Parquet (`data/original/` untouched; cleaned splits saved in `data/processed/`)

## Split & Class Distribution (Verified)

| Split | Class `0` (`technical_education`) | Class `1` (`other_educational`) | Class `2` (`entertainment`) | Total |
|---|---|---|---|---|
| `train` | `1,600` | `1,600` | `1,600` | `4,800` |
| `validation` | `200` | `200` | `200` | `600` |
| `test` | `200` | `200` | `200` | `600` |
| **Total** | **`2,000`** | **`2,000`** | **`2,000`** | **`6,000`** |

## Data Quality & Leakage Audit (Verified)

- **Missing values (`isna`):** `0` across all 8 columns.
- **Duplicate `video_id` / raw title / normalized title:** `0` / `0` / `0`.
- **Inconsistent duplicate-title labels:** `0`.
- **Cross-split `video_id` overlap:** `train_vs_val=0`, `test_vs_train=0`, `test_vs_val=0`.
- **Cross-split `channel_id` overlap:** `train_vs_val=0`, `test_vs_train=0`, `test_vs_val=0` (**clean channel-separated splits!**).
- **Unique channels:** `1,278` (min `1`, median `2.0`, max `40` videos per channel).
- **Title length:** `11–100` chars (median `61`, mean `62.39`), `2–22` words (median `10`, mean `10.33`), **`0` empty**.
- **Description length:** `0–5,000` chars (median `750`, mean `1,085.51`), `0–916` words (median `94`), **`273` empty**.

## Sample Train Titles by Class

### `0` — `technical_education`
- `Learn The Linux Terminal In 30 Minutes`
- `How to Run Code in R Four Different Ways - Demonstration`
- `Differential Phase Shift Keying (DPSK ) Demodulation Technique`
- `Research Software Support: A National Approach to Research Software`
- `Generating the Integral Relation for the Conservation of Linear Momentum`
- `Kinetics problems and non linear regression in Excel`
- `Session 8C - Statistical Modeling and Data Analysis`
- `Photographic Chemistry 1.10: Crystal Habit`

### `1` — `other_educational` *(Why personal policy is essential!)*
- `How To Get Clients Quickly & Authentically`
- `Do We Need Lesson Plans? by @TeacherToolkit`
- `How to introduce yourself to an attractive woman`
- `Glam Makeup Tutorial Perfect For Summer | TheMakeupChair`
- `Seesaw for Schools End of Year Guide: From CSV to Clever/ClassLink`
- `6 Fun DIY Learn Your Colors Crafts for Kids and Preschoolers`
- `1 Drill For Effective Groundstrokes - 1 Minute Tennis Lesson (Ep.21) #shorts`
- `How To Make Spooky Spider Cupcakes | Halloween | Six Sisters Stuff`

### `2` — `entertainment`
- `NAJUA RUTO HAYUKO! ERIC OMONDI MATCH TO STATE HOUSE | NAPELEKA CV YA WAKENYA|`
- `PRESS CONFERENCE: Cinco de Mayo Traffic Plans and Enforcement`
- `Finance Committee & Town Council May 9, 2023`
- `We Are UMG - The Copyright Song`
- `VLOG 174 | Winter Break`
- `Inside Ideas with Marc Buckley Innovators Magazine, OnePoint5 Media, & MaNaBu New Promo Trailer`
- `Signs of the Times Episode 5 | AI & What's Ahead For The Next 7 Years with Tomi Arayomi`
- `Elite Dangerous: Touchdown | Let's Take This Odyssey Cinematic ft.music by Tom Cook & vocals by Heli`

## Weak-Label Caveat (Hinglish Summary)

> Ye dataset ke labels humans ne manually verify nahi kiye — ye **AI-generated weak labels** hain jo sirf `video_title` dekhkar assign hue hain. Notice karo Class `1` ke examples: makeup tutorial, cupcakes, dating tips, tennis `#shorts` — sab "other_educational" hain, par har kisi ke liye personally **productive nahi** hote! Isliye:
> 1. Baseline model **sirf title-only** train kiya (annotation setup match + 273 empty descriptions ka issue avoid).
> 2. `video_description` alag experiment mein test kiya.
> 3. `channel_id` ko feature mein **bilkul nahi** dala — warna model channel identity yaad kar leta instead of content.
