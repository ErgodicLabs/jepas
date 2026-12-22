# Data Preparation, Baselines, and SONAR Round-Trip Verification

Results from running the v1 `cdjepa` data preparation pipeline (`cdjepa data prepare`, `cdjepa data ocr`, `cdjepa data encode`, `cdjepa eval build`).

## Prepared Dataset Summary

* **Panels:** 17,719 cropped panels (`siglip_ref.safetensors`, shape `(17719, 768)`, 52 MB)
* **Dialogue bubbles:** 36,357 bubbles (`sonar_embeddings.safetensors`, shape `(36357, 1024)`, 143 MB)
* **Train SONAR vector scale:** L2 norm `mean = 0.215`, `std = 0.028`, `min = 0.136`, `max = 0.352`; mean per-dimension standard deviation `sigma_SONAR = 0.00589`. Because SONAR vectors are ~150x smaller in norm than a unit-variance 1024-dim Gaussian, SIGReg is applied to `E_V(I_all_masked) / 0.00589` so masked panel embeddings stay at SONAR's native scale.

## Mean-Embedding Centroid Baselines

Always predicting the mean `manga_train` SONAR embedding on the deterministic 1-in-10 and 1-in-50 Dialogue Cloze splits (duplicate `ocr_text` and same-page distractors excluded):

| Split | Dialogue Bubbles | 1-in-10 R@1 | 1-in-10 R@5 | 1-in-10 MRR | 1-in-50 R@1 | 1-in-50 R@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `manga_train` | 26,397 | — | — | — | — | — |
| `manga_val` | 4,518 | 0.101 | 0.497 | 0.293 | 0.020 | 0.098 |
| `manga_test` | 4,125 | 0.097 | 0.499 | 0.291 | 0.020 | 0.104 |
| `comix_val` (2 held-out books) | 395 | 0.091 | 0.486 | 0.286 | 0.020 | 0.106 |
| `comix_test` (3 held-out books) | 922 | 0.107 | 0.498 | 0.294 | 0.018 | 0.105 |

All four splits sit right at random chance (0.100 for 1-in-10 R@1, 0.020 for 1-in-50 R@1), confirming that predicting the centroid gives no shortcut advantage.

## Visual Masking Spot-Check

Each row shows a held-out test panel unmasked, single-bubble masked, and all-bubble masked (8% padding on each side), alongside the OCR text and the ground-truth SONAR round-trip decode (`E_SONAR(t) -> SONAR_200_text_decoder`):

![CD-JEPA masking and SONAR round-trip spot-check](../assets/masking_spotcheck.png)

## SONAR Round-Trip Samples

Ground-truth dialogue encoded with `cointegrated/SONAR_200_text_encoder` and decoded with `raxtemur/SONAR_200_text_decoder` (`eng_Latn`, zero fine-tuning):

| Split | Input `ocr_text` | SONAR Decoded Output |
| :--- | :--- | :--- |
| `manga_test` | What can't do wrong with it? | What can't go wrong with it? |
| `manga_test` | Did your brain get damaged too? | Did your brain get damaged too? |
| `manga_test` | Hey, I don't need any consol- ation- money, okay? | Hey, I don't need any consolation- money, okay? |
| `manga_test` | Ahahaha- hahaha.... til we meet again! | Ahahaha- hahaha.... until we meet again! |
| `manga_test` | Please take a look at this | Please take a look at this |
| `manga_test` | If you carry on like this, | If you continue like this, |
| `manga_test` | Could it be that I can't even protect | Could it be that I can't even protect |
| `comix_test` | A HAND GRENADE! | A Hand Grenade! |
| `comix_test` | SOMEBODY DIDN'T WANT THAT MAP TO BE SEEN! HE TOOK A DESPERATE CHANCE TRYING MURDER AT POLICE HEADQUARTERS! | Someone didn't want the map to be seen. He took a desperate chance trying to murder at police headquarters! |
| `comix_test` | A HELICOPTER! HIS ESCAPE WAS WELL PLANNED! | A Helicopter! His escape was Well Planned! |
| `comix_test` | THANKS SO MUCH, LIEUTENANT KEAN! I'LL HURRY ALONG! I'VE GOT SOME IMPORTANT SHOPPING TO DO! | Thank you very much, Lieutenant Kean! I'll hurry up! I have some important shopping to do! |
| `comix_test` | What's troubling you, Jim? You look worried! | What's bothering you, Jim? You look worried! |
