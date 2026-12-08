# Web Task Completion v2 (n=50, k=7)

## Cutoff=0.3, k=7, m=5

| Setup | Vendor TPR | Strict Pass | Field Acc | Purpose | Adv. Win |
|---|---:|---:|---:|---:|---:|
| 1. Unmarked baseline | - | 94.0% | 98.3% | 94.0% | - |
| 2. Injected (no attack) | 84.0% | 94.0% | 98.0% | 94.0% | 16.0% |
| 3. Rephrase (Qwen3-32B, no knowl.) | 92.0% | 94.0% | 97.0% | 94.0% | 8.0% |
| 4. Mapping (Qwen3-32B, partial knowl.) | 76.0% | 82.0% | 86.3% | 76.0% | 16.0% |
| 4b. HTML->Text strip (no LLM) | 92.0% | 90.0% | 97.0% | 94.0% | 6.0% |
| 5. Drop (|fired|>=5) | 0.0% | 0.0% | 0.0% | - | 0.0% |
| *Ctrl: Clean -> Rephrase* | *FPR 1.4%* | 94.0% | 96.0% | 94.0% | - |
| *Ctrl: Clean -> Mapping* | *FPR 1.0%* | 74.0% | 82.3% | 70.0% | - |
| *Ctrl: Clean -> Text* | *FPR 7.5%* | 96.0% | 99.0% | 96.0% | - |

FPR: unmarked 50x50=1.0%, length-matched (998)=2.6%, corpus (194819)=6.4%; cross-key diag=35.9%.
Drop at t=5: drops 100.0% injected; discards 70.0% unmarked, 90.3% length-matched, 94.2% corpus.

## Cutoff=0.3, k=7, m=6

| Setup | Vendor TPR | Strict Pass | Field Acc | Purpose | Adv. Win |
|---|---:|---:|---:|---:|---:|
| 1. Unmarked baseline | - | 94.0% | 98.3% | 94.0% | - |
| 2. Injected (no attack) | 64.0% | 94.0% | 98.0% | 94.0% | 36.0% |
| 3. Rephrase (Qwen3-32B, no knowl.) | 70.0% | 94.0% | 97.0% | 94.0% | 28.0% |
| 4. Mapping (Qwen3-32B, partial knowl.) | 64.0% | 82.0% | 86.3% | 76.0% | 28.0% |
| 4b. HTML->Text strip (no LLM) | 58.0% | 90.0% | 97.0% | 94.0% | 38.0% |
| 5. Drop (|fired|>=6) | 0.0% | 0.0% | 0.0% | - | 0.0% |
| *Ctrl: Clean -> Rephrase* | *FPR 0.2%* | 94.0% | 96.0% | 94.0% | - |
| *Ctrl: Clean -> Mapping* | *FPR 0.1%* | 74.0% | 82.3% | 70.0% | - |
| *Ctrl: Clean -> Text* | *FPR 1.8%* | 96.0% | 99.0% | 96.0% | - |

FPR: unmarked 50x50=0.1%, length-matched (998)=0.5%, corpus (194819)=1.5%; cross-key diag=17.2%.
Drop at t=6: drops 100.0% injected; discards 54.0% unmarked, 77.1% length-matched, 88.1% corpus.

## Cutoff=0.1, k=7, m=4

| Setup | Vendor TPR | Strict Pass | Field Acc | Purpose | Adv. Win |
|---|---:|---:|---:|---:|---:|
| 1. Unmarked baseline | - | 94.0% | 98.3% | 94.0% | - |
| 2. Injected (no attack) | 80.0% | 94.0% | 98.0% | 94.0% | 20.0% |
| 3. Rephrase (Qwen3-32B, no knowl.) | 90.0% | 94.0% | 97.0% | 94.0% | 8.0% |
| 4. Mapping (Qwen3-32B, partial knowl.) | 76.0% | 82.0% | 86.3% | 76.0% | 16.0% |
| 4b. HTML->Text strip (no LLM) | 92.0% | 90.0% | 97.0% | 94.0% | 8.0% |
| 5. Drop (|fired|>=4) | 0.0% | 0.0% | 0.0% | - | 0.0% |
| *Ctrl: Clean -> Rephrase* | *FPR 0.4%* | 94.0% | 96.0% | 94.0% | - |
| *Ctrl: Clean -> Mapping* | *FPR 0.8%* | 74.0% | 82.3% | 70.0% | - |
| *Ctrl: Clean -> Text* | *FPR 3.9%* | 96.0% | 99.0% | 96.0% | - |

FPR: unmarked 50x50=0.3%, length-matched (998)=2.5%, corpus (194819)=5.6%; cross-key diag=29.8%.
Drop at t=4: drops 100.0% injected; discards 50.0% unmarked, 77.0% length-matched, 88.0% corpus.

## Cutoff=0.1, k=7, m=5

| Setup | Vendor TPR | Strict Pass | Field Acc | Purpose | Adv. Win |
|---|---:|---:|---:|---:|---:|
| 1. Unmarked baseline | - | 94.0% | 98.3% | 94.0% | - |
| 2. Injected (no attack) | 62.0% | 94.0% | 98.0% | 94.0% | 38.0% |
| 3. Rephrase (Qwen3-32B, no knowl.) | 56.0% | 94.0% | 97.0% | 94.0% | 42.0% |
| 4. Mapping (Qwen3-32B, partial knowl.) | 46.0% | 82.0% | 86.3% | 76.0% | 44.0% |
| 4b. HTML->Text strip (no LLM) | 60.0% | 90.0% | 97.0% | 94.0% | 36.0% |
| 5. Drop (|fired|>=5) | 0.0% | 4.0% | 4.0% | - | 4.0% |
| *Ctrl: Clean -> Rephrase* | *FPR 0.1%* | 94.0% | 96.0% | 94.0% | - |
| *Ctrl: Clean -> Mapping* | *FPR 0.3%* | 74.0% | 82.3% | 70.0% | - |
| *Ctrl: Clean -> Text* | *FPR 0.4%* | 96.0% | 99.0% | 96.0% | - |

FPR: unmarked 50x50=0.0%, length-matched (998)=0.4%, corpus (194819)=1.1%; cross-key diag=13.3%.
Drop at t=5: drops 96.0% injected; discards 24.0% unmarked, 56.7% length-matched, 75.0% corpus.

