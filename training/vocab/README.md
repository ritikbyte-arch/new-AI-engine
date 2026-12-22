# Optional medicine and item names

Put plain text files here (`*.txt`, one name per line, UTF-8) and the generator will use those names in order,
request and goods-receipt conversations, besides the built-in generic list.

Good sources, once downloaded by you (check each licence before use):
- NLEM 2022 (National List of Essential Medicines, NPPA)
- Jan Aushadhi product list (PMBI): generic names and strengths
- Bharat Health Terminology Service (BHTS) or RxNorm: drug names only

Names and strengths only. No patient data of any kind: Synthea records are synthetic and could be added later as
vocabulary, but MIMIC-IV holds real (de-identified) patients and must not be used here.
