# How Our Project Compares to Published Research

**Project:** AI vs Human Text Classification · **Author:** Zenab Noor

This document compares our project with 6 well-known research papers on detecting AI-generated text, in simple words.
For each paper it gives **what they did**, **their reported results** (accuracy, precision, F1 and others),
**how ours compares**, and **future directions**. All numbers are taken from the papers themselves. When a paper
does not report a metric, this document says **"not reported"** instead of guessing.

---

## 1. Our project in short

| | |
|---|---|
| **Goal** | Tell whether an essay was written by a **Human (0)** or by **AI (1)** |
| **Data** | 362,872 student-style essays from Kaggle (50% Human, 50% AI). Test set: 72,575 unseen essays |
| **Features** | **TF-IDF** (which words are used) + **8 writing-style numbers** (word length, sentence length, punctuation, …) |
| **Models** | Logistic Regression, Linear SVM, Random Forest (classical Machine Learning) |
| **Deployment** | A Streamlit web app: paste an essay and get "Human" or "AI" with a percentage |

**Our results on the 72,575 test essays:**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 99.89% | 99.95% | 99.83% | 0.9989 | 1.0000 |
| **Linear SVM (final model)** | **99.85%** | **99.96%** | **99.75%** | **0.9985** | **1.0000** |
| Random Forest (style only) | 96.02% | 96.24% | 95.79% | 0.9602 | 0.9926 |

*Simple meaning:* **accuracy** = how many essays were right overall. **Precision** = when the model says "AI",
how often it really is AI. **Recall** = how many of the real AI essays it caught. **F1** = the balance of precision and
recall. **AUROC** = how well it separates the two classes (1.0 is perfect, 0.5 is guessing).

---

## 2. The 6 research papers

| # | Paper | Authors (year, venue) | Link |
|---|---|---|---|
| 1 | GLTR: Statistical Detection and Visualization of Generated Text | Gehrmann et al. (2019, ACL Demo Track) | https://arxiv.org/abs/1906.04043 |
| 2 | How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection (HC3) | Guo et al. (2023) | https://arxiv.org/abs/2301.07597 |
| 3 | DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature | Mitchell et al. (2023, ICML) | https://arxiv.org/abs/2301.11305 |
| 4 | GPT detectors are biased against non-native English writers | Liang et al. (2023, *Patterns*) | https://arxiv.org/abs/2304.02819 |
| 5 | M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection | Wang et al. (2023) | https://arxiv.org/abs/2305.14902 |
| 6 | Ghostbuster: Detecting Text Ghostwritten by Large Language Models | Verma et al. (2024, NAACL) | https://arxiv.org/abs/2305.15047 |

---

## 3. Each paper in detail

### Paper 1: GLTR (2019)
**What they did:** a tool that colours each word by how "predictable" it is for a language model (GPT-2 or BERT).
AI text uses very predictable words, so it looks different. The tool helps **humans** spot fake text.

**Reported results**

| Metric | Result |
|---|---|
| Accuracy (humans, without the tool) | **54.2%** |
| Accuracy (humans, with the GLTR tool) | **72.3%** |
| AUC (automatic detector, "Top-K buckets" with GPT-2) | **0.87** (simple bag-of-words baseline: 0.63) |
| Precision / Recall / F1 | Not reported |

**Compared to ours:** GLTR helps a person decide; ours decides **automatically**. Their best automatic AUC was 0.87;
ours is about 1.00. But their test (news articles, 2019 models) is different from ours.

**Future direction (from the authors):** test how the method holds up against cleverer, *adversarial* ways of
generating text and against hidden prompts, and use the method inside automatic classifiers that help moderators on
social media and review sites.

**Future direction for our project:** add word-predictability features like GLTR's to our TF-IDF and style features.

---

### Paper 2: HC3, "How Close is ChatGPT to Human Experts?" (2023)
**What they did:** collected tens of thousands of answers to the same questions written by **human experts and by
ChatGPT** (finance, medicine, law, psychology, open questions). They studied the differences and built 3 detectors:
GLTR features + Logistic Regression, a fine-tuned RoBERTa model, and a perplexity check.

**Reported results**

| Metric | Result |
|---|---|
| F1, RoBERTa (full answers) | **99.82%** |
| F1, GLTR + Logistic Regression (full answers) | **98.26%–98.31%** |
| F1 on single sentences (harder) | RoBERTa **81.89%**, GLTR **71.58%** |
| Humans spotting ChatGPT | Experts with pairs: **90%**, single expert: **81%**, amateurs: **48%** |
| Accuracy / Precision / Recall | Not reported (F1 only) |

**Compared to ours:** very similar results. Their GLTR + **Logistic Regression** (98.3% F1) is close to our classical
models (99.85–99.89% F1). It also shows that **short texts are much harder** (F1 drops to 72–82%), which matches our
finding that short sentences are unreliable.

**Future direction (from the authors):** collect more **balanced data** from more styles, sources and languages;
test **special prompts** (e.g. "pretend you are Shakespeare") that might fool detectors; and try out-of-distribution
or anomaly-detection methods.

**Future direction for our project:** test our model on short texts and on AI essays written with special prompts.

---

### Paper 3: DetectGPT (2023)
**What they did:** detect AI text **without training any classifier** ("zero-shot"). They slightly change the text many
times and check how a large language model scores the changed versions. AI text reacts in a special way.

**Reported results**

| Metric | Result |
|---|---|
| AUROC, fake news by GPT-NeoX (20B) | **0.95** (best earlier method: 0.81) |
| Average AUROC over 5 models | News (XSum) **0.97**, Wikipedia Q&A (SQuAD) **0.92**, stories (WritingPrompts) **0.97** |
| Accuracy / Precision / Recall / F1 | Not reported (AUROC only) |

**Compared to ours:** opposite approach. DetectGPT needs a **big language model**, its token probabilities and a lot of
computing, but no training data. Ours needs training data but is tiny and fast (a model under 1 MB that trains in
seconds). Our AUROC (about 1.00) is higher, but on a different dataset. Interestingly, the Ghostbuster paper (Paper 6)
tested DetectGPT on **student essays**, and it scored only **67.3 F1** there.

**Future direction (from the authors):** combine DetectGPT with **watermarking**; use several scoring models together
so it works on closed (black-box) models; study whether clever **prompts can hide AI text**; and check if the idea works
for audio, video and images. They also note its limits: it needs model probabilities and is compute-heavy.

**Future direction for our project:** compare our classifier with a zero-shot method on the same essays.

---

### Paper 4: "GPT detectors are biased against non-native English writers" (2023)
**What they did:** tested 7 popular AI detectors (e.g. GPTZero, OpenAI, Originality.AI) on 91 TOEFL essays by
**non-native** writers and 88 essays by **native** US 8th-grade students. All the essays were written by humans.

**Reported results**

| Metric | Result |
|---|---|
| False positive rate, non-native essays | **61.22%** on average (humans wrongly called AI) |
| False positive rate, native essays | **5.19%** on average |
| Non-native essays flagged by at least one detector | **97.8%** (89 of 91) |
| After asking ChatGPT to "enhance word choices" in the non-native essays | False positive rate fell to **11.77%** |
| Accuracy / Precision / Recall / F1 | Not reported |

**Compared to ours:** this is a **warning** for every detector, including ours. Simple vocabulary was mistaken for AI.
Our model also uses word choice and style, so it could show the same bias. We could not test this, because our
dataset does not say who is a native speaker.

**Future direction (from the authors):** larger and more diverse datasets; a **systematic fairness evaluation** of
detectors; and detection methods that go **beyond perplexity** alone (for example watermarking).

**Future direction for our project:** test our model on non-native English essays (e.g. TOEFL) before any real use, and
never use it as the only evidence against a student.

---

### Paper 5: M4 (2023)
**What they did:** built a large benchmark with text from **many AI models (generators), many subjects (domains) and
many languages**, and tested detectors on it: RoBERTa, XLM-R, GLTR + Logistic Regression, stylistic features, and others.

**Reported results**

| Metric | Result |
|---|---|
| XLM-R detector vs humans, Reddit texts | Accuracy **99.6%**, Precision **99.2%**, Recall **100%**, F1 **99.6%** |
| XLM-R detector vs humans, arXiv texts | Accuracy, Precision, Recall, F1 all **100%** |
| Main finding | Detectors work well on familiar data but **struggle on new domains or new AI models**, often mistaking machine text for human text |

**Compared to ours:** M4's in-domain scores (99.6–100%) are like ours (99.85%). Their key lesson is that these scores
**fall on unseen data**. Our test essays come from the same dataset as our training essays, so our 99.85% should be
read as "**on this dataset**".

**Future direction (from the authors):** extend the benchmark with more generators, domains, languages and tasks.

**Future direction for our project:** test on essays from other sources and from newer AI models (cross-domain and
cross-generator testing).

---

### Paper 6: Ghostbuster (2024), the closest to our project
**What they did:** run each document through smaller language models, pick the most useful features with a search,
and train a **simple classifier** on them. They created new datasets of **student essays**, creative writing and news.

**Reported results (F1)**

| Detector | All domains | Student essays (in-domain) | Student essays (new domain) |
|---|---|---|---|
| **Ghostbuster** | **99.0** | **99.5** | **97.7** |
| RoBERTa | 98.1 | 97.4 | 71.4 |
| GPTZero | 93.1 | 83.9 | 83.9 |
| DetectGPT | 57.4 | 67.3 | 67.3 |

Accuracy on **non-native** essays (TOEFL, 91 essays): Ghostbuster **74.7%**, RoBERTa 96.7%, GPTZero 92.3%.
Precision / Recall: not reported (F1 only).

**Compared to ours:** the most similar paper: **student essays + hand-picked features + a simple classifier**. Our F1
(**99.85**) is similar to theirs on essays (**99.5**), but theirs also stays high on *new* kinds of text (97.7), which we
have not tested. Ghostbuster also uses language-model probability features; ours uses word counts and writing style
only, which is simpler and needs no language model.

**Future direction (from the authors):** balance false positives against false negatives; handle **lightly edited**
AI text; detect **mixed** human + AI text at paragraph level; and **explain** decisions. They strongly discourage using
detectors to punish students without human review.

**Future direction for our project:** add language-model features, test on paraphrased and edited AI essays, and show
explanations in the app (our top-words chart is a first step).

---

## 4. Side-by-side comparison

| | Accuracy | Precision | Recall | F1 | AUROC | Text type | Needs a language model? |
|---|---|---|---|---|---|---|---|
| **Ours (Linear SVM)** | **99.85%** | **99.96%** | **99.75%** | **99.85** | **≈1.00** | Student essays | ❌ No |
| GLTR | 72.3% (humans with tool) | — | — | — | 0.87 | News | ✅ Yes |
| HC3 (RoBERTa / GLTR+LR) | — | — | — | 99.82 / 98.3 | — | Q&A, 5 subjects | ✅ Yes |
| DetectGPT | — | — | — | — | 0.95 | News, Q&A, stories | ✅ Yes (large) |
| Liang et al. (7 detectors) | — | — | — | — | — | Human essays only | — |
| M4 (XLM-R, Reddit) | 99.6% | 99.2% | 100% | 99.6 | — | Many domains, languages | ✅ Yes |
| Ghostbuster | — | — | — | 99.0 | — | Essays, stories, news | ✅ Small ones |

"—" means the paper does not report that metric. For Liang et al., the key number is a **61.22% false positive
rate** on non-native essays.

> **Important:** these numbers come from **different datasets and settings**, so they cannot be compared directly.
> A higher number does not automatically mean a better method.

---

## 5. Where our project stands

**Strengths ✅**

- **Results as good as the research models on in-domain data** (99.85% accuracy, 99.96% precision), using simple classical ML.
- **Fast and cheap:** no large language model, trains in seconds, model under 1 MB.
- **Large data:** 362,872 essays.
- **Explainable:** shows which words and writing habits point to AI.
- **Usable:** deployed as a working web app.

**Weaknesses ⚠️ (what the papers warn about)**

- **One domain only:** essays on a few topics. M4 and Ghostbuster show scores drop on new kinds of text.
- **Possible bias:** not tested on non-native English writers (Liang et al.).
- **Short and edited texts:** harder (HC3, Ghostbuster). Our model also struggles with very short text.

---

## 6. Overall future directions for our project

1. **Cross-domain testing:** essays from other sources, and text from newer AI models (M4, Ghostbuster).
2. **Fairness check:** test on non-native English essays (Liang et al.).
3. **Stronger features:** add language-model probability features (GLTR, Ghostbuster).
4. **Harder cases:** short texts, paraphrased or edited AI text, and mixed human + AI essays (HC3, Ghostbuster).
5. **Compare** with a zero-shot method such as DetectGPT, and with a fine-tuned RoBERTa model.
6. **Explain** each prediction in the app, and keep a human in the loop.

---

## 7. Conclusion

Our project follows the same family of methods as **Ghostbuster** and the classical detectors in **HC3** and **M4**:
extract useful features from text and train a classifier. On our essay dataset it reaches **99.85% accuracy, 99.96%
precision and 0.9985 F1**, similar to the best in-domain results in these papers, with a much simpler and faster model.
The papers also show two things we must be honest about: detectors often **lose accuracy on new kinds of text**
(M4, Ghostbuster), and they can be **unfair to non-native English writers** (Liang et al.). So our result is strong for
this dataset, and testing on wider and fairer data is the clear next step.

---

## Appendix: our model settings (parameters)

| Part | Setting | Value |
|---|---|---|
| Train / test split | test size, stratified, random_state | 20%, yes, 42 |
| TF-IDF | ngram_range / max_features / min_df / sublinear_tf | (1, 2) / 50,000 / 5 / True |
| Logistic Regression | SGDClassifier(loss="log_loss"), alpha | 1e-6 |
| Linear SVM | SGDClassifier(loss="modified_huber"), alpha | 3e-5 |
| Random Forest | n_estimators / min_samples_leaf / max_samples | 200 / 1 / 0.5 |
| Training | epochs (passes over the training data) | 5 |
| Validation | Stratified K-Fold | 5 folds |
| Grid search | alpha values / min_samples_leaf values | 1e-6, 3e-6, 1e-5, 3e-5, 1e-4 / 1, 5, 20, 50 |

---

## References

1. Gehrmann, S., Strobelt, H., & Rush, A. M. (2019). *GLTR: Statistical Detection and Visualization of Generated Text.* ACL 2019 Demo Track. https://arxiv.org/abs/1906.04043
2. Guo, B., et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection.* https://arxiv.org/abs/2301.07597
3. Mitchell, E., et al. (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.* ICML 2023. https://arxiv.org/abs/2301.11305
4. Liang, W., et al. (2023). *GPT detectors are biased against non-native English writers.* Patterns. https://arxiv.org/abs/2304.02819
5. Wang, Y., et al. (2023). *M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection.* https://arxiv.org/abs/2305.14902
6. Verma, V., et al. (2024). *Ghostbuster: Detecting Text Ghostwritten by Large Language Models.* NAACL 2024. https://arxiv.org/abs/2305.15047
