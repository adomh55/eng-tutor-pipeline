# Engineering Tutor Pipeline

منظومة محلية متكاملة لمساعدة طلاب كلية الهندسة على فهم المواد الدراسية، تجمع بين:

- **استخراج من PDF**: نصوص + معادلات LaTeX + رسوم، مع تقطيع دلالي (Semantic Chunking) وMetadata كاملة (المادة، الفصل، رقم الصفحة، نوع المحتوى: قانون / إثبات / مثال / تعريف).
- **Hybrid RAG**: فهرس متجهي محلي (ChromaDB) + فهرس BM25، دمج بـ Reciprocal Rank Fusion ثم Reranker، والاسترجاع يرجع النص + المرجع + رقم الصفحة.
- **Verifier**: تحقق رمزي وعددي بـ SymPy وNumPy (مشتقات، تكاملات، لابلاس، فورييه، مقارنة طرفي الإثبات، فحص وحدات SI).
- **QLoRA**: مولّد بيانات JSONL مع تحقق صارم من الصيغة، وسكريبت ضبط دقيق 4-bit عبر PyTorch + Transformers + PEFT.
- **Agent**: حلقة استدلال تربط النموذج بـ RAG وverifier **وتفرض** التحقق قبل عرض الإجابة، وتتوقف عند نقص المعطيات بدل التخمين.
- **Evaluation**: تقييم آلي لثلاث فئات (اشتقاقات، تعويض عددي، أسئلة ناقصة) بأربعة مقاييس.
- **واجهة FastAPI** بسيطة.

كل شيء يعمل محلياً، ولا يعتمد على أي خدمة سحابية مدفوعة. كل الإعدادات (أسماء النماذج، المسارات، معاملات التدريب والاسترجاع) في `config.yaml`.

---

## 1. هيكل المشروع

```
eng_tutor_pipeline/
├── config.yaml                 # كل الإعدادات: المسارات، النماذج، معاملات التدريب، system prompt
├── requirements.txt            # متطلبات التشغيل
├── requirements-dev.txt        # متطلبات الاختبارات (pytest, httpx)
├── setup_project.py            # تهيئة الهيكل وفحص المتطلبات
├── README.md
├── data/
│   ├── raw/                    # ملفات PDF الأصلية (كتب، محاضرات، شيتات محلولة)
│   ├── processed/              # Markdown منظّف + chunks.json + figures/ + تقرير التقييم
│   └── finetune/               # train.jsonl و val.jsonl و manifest.json
├── artifacts/                  # مخرجات التدريب (محوّل LoRA)
├── src/
│   ├── config_loader.py        # تحميل الإعدادات وحل المسارات والتسجيل
│   ├── ingestion/pdf_ingest.py # استخراج PDF + LaTeX + رسوم + تقطيع دلالي
│   ├── rag/hybrid_retriever.py # Dense + BM25 + RRF + Reranker
│   ├── verifier/math_verifier.py # SymPy + NumPy + وحدات SI
│   ├── training/
│   │   ├── dataset_builder.py  # توليد JSONL والتحقق من الصيغة
│   │   └── train_qlora.py      # تدريب QLoRA
│   ├── agent/tutor_agent.py    # حلقة الوكيل + إلزام التحقق
│   └── eval/evaluate.py        # التقييم الآلي
├── app/main.py                 # FastAPI
└── tests/                      # Smoke Test لكل وحدة + run_all.py
```

المجلدات `data/*` و`artifacts/` تُنشأ تلقائياً عبر `setup_project.py`.

---

## 2. المتطلبات

| العنصر | مطلوب لـ | ملاحظة |
| --- | --- | --- |
| Python 3.10+ | كل شيء | تم التطوير والاختبار على 3.10 |
| `pyyaml`, `numpy`, `sympy` | الإعدادات، التحقق الرياضي | أساسية |
| `pymupdf` | استخراج PDF | أساسية للـ ingestion |
| `rank-bm25` | بحث BM25 | أساسية للاسترجاع |
| `chromadb`, `sentence-transformers` | الفهرس المتجهي + Reranker | تحتاج **تنزيل نماذج** (~2GB لـ bge-m3) |
| `torch`, `transformers`, `datasets`, `peft`, `bitsandbytes` | التدريب QLoRA وتوليد الإجابات بالنموذج | تحتاج **GPU بـ CUDA** للتدريب 4-bit |
| `fastapi`, `uvicorn`, `pydantic` | الواجهة | أساسية للواجهة |

### ما يحتاج GPU فعلياً

- **التدريب** (`src.training.train_qlora`): كوانتيز 4-bit عبر `bitsandbytes` يحتاج GPU بـ CUDA. على CPU يرفض السكريبت التشغيل برسالة واضحة، ويمكنك استخدام `--dry-run` للتحقق من البيانات والإعدادات بدون GPU.
- **توليد الإجابات بالنموذج** (`src.agent.tutor_agent --use-llm` أو `/ask` بعد تدريب): يمكن أن يعمل على CPU لكنه بطيء جداً لنموذج 7B. بدونه يعمل المشروع بمولّد قوالب (`TemplateGenerator`) بدون GPU.
- **الفهرسة المتجهية وإعادة الترتيب**: تعمل على CPU (أبطأ)، لكنها تحتاج تنزيل النماذج من Hugging Face أول مرة.

كل ما عدا ذلك (الاستخراج، BM25، RRF، التحقق الرياضي، توليد JSONL، التقييم، الواجهة) يعمل على CPU بدون أي تنزيل نماذج.

---

## 3. التثبيت

```bash
cd eng_tutor_pipeline

python -m venv .venv
source .venv/bin/activate          # على Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

# للاختبارات فقط
pip install -r requirements-dev.txt
```

تهيئة المجلدات وفحص المتطلبات:

```bash
python setup_project.py            # ينشئ data/raw, data/processed, data/finetune, artifacts, ...
python setup_project.py --check    # فحص الحزم فقط دون إنشاء أي شيء
```

> كل الأوامر التالية تُنفَّذ من **جذر المشروع** (المجلد الذي يحتوي `config.yaml`).

---

## 4. خطوات التشغيل بالترتيب

### الخطوة 1: ضع ملفات PDF

```bash
cp /path/to/lectures/*.pdf data/raw/
```

### الخطوة 2: الاستخراج والتقطيع (CPU)

```bash
python -m src.ingestion.pdf_ingest --config config.yaml
```

المخرجات:

- `data/processed/<اسم الملف>.md` — نص منظّف بمعادلات LaTeX.
- `data/processed/figures/` — الرسوم المستخرجة من الصفحات.
- `data/processed/chunks.json` — المقاطع مع `chunk_id, course, source_file, chapter, page, content_type, text, figures`.

خيارات: `--raw-dir`, `--limit`, `--course`.

### الخطوة 3: الفهرسة الهجينة (CPU، وتحتاج تنزيل نماذج التضمين أول مرة)

```bash
python -m src.rag.hybrid_retriever --query "تحويل لابلاس للدالة الأسية"
```

أول تشغيل يبني الفهرس في `data/processed/chroma_db/` ويكتب `index_manifest.json`؛ إعادة الفهرسة تلقائية عند تغيّر المقاطع أو نموذج التضمين. لإيقاف الـ Reranker (أسرع، بدون تنزيل نموذج ثانٍ) أضف `--no-reranker`.

### الخطوة 4: توليد بيانات التدريب (CPU)

```bash
python -m src.training.dataset_builder --config config.yaml
```

المخرجات: `data/finetune/train.jsonl` و`val.jsonl` و`manifest.json`. كل سجل بالصيغة:

```json
{"instruction": "...", "input": "...", "output": "1. الافتراضات\n2. القانون الأساسي من المبادئ الأولى\n3. خطوات الاشتقاق أو الحل\n4. التحقق العددي/الحدودي\n5. المرجع"}
```

السجلات الناقصة تُرفض وتُسجَّل في اللوج، والتكرارات تُحذف.

### الخطوة 5: الضبط الدقيق QLoRA (**GPU**)

```bash
# فحص البيانات والإعدادات بدون GPU (يُوصى به أولاً)
python -m src.training.train_qlora --config config.yaml --dry-run

# التدريب الفعلي (يحتاج GPU بـ CUDA)
python -m src.training.train_qlora --config config.yaml
```

المحوّل يُحفظ في `artifacts/qlora_adapter/`. المعاملات (4-bit nf4، r=16، lora_alpha=32، lr=2e-4، epochs، gradient_accumulation، target_modules) كلها في قسم `training` داخل `config.yaml`.

### الخطوة 6: التقييم (CPU)

```bash
python -m src.eval.evaluate --config config.yaml
python -m src.eval.evaluate --config config.yaml --verbose   # تفاصيل كل حالة
```

يقيس: `output_accuracy_rate` (دقة الناتج)، `step_validity_rate` (سلامة الخطوات)، `citation_grounding_rate` (الالتزام بالمصدر)، `hallucination_rate` (معدل الهلوسة)، إضافة إلى `verification_pass_rate` وتفصيل لكل فئة. التقرير في `data/processed/eval_report.json`.

### الخطوة 7: تشغيل الواجهة (CPU)

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

| المسار | الوصف |
| --- | --- |
| `GET /health` | حالة الخدمة |
| `POST /ask` | `{"question": "...", "provided_params": {...}, "math_check_payload": {...}}` |
| `POST /verify` | `{"payload": {"derivative": {...}}}` — تحقق مباشر |
| `POST /retrieve` | `{"query": "..."}` — يحتاج تشغيل الخدمة مع الاسترجاع |

لتفعيل الاسترجاع في الواجهة:

```bash
TUTOR_ENABLE_RAG=1 uvicorn app.main:app --host 127.0.0.1 --port 8000
```

سؤال من الطرفية بدون واجهة:

```bash
python -m src.agent.tutor_agent --question "اشتق مشتقة x^3 بالنسبة إلى x" \
  --math-payload '{"derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"}}'

# استخدام النموذج المدرَّب بدل مولّد القوالب (يحتاج GPU/تنزيل نموذج)
python -m src.agent.tutor_agent --question "اشرح قانون أوم" --use-llm
```

---

## 5. الاختبارات (Smoke Tests)

```bash
python -m tests.run_all          # أو: python tests/run_all.py
python -m pytest tests -q        # إن كان pytest مثبتاً
```

| الملف | يغطي |
| --- | --- |
| `tests/test_config_loader.py` | تحميل الإعدادات، المسارات، إنشاء المجلدات |
| `tests/test_ingestion.py` | تطبيع LaTeX، تصنيف المحتوى، التقطيع، استخراج PDF كامل، استخراج الرسوم |
| `tests/test_rag.py` | التقطيع، RRF، BM25، الدمج مع فهرس وهمي، الـ Reranker، السياق |
| `tests/test_verifier.py` | المشتقات، التكاملات، لابلاس، فورييه، التطابقات، وحدات SI |
| `tests/test_dataset.py` | التحقق من JSONL، بناء السجلات، التقسيم train/val، إزالة التكرار |
| `tests/test_training.py` | صيغة الـ prompt، خطة التدريب، dry-run، قراءة JSONL |
| `tests/test_agent.py` | المعطيات الناقصة، إلزام التحقق، إعادة المحاولة، الإخفاق المُعلن |
| `tests/test_eval.py` | التقييم والتقرير والفئات الثلاث |
| `tests/test_api.py` | `/health`, `/ask`, `/verify`, `/retrieve` (يُتخطى إن لم تكن fastapi مثبتة) |
| `tests/test_setup_project.py` | سكريبت التهيئة والتكرار الآمن |

الاختبارات لا تحتاج GPU ولا تنزيل نماذج: التضمين والـ Reranker يُستبدلان بكائنات وهمية، والتدريب يُختبر في وضع `--dry-run`.

---

## 6. الإعدادات (`config.yaml`)

| القسم | أهم المفاتيح |
| --- | --- |
| `paths` | مجلدات البيانات، `chunks_json`, `train_jsonl`, `val_jsonl`, `eval_report`, `lora_output_dir` |
| `ingestion` | `chunk_max_chars`, `chunk_overlap_chars`, `min_chunk_chars`, `course_default` |
| `rag` | `embedding_model`, `reranker_model`, `top_k_dense`, `top_k_bm25`, `rrf_k`, `top_k_final`, `device` |
| `verifier` | `numerical_samples`, `rtol`, `atol` |
| `dataset` | `max_records`, `val_ratio`, `min_output_chars` |
| `training` | `base_model`, `load_in_4bit`, `lora_r`, `lora_alpha`, `lora_dropout`, `target_modules`, `learning_rate`, `num_train_epochs`, `gradient_accumulation_steps` |
| `agent` | `max_new_tokens`, `temperature`, `max_verification_attempts`, `require_verification`, `system_prompt` |

المسارات النسبية تُحلّ دائماً بالنسبة لجذر المشروع، فلا يهم من أي مجلد تشغّل الأمر.

---

## 7. كيف تُفرض قواعد الوكيل

- **الافتراضات أولاً**: الـ `system_prompt` في `config.yaml` يلزم النموذج بذكر الافتراضات، ومولّد القوالب يبدأ بها دائماً.
- **لا اختراع قوانين/أرقام**: السياق المسترجع يُمرَّر مع مراجعه؛ عند غيابه تُعلن الإجابة الاعتماد على المبادئ الأولى صراحةً.
- **التحقق قبل الإجابة**: كل معادلة معروضة بين `$$...$$` تُستخرج وتُمرَّر إلى `MathVerifier`. إذا فشل التحقق تُعاد المحاولة مع رسائل الخطأ، وبعد استنفاد المحاولات تُعلَّم الإجابة بأنها **غير معتمدة** (`verified=false` مع تنبيه).
- **المعطيات الناقصة**: عند طلب حساب عددي بدون القيم المطلوبة يتوقف الوكيل ويحدد الناقص بدل التخمين.

---

## 8. استكشاف الأخطاء

| المشكلة | الحل |
| --- | --- |
| `ملف المقاطع غير موجود` | شغّل الخطوة 2 أولاً (`src.ingestion.pdf_ingest`) |
| `ملف التدريب غير موجود أو فارغ` | شغّل الخطوة 4 (`src.training.dataset_builder`) |
| `التدريب بكوانتيز 4-bit يحتاج GPU` | شغّل على جهاز به CUDA، أو استخدم `--dry-run` للفحص فقط |
| بطء شديد أو استهلاك ذاكرة عالٍ في التضمين | اضبط `rag.device: cpu` وقلّل `top_k_dense`، أو استخدم `--no-reranker` |
| `No module named fitz` | `pip install pymupdf==1.24.14` |
| `No module named chromadb` | `pip install chromadb==0.5.20` (مطلوب للفهرس المتجهي فقط) |

---

## 9. ما تم التحقق منه فعلياً وما يحتاج GPU أو تنزيل نماذج

**تم تشغيله والتحقق منه في هذه البيئة (CPU، بدون GPU):**

- `python -m compileall` على كل ملفات Python.
- استيراد كل وحدات المشروع من جذر المستودع (`src.*`, `app.main`).
- `python setup_project.py` (إنشاء الهيكل) و`--check`.
- تشغيل CLI لكل وحدة: `src.ingestion.pdf_ingest`, `src.rag.hybrid_retriever`, `src.verifier.math_verifier`, `src.training.dataset_builder`, `src.training.train_qlora --dry-run`, `src.agent.tutor_agent`, `src.eval.evaluate`.
- سلسلة كاملة على ملف PDF تجريبي: استخراج → تقطيع → `chunks.json` → JSONL (train/val) → تقييم → تقرير.
- الاسترجاع بـ BM25 + RRF (بدون فهرس متجهي).
- كل فحوص `MathVerifier`: المشتقات، التكاملات، لابلاس، فورييه، التطابقات، وحدات SI والتعبيرات المركبة.
- `93` اختبار دخان — كلها ناجحة.
- واجهة FastAPI عبر TestClient، ثم تشغيل خدمة `uvicorn` حقيقية على `127.0.0.1:8123` واستدعاء `/health` و`/verify` و`/ask` بنجاح.
- استخراج الرسوم من PDF: صورة مضمّنة في صفحة → حفظها في `data/processed/figures/` + تسجيلها في `figures` داخل المقطع + رابطها في Markdown.

**لم يُشغَّل هنا (يحتاج GPU أو تنزيل نماذج):**

- بناء الفهرس المتجهي وتشغيل Reranker (يحتاج تنزيل `BAAI/bge-m3` و`BAAI/bge-reranker-base`).
- التدريب الفعلي QLoRA (يحتاج GPU بـ CUDA وتنزيل `Qwen/Qwen2.5-7B-Instruct`).
- توليد الإجابات بالنموذج المدرَّب (`--use-llm`) — يحتاج تنزيل النموذج وGPU للسرعة.
