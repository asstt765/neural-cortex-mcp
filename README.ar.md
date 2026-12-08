<div dir="rtl" align="center">

# ‏Neural Cortex MCP — الذاكرة العصبية الترابطية لوكلاء الذكاء الاصطناعي

‏**ذاكرة محلية هجينة (`100% Local-First`) لوكلاء البرمجة مثل Claude Code وClaude Desktop وCursor وAntigravity.**  
‏تدمج بين **`SQLite FTS5 BM25`**، و**شبكة تنشيط منتشر من خطوتين (`2-Hop Spreading Activation`)**، و**حذف الأسرار التلقائي قبل الحفظ**، مع دعم اختياري لمتجهات **`ONNX` متعددة اللغات (عربي ↔ إنجليزي)** داخل سيرفر `MCP` خفيف وسريع.

[English](README.md) | **العربية**

<br />

<img src="docs/assets/cortex-3d-preview.png" alt="Neural Cortex 3D Interactive Visualizer" width="900" />

</div>

---

<div dir="rtl">

## ‏لماذا Neural Cortex؟

- ‏**محلي `100%` وبتكلفة `$0`:** لا يتم إرسال أي ملاحظات برمجية أو تاريخ مشاريع إلى خوادم سحابية.
- ‏**يعمل بدون اعتماديات إضافية في الوضع الأساسي:** يعتمد فقط على مكتبة Python القياسية + `SQLite FTS5`، ويمكن ترقيته اختيارياً بـ `[vectors]` للبحث الدلالي بالمعنى عبر `50+` لغة.
- ‏**مقاوم لتداخل المشاريع (`Generic-Hub Damping`):** يخفض تلقائياً انتشار التنشيط عبر عقد المستخدم العامة (`user`) حتى لا تختلط ذكريات مشاريع مختلفة ببعضها.
- ‏**أمان وحذف أسرار مدمج:** ينقّي التوكنات ومفاتيح API وكلمات المرور تلقائياً عبر `redact_secrets()` قبل التخزين.
- ‏**تصور ثلاثي الأبعاد تفاعلي (`3D Brain Visualizer`):** يصدّر شبكة ذكرياتك إلى ملف `HTML5 Canvas` مستقل يدعم العربية والبحث والدوران 360 درجة.

---

## ‏التثبيت السريع

</div>

```bash
# الوضع الأساسي (بدون اعتماديات خارجية)
pip install git+https://github.com/asstt765/neural-cortex-mcp.git

# الوضع الكامل مع المتجهات الدلالية متعددة اللغات (ONNX)
pip install "neural-cortex-mcp[vectors] @ git+https://github.com/asstt765/neural-cortex-mcp.git"
neural-cortex download-model
```

<div dir="rtl">

### ‏الربط مع Claude Code

</div>

```bash
claude mcp add neural-cortex -- neural-cortex-mcp
```

<div dir="rtl">

### ‏فحص البيئة والتجربة عبر سطر الأوامر (`CLI`)

</div>

```bash
neural-cortex doctor
neural-cortex remember "تفعيل ذاكرة WAL في SQLite لتحسين التزامن" --project storage-engine --category decision
neural-cortex recall "تحسين تزامن قاعدة البيانات"
neural-cortex export-3d --output cortex_3d.html --open
```

<div dir="rtl">

---

## ‏أدوات وموارد الـ `MCP`

- ‏**الأدوات (`6` Tools):** `neural_recall`، `neural_remember`، `neural_connect`، `neural_forget`، `neural_index_path`، `neural_status`.
- ‏**الموارد (`2` Resources):** `neural://status`، و`neural://graph`.

‏للتفاصيل المعمارية الكاملة ومعادلات التقييم والـ Benchmarks، راجع:
- ‏[README.md (English)](README.md)
- ‏[docs/architecture.md](docs/architecture.md)
- ‏[CONTRIBUTING.md](CONTRIBUTING.md)

‏مرخص بموجب رخصة [MIT](LICENSE).

</div>
