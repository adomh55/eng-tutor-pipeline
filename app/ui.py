import json
import requests
import streamlit as st

st.set_page_config(page_title="المساعد الهندسي", page_icon="📐", layout="wide")

API_URL = st.sidebar.text_input("رابط الخادم (API URL)", "http://127.0.0.1:8000")

# فحص حالة الخادم
try:
    h = requests.get(f"{API_URL}/health", timeout=2).json()
    st.sidebar.success(f"متصل ✅ | RAG: {'مفعّل' if h.get('rag_enabled') else 'غير مفعّل'}")
except Exception:
    st.sidebar.error("غير متصل بالخادم ❌\nشغّل uvicorn أولاً.")

st.title("📐 المساعد الذكي لطلاب الهندسة")

tab_ask, tab_verify, tab_search = st.tabs(["اسأل المساعد", "التحقق الرياضي (SymPy)", "البحث في المراجع"])

# --- تبويب 1: سؤال الطالب ---
with tab_ask:
    question = st.text_area("اكتب سؤالك الهندسي:", placeholder="مثال: اشتق مشتقة x^3 بالنسبة إلى x، أو: احسب قيمة الجهد...")
    col1, col2 = st.columns(2)
    with col1:
        params_raw = st.text_area("المعطيات (JSON - اختياري)", value="{}")
    with col2:
        math_raw = st.text_area(
            "حمولة التحقق الرياضي (JSON - اختياري)",
            value="",
            placeholder='{"derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"}}',
        )

    if st.button("إرسال السؤال", type="primary"):
        if not question.strip():
            st.warning("اكتب السؤال أولاً.")
        else:
            try:
                provided_params = json.loads(params_raw) if params_raw.strip() else {}
                math_payload = json.loads(math_raw) if math_raw.strip() else None
                res = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "provided_params": provided_params,
                        "math_check_payload": math_payload,
                    },
                    timeout=30,
                )
                data = res.json()
                if res.status_code != 200:
                    st.error(data.get("detail", "حدث خطأ"))
                else:
                    if data.get("missing_inputs"):
                        st.warning(f"معطيات ناقصة: {', '.join(data['missing_inputs'])}")
                    st.markdown("### الإجابة")
                    st.write(data.get("answer", ""))
                    if data.get("verification"):
                        with st.expander("تفاصيل التحقق الرياضي"):
                            st.json(data["verification"])
                    if data.get("citations"):
                        with st.expander("المراجع المسترجعة"):
                            st.json(data["citations"])
            except json.JSONDecodeError:
                st.error("تأكد من صحة صيغة JSON في المعطيات أو حمولة التحقق.")
            except Exception as exc:
                st.error(f"تعذر الاتصال بالخادم: {exc}")

# --- تبويب 2: التحقق الرياضي المباشر ---
with tab_verify:
    check_type = st.selectbox("نوع التحقق", ["مشتقة (derivative)", "تكامل (integral)", "وحدات SI (units)", "تطابق رمزي/عددي (identity)"])
    if check_type.startswith("مشتقة"):
        expr = st.text_input("الدالة", "x**3")
        var = st.text_input("المتغير", "x")
        expected = st.text_input("المشتقة المتوقعة", "3*x**2")
        payload = {"derivative": {"expr": expr, "var": var, "expected": expected}}
    elif check_type.startswith("تكامل"):
        integrand = st.text_input("المُكامل (integrand)", "cos(x)")
        var = st.text_input("المتغير", "x")
        expected = st.text_input("التكامل المتوقع", "sin(x)")
        payload = {"integral": {"integrand": integrand, "var": var, "expected": expected}}
    elif check_type.startswith("وحدات"):
        lhs_u = st.text_input("وحدة الطرف الأيسر", "V")
        rhs_u = st.text_input("وحدة الطرف الأيمن", "V")
        payload = {"units": {"lhs_unit": lhs_u, "rhs_unit": rhs_u}}
    else:
        lhs = st.text_input("الطرف الأيسر", "(x + 1)**2")
        rhs = st.text_input("الطرف الأيمن", "x**2 + 2*x + 1")
        payload = {"identity": {"lhs": lhs, "rhs": rhs}}

    if st.button("تحقق الآن"):
        try:
            res = requests.post(f"{API_URL}/verify", json={"payload": payload}, timeout=15)
            data = res.json()
            if data.get("ok"):
                st.success("التحقق ناجح ✅")
            else:
                st.error("التحقق فاشل ❌")
            st.json(data)
        except Exception as exc:
            st.error(f"خطأ في الاتصال: {exc}")

# --- تبويب 3: البحث في المراجع ---
with tab_search:
    query = st.text_input("كلمة البحث", "تحويل لابلاس")
    top_k = st.slider("عدد النتائج", 1, 10, 4)
    if st.button("بحث"):
        try:
            res = requests.post(f"{API_URL}/retrieve", json={"query": query, "top_k": top_k}, timeout=20)
            data = res.json()
            if res.status_code != 200:
                st.warning(data.get("detail", "الاسترجاع غير متاح"))
            else:
                for item in data.get("results", []):
                    st.markdown(f"**{item.get('source_file')}** — صفحة {item.get('page')} (score: `{item.get('score', 0):.3f}`)")
                    st.info(item.get("text", ""))
        except Exception as exc:
            st.error(f"خطأ في الاتصال: {exc}")