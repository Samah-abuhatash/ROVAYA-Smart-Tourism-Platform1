import os
import json
import random
import hashlib
import threading
import urllib.request
import urllib.parse
import pandas as pd
import google.generativeai as genai
from flask import Flask, request, jsonify
from flask_cors import CORS

# ═══════════════════════════════════════════════════════════
# 1. إعداد التطبيق
# ═══════════════════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

if API_KEY:
    genai.configure(api_key=API_KEY)
else:
    print("⚠️ تحذير: متغير البيئة GEMINI_API_KEY غير مضبوط.")


# ═══════════════════════════════════════════════════════════
# 2. قراءة ملف CSV (يُستخدم كمرجع وأمثلة فقط، وليس كقيد)
# ═══════════════════════════════════════════════════════════
CSV_PATH = os.environ.get("TOURISM_CSV_PATH", "palestine_tourism_data.csv")

try:
    df = pd.read_csv(CSV_PATH)
    print(f"✅ تم تحميل {len(df)} مكان سياحي من CSV: {CSV_PATH}")
except Exception as e:
    print(f"❌ خطأ في قراءة CSV ({CSV_PATH}): {e}")
    df = pd.DataFrame()

REQUIRED_COLUMNS = [
    "id", "name_ar", "name_en", "city", "region",
    "categories", "description_ar", "avg_cost_usd", "visit_duration_min",
]

if not df.empty:
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        print(f"❌ أعمدة مفقودة في CSV: {', '.join(missing_columns)}")


def safe_value(row, column, default="غير متوفر"):
    try:
        value = row.get(column, default)
        if pd.isna(value):
            return default
        return value
    except Exception:
        return default


# فهارس سريعة لأماكن الملف (لمعرفة هل المكان الذي اقترحه Gemini من الملف أم من خارجه)
DATASET_BY_ID = {}
DATASET_BY_NAME = {}

if not df.empty:
    for _, _row in df.iterrows():
        _pid = str(safe_value(_row, "id", "")).strip()
        if _pid:
            DATASET_BY_ID[_pid] = _row
        for _col in ("name_ar", "name_en"):
            _n = str(safe_value(_row, _col, "")).strip().casefold()
            if _n and _n != "غير متوفر":
                DATASET_BY_NAME[_n] = _pid


def normalize_list(value, split_commas=False):
    """تحويل المدخل إلى قائمة نصية نظيفة، مع دعم المدن المرسلة كسلسلة مفصولة بفواصل."""
    if value is None:
        return []

    if isinstance(value, str):
        values = value.split(",") if split_commas else [value]
    elif isinstance(value, list):
        values = []
        for item in value:
            if isinstance(item, str) and split_commas:
                values.extend(item.split(","))
            else:
                values.append(item)
    else:
        values = [value]

    result = []
    for item in values:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return result


def prepare_places_for_ai(cities=None, max_places=60):
    """
    تجهيز أماكن الملف كأمثلة مرجعية للنموذج (للتعلم منها فقط).
    يتم خلط الترتيب في كل مرة حتى لا يتأثر النموذج بترتيب ثابت.
    """
    if df.empty:
        return "لا توجد أمثلة مرجعية."

    selected_cities = normalize_list(cities, split_commas=True)
    filtered_df = df

    if selected_cities and "city" in df.columns:
        city_values = df["city"].fillna("").astype(str).str.strip()
        mask = city_values.str.casefold().isin(
            [city.casefold() for city in selected_cities]
        )
        if mask.any():
            filtered_df = df[mask]

    rows = list(filtered_df.iterrows())
    random.shuffle(rows)
    rows = rows[:max_places]

    places = []
    for _, row in rows:
        places.append(
            f"[id={safe_value(row, 'id')}] "
            f"{safe_value(row, 'name_ar')} ({safe_value(row, 'name_en')}) في "
            f"{safe_value(row, 'city')} ({safe_value(row, 'region')}). "
            f"التصنيف: {safe_value(row, 'categories')}. "
            f"الوصف: {safe_value(row, 'description_ar')}. "
            f"التكلفة: {safe_value(row, 'avg_cost_usd', 0)}$. "
            f"المدة: {safe_value(row, 'visit_duration_min', 60)} دقيقة."
        )

    return "\n".join(places)


# ═══════════════════════════════════════════════════════════
# 3. ذاكرة الخطط السابقة
# ═══════════════════════════════════════════════════════════
# ملاحظة: تُمسح عند إعادة تشغيل السيرفر ولا تُشارك بين عدة workers.
# لذلك يُفضّل أن يرسل التطبيق previous_plan في كل مرة يضغط فيها المستخدم "خطة أخرى".
PLAN_HISTORY = {}
PLAN_HISTORY_LOCK = threading.Lock()
MAX_HISTORY_PER_INPUT = 5
SIMILARITY_THRESHOLD = 0.5   # إذا تشابهت أسماء الأماكن بنسبة >= 50% تُعتبر الخطة مكررة
MAX_ATTEMPTS = 4


def build_user_request_from_options(options):
    cities = normalize_list(options.get("cities", []), split_commas=True)
    interests = normalize_list(options.get("interests", []))

    days = options.get("number_of_days", 1)
    people = options.get("number_of_people", 1)
    budget = options.get("budget", 100)
    start_date = options.get("start_date", "2026-10-15")
    activity_level = options.get("activity_level", "moderate")

    cities_text = "، ".join(cities) if cities else "حسب الأماكن المتاحة"
    interests_text = "، ".join(interests) if interests else "متنوعة"

    return (
        f"أريد رحلة لمدة {days} يوم في المدن التالية: {cities_text}. "
        f"عدد الأشخاص: {people}. "
        f"الميزانية الإجمالية لجميع الأشخاص: {budget} دولار. "
        f"الاهتمامات: {interests_text}. "
        f"مستوى النشاط: {activity_level}. "
        f"تاريخ البدء: {start_date}."
    )


def get_options_key(options):
    """مفتاح ثابت لتمييز الطلبات ذات المدخلات نفسها."""
    normalized = {
        "cities": normalize_list(options.get("cities", []), split_commas=True),
        "number_of_days": options.get("number_of_days", 1),
        "number_of_people": options.get("number_of_people", 1),
        "budget": options.get("budget", 100),
        "interests": normalize_list(options.get("interests", [])),
        "start_date": options.get("start_date", "2026-10-15"),
        "activity_level": options.get("activity_level", "moderate"),
    }
    raw = json.dumps(normalized, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def plan_place_names(plan):
    """مجموعة أسماء الأماكن في الخطة (بعد التطبيع) للمقارنة بين الخطط."""
    names = set()
    if not isinstance(plan, dict):
        return names

    days = plan.get("days", [])
    for day in days if isinstance(days, list) else []:
        if not isinstance(day, dict):
            continue
        activities = day.get("activities", [])
        for act in activities if isinstance(activities, list) else []:
            if isinstance(act, dict):
                name = str(act.get("place_name", "")).strip().casefold()
                if name:
                    names.add(name)
    return names


def get_plan_signature(plan):
    """بصمة الخطة اعتمادًا على أسماء الأماكن وترتيب الأيام."""
    if not isinstance(plan, dict):
        return ""

    signature = []
    days = plan.get("days", [])
    for day in days if isinstance(days, list) else []:
        if not isinstance(day, dict):
            continue
        activities = day.get("activities", [])
        names = []
        for act in activities if isinstance(activities, list) else []:
            if isinstance(act, dict):
                names.append(str(act.get("place_name", "")).strip().casefold())
        signature.append((str(day.get("city", "")), tuple(names)))

    return json.dumps(signature, ensure_ascii=False)


def similarity(a, b):
    """نسبة التشابه (Jaccard) بين مجموعتين من الأسماء."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_repeated(plan, previous_plans):
    names = plan_place_names(plan)
    for prev in previous_plans:
        if similarity(names, plan_place_names(prev)) >= SIMILARITY_THRESHOLD:
            return True
    return False


def remember_plan(options_key, plan):
    """حفظ آخر الخطط لهذا الطلب لتجنب إعادتها في المحاولات التالية."""
    with PLAN_HISTORY_LOCK:
        history = PLAN_HISTORY.setdefault(options_key, [])
        signature = get_plan_signature(plan)

        if signature and all(get_plan_signature(item) != signature for item in history):
            history.append(plan)

        if len(history) > MAX_HISTORY_PER_INPUT:
            del history[:-MAX_HISTORY_PER_INPUT]


def get_previous_plans(options_key, previous_plan=None):
    """جمع الخطط السابقة من ذاكرة الخادم ومن الخطة التي يرسلها التطبيق."""
    with PLAN_HISTORY_LOCK:
        history = list(PLAN_HISTORY.get(options_key, []))

    if isinstance(previous_plan, dict):
        previous_signature = get_plan_signature(previous_plan)
        if previous_signature and all(
            get_plan_signature(item) != previous_signature for item in history
        ):
            history.append(previous_plan)

    return history[-MAX_HISTORY_PER_INPUT:]


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# حدود فلسطين التقريبية (لفلترة الإحداثيات الخاطئة التي قد يولّدها النموذج)
PALESTINE_LAT = (29.4, 33.4)
PALESTINE_LNG = (34.2, 35.95)


def to_coord(lat, lng):
    """إحداثيات صالحة داخل فلسطين أو (None, None)."""
    try:
        la, lo = float(lat), float(lng)
    except (TypeError, ValueError):
        return None, None
    if PALESTINE_LAT[0] <= la <= PALESTINE_LAT[1] and PALESTINE_LNG[0] <= lo <= PALESTINE_LNG[1]:
        return la, lo
    return None, None


def normalize_plan(plan, people):
    """
    تنظيف الخطة بعد عودتها من Gemini:
    - تحديد هل كل مكان من الملف أم من خارجه (is_from_dataset) وضبط place_id
    - ضمان وجود الحقول الإنجليزية (_en)
    - تنظيف الإحداثيات (وأخذها من الملف إن وُجدت أعمدة latitude/longitude)
    - إعادة حساب daily_cost و total_estimated_cost بالكود
    """
    people = max(int(to_float(people, 1)), 1)
    total = 0.0

    for key in ("trip_title", "summary"):
        plan.setdefault(key, "")
        plan.setdefault(f"{key}_en", "")

    for day in plan.get("days", []):
        if not isinstance(day, dict):
            continue

        day.setdefault("city_en", "")
        day.setdefault("theme_en", "")

        activities = day.get("activities", [])
        if not isinstance(activities, list):
            activities = []
            day["activities"] = activities

        day_cost = 0.0
        for act in activities:
            if not isinstance(act, dict):
                continue

            for key in ("place_name_en", "description_en", "tips_en"):
                act.setdefault(key, "")

            pid = str(act.get("place_id") or "").strip()
            name_key = str(act.get("place_name", "")).strip().casefold()

            matched_row = None
            if pid and pid in DATASET_BY_ID:
                matched_row = DATASET_BY_ID[pid]
            elif name_key in DATASET_BY_NAME:
                matched_row = DATASET_BY_ID[DATASET_BY_NAME[name_key]]

            if matched_row is not None:
                act["is_from_dataset"] = True
                act["place_id"] = matched_row.get("id")
                if not act.get("place_name_en"):
                    act["place_name_en"] = str(safe_value(matched_row, "name_en", ""))
                la, lo = to_coord(matched_row.get("latitude"), matched_row.get("longitude"))
            else:
                act["is_from_dataset"] = False
                act["place_id"] = None
                la, lo = None, None

            if la is None:
                la, lo = to_coord(act.get("latitude"), act.get("longitude"))
            act["latitude"], act["longitude"] = la, lo

            # تحويل أنواع numpy إلى أنواع Python العادية ليقبلها jsonify
            if act["place_id"] is not None:
                try:
                    act["place_id"] = int(act["place_id"])
                except (TypeError, ValueError):
                    act["place_id"] = str(act["place_id"])

            cost_pp = to_float(act.get("cost_per_person"), 0.0)
            act["cost_per_person"] = cost_pp
            day_cost += cost_pp * people

        day["daily_cost"] = round(day_cost, 2)
        total += day_cost

    plan["total_estimated_cost"] = round(total, 2)
    return plan


# ═══════════════════════════════════════════════════════════
# 4. توليد الرحلة
# ═══════════════════════════════════════════════════════════
THEME_ANGLES = [
    "ركّز على التجارب المحلية الأصيلة: الأسواق القديمة، الحرف اليدوية، الأكل الشعبي.",
    "ركّز على المعالم التاريخية والدينية والمتاحف، مع استراحات قصيرة في أماكن محلية.",
    "ركّز على الطبيعة والمناظر والأماكن المفتوحة، مع لمسة ثقافية.",
    "ركّز على الأماكن الأقل شهرة والجواهر المخفية التي لا يعرفها معظم الزوار.",
    "ركّز على مزيج متوازن بين المعالم المشهورة والتجارب المحلية والمطاعم الشعبية.",
]


def generate_trip_plan(user_request, options, previous_plans=None):
    if not API_KEY:
        return {"error": "مفتاح Gemini غير مضبوط."}

    selected_cities = normalize_list(options.get("cities", []), split_commas=True)
    reference_places = prepare_places_for_ai(selected_cities)

    days = options.get("number_of_days", 1)
    people = options.get("number_of_people", 1)
    budget = options.get("budget", 100)
    start_date = options.get("start_date", "2026-10-15")
    activity_level = options.get("activity_level", "moderate")
    interests = normalize_list(options.get("interests", []))

    previous_plans = list(previous_plans or [])
    budget_value = to_float(budget, 0.0)

    # أسماء الأماكن التي ظهرت في الخطط السابقة (أخف وأوضح من إرسال JSON كامل)
    avoid_names = []
    for plan_item in previous_plans:
        for name in sorted(plan_place_names(plan_item)):
            if name not in avoid_names:
                avoid_names.append(name)

    variation_id = random.randint(100000, 999999999)
    angle = random.choice(THEME_ANGLES)

    avoid_text = (
        "\n".join(f"- {n}" for n in avoid_names)
        if avoid_names else "لا توجد أماكن سابقة."
    )

    prompt = f"""
أنت خبير سياحي فلسطيني محترف، تعرف المدن الفلسطينية معرفة عميقة، ومتخصص في بناء برامج رحلات واقعية.

بيانات المستخدم (يجب الالتزام بها حرفيًا):
{user_request}

المدن المطلوبة تحديدًا: {json.dumps(selected_cities, ensure_ascii=False)}
عدد الأيام: {days}
عدد الأشخاص: {people}
الميزانية الإجمالية لجميع الأشخاص: {budget} دولار
الاهتمامات: {json.dumps(interests, ensure_ascii=False)}
مستوى النشاط: {activity_level}
تاريخ البداية: {start_date}

معرّف تنويع هذه المحاولة: {variation_id}
زاوية هذه المحاولة: {angle}

═══ أمثلة مرجعية من قاعدة بياناتنا ═══
هذه القائمة للتعلّم منها فقط: لتفهم نوع الأماكن، وأسلوب الوصف، ومستوى التكاليف،
ومدد الزيارة المعتادة. هي ليست قائمة محصورة، ولا يجب أن تلتزم بها.
{reference_places}

═══ أماكن ظهرت في خطط سابقة (تجنّبها قدر الإمكان) ═══
{avoid_text}

مهمتك الأساسية:
ابحث في معرفتك عن أماكن سياحية وثقافية وطعام وتجارب حقيقية وموجودة فعلًا في المدن المطلوبة،
واختر منها خارج قائمة الأمثلة أعلاه. يجب أن يكون نصف الأنشطة على الأقل (أو أكثر) من أماكن
غير موجودة في الأمثلة المرجعية. يمكنك دمج مكان أو اثنين من الأمثلة إذا كانا مناسبين جدًا.

قواعد إلزامية:
1. كل مكان تقترحه يجب أن يكون حقيقيًا ومعروفًا وموجودًا فعلًا داخل المدينة المحددة.
   إذا لم تكن متأكدًا بنسبة عالية من وجود مكان أو موقعه، لا تقترحه أبدًا. لا تخترع أسماء.
2. استخدم اسم المكان الرسمي أو الشائع بالعربية في place_name، والاسم الإنجليزي المعروف في place_name_en.
3. التزم بالمدن التي اختارها المستخدم فقط، ولا تضف مدينة أخرى.
4. وزّع الأيام على المدن بشكل منطقي، وحاول تمثيل كل المدن المختارة إذا سمح عدد الأيام.
5. أنشئ خطة مختلفة تمامًا عن الخطط السابقة؛ لا تستخدم الأماكن المذكورة في قائمة التجنّب إلا عند الضرورة القصوى.
6. لا تكرر المكان نفسه داخل الرحلة.
7. التزم باهتمامات المستخدم ولا تضف أنشطة لا تناسبها (المطاعم والاستراحات مقبولة كأنشطة داعمة).
8. احترم مستوى النشاط: low أو moderate أو high، ونظّم عدد الزيارات ومددها وفقًا له.
9. ابدأ كل يوم الساعة 09:00 صباحًا، واجعل الأوقات متتابعة ومنطقية مع وقت تنقل بين الأماكن.
10. التزم بالميزانية الإجمالية لجميع الأشخاص، وليس للشخص الواحد.
11. cost_per_person هي تكلفة النشاط للشخص الواحد بالدولار (تقدير واقعي: رسوم دخول أو وجبة أو مواصلات).
12. لا تخلط قطاع غزة والضفة الغربية والداخل الفلسطيني في اليوم نفسه.
13. للأماكن الموجودة في الأمثلة المرجعية ضع place_id الخاص بها. أما الأماكن من خارجها فضع place_id = null.
14. اكتب كل النصوص بلغتين: الحقل العربي بالحروف العربية فقط (دون أي حروف عبرية أو لاتينية)،
    ونفس الحقل بنسخة إنجليزية بلاحقة _en
    (trip_title_en, summary_en, city_en, theme_en, place_name_en, description_en, tips_en).
15. latitude و longitude إحداثيات عشرية تقريبية للمكان داخل فلسطين، وإذا لم تكن متأكدًا ضعهما null.
16. أعد JSON صالحًا فقط، دون Markdown أو شرح خارجي.

هيكل JSON المطلوب:
{{
  "trip_title": "عنوان الرحلة",
  "trip_title_en": "Trip title",
  "summary": "ملخص الرحلة",
  "summary_en": "Trip summary",
  "total_estimated_cost": 0,
  "days": [
    {{
      "day_number": 1,
      "date": "{start_date}",
      "city": "المدينة",
      "city_en": "City",
      "theme": "موضوع اليوم",
      "theme_en": "Day theme",
      "activities": [
        {{
          "time": "09:00",
          "end_time": "11:00",
          "place_id": null,
          "place_name": "الاسم بالعربية",
          "place_name_en": "English name",
          "latitude": null,
          "longitude": null,
          "activity_type": "visit",
          "description": "وصف النشاط",
          "description_en": "Activity description",
          "cost_per_person": 5,
          "tips": "نصيحة للزائر",
          "tips_en": "Tip for the visitor"
        }}
      ],
      "daily_cost": 0
    }}
  ]
}}
"""

    try:
        model = genai.GenerativeModel(
            GEMINI_MODEL,
            generation_config={
                "response_mime_type": "application/json",
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": 8192,
            },
        )

        fallback_plan = None     # خطة غير مكررة لكنها تتجاوز الميزانية
        feedback = ""

        for attempt in range(1, MAX_ATTEMPTS + 1):
            attempt_prompt = prompt + feedback

            response = model.generate_content(attempt_prompt)
            if not getattr(response, "text", None):
                continue

            try:
                plan = json.loads(response.text)
            except json.JSONDecodeError:
                continue

            if not isinstance(plan, dict) or not isinstance(plan.get("days"), list):
                continue

            plan = normalize_plan(plan, people)

            problems = []

            repeated = is_repeated(plan, previous_plans)
            if repeated:
                problems.append(
                    "الخطة تشبه خطة سابقة. اختر أماكن مختلفة تمامًا من المدن نفسها."
                )

            over_budget = budget_value > 0 and plan["total_estimated_cost"] > budget_value
            if over_budget:
                problems.append(
                    f"التكلفة الإجمالية ({plan['total_estimated_cost']}$) تتجاوز "
                    f"الميزانية ({budget_value}$). اختر أنشطة أرخص أو أقل."
                )

            if not problems:
                return plan

            if not repeated:
                fallback_plan = plan

            # أضف الأماكن المرفوضة لقائمة التجنّب في المحاولة التالية
            if repeated:
                previous_plans.append(plan)

            feedback = (
                f"\n\nإعادة المحاولة رقم {attempt + 1}. مشاكل المحاولة السابقة:\n- "
                + "\n- ".join(problems)
                + "\nأماكن المحاولة السابقة (لا تكررها):\n"
                + "\n".join(f"- {n}" for n in sorted(plan_place_names(plan)))
            )

        if fallback_plan:
            fallback_plan["warning"] = (
                "قد تتجاوز التكلفة التقديرية الميزانية المحددة قليلًا."
            )
            return fallback_plan

        return {
            "error": "تعذر إنشاء خطة مختلفة بعد عدة محاولات. حاول مرة أخرى."
        }

    except Exception as e:
        print(f"❌ خطأ في توليد خطة الرحلة: {e}")
        return {"error": str(e)}


# ═══════════════════════════════════════════════════════════
# 5. جلب صور ديناميكية حقيقية لكل مكان
# ═══════════════════════════════════════════════════════════
def search_wikipedia_page(query, headers):
    """البحث في Wikipedia وإرجاع عنوان الصفحة الأفضل مطابقة."""
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 5,
                "srprop": "snippet|wordcount",
                "format": "json",
            })
        )

        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        results = data.get("query", {}).get("search", [])
        if results:
            return results[0].get("title")
        return None
    except Exception as e:
        print(f"⚠️ خطأ في البحث عن '{query}': {e}")
        return None


def get_images_from_wikipedia_page(page_title, headers, max_images=10):
    """جلب الصور من صفحة Wikipedia المحددة."""
    images = []
    try:
        parse_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "parse",
                "page": page_title,
                "prop": "images",
                "format": "json",
            })
        )

        req = urllib.request.Request(parse_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        image_titles = data.get("parse", {}).get("images", [])

        skip_patterns = [
            "icon", "logo", "flag", "coat_of_arms", "symbol",
            "common", "wikidata", "wikimedia", "disambig",
            "question_book", "ambox", "edit-clear", "portal",
            "commons", "wiki", "ocr", "svg",
        ]

        for img_title in image_titles:
            if len(images) >= max_images:
                break

            title_lower = img_title.lower()
            if any(pattern in title_lower for pattern in skip_patterns):
                continue

            try:
                img_info_url = (
                    "https://commons.wikimedia.org/w/api.php?"
                    + urllib.parse.urlencode({
                        "action": "query",
                        "titles": f"File:{img_title}",
                        "prop": "imageinfo",
                        "iiprop": "url|mime",
                        "iiurlwidth": 800,
                        "format": "json",
                    })
                )

                req2 = urllib.request.Request(img_info_url, headers=headers)
                with urllib.request.urlopen(req2, timeout=8) as response2:
                    img_data = json.loads(response2.read().decode("utf-8"))

                pages = img_data.get("query", {}).get("pages", {})
                for page in pages.values():
                    imageinfo = page.get("imageinfo", [])
                    if imageinfo:
                        mime = imageinfo[0].get("mime", "")
                        if mime in ("image/svg+xml", "application/pdf"):
                            continue

                        img_url = imageinfo[0].get("thumburl") or imageinfo[0].get("url")
                        if img_url and img_url.startswith("https://") and img_url not in images:
                            images.append(img_url)
                            print(f"  📸 {img_title}")
            except Exception:
                continue

    except Exception as e:
        print(f"⚠️ خطأ في جلب صور صفحة '{page_title}': {e}")

    return images


def get_place_images(place_name_en, city_name="", region_name=""):
    """جلب صور ديناميكية حقيقية لأي مكان باستخدام Wikipedia و Wikimedia Commons."""
    if not place_name_en:
        return []

    place_name_en = str(place_name_en).strip()
    city_name = str(city_name or "").strip()
    region_name = str(region_name or "").strip()

    all_images = []
    headers = {"User-Agent": "ROVAYA-Tourism-App/1.0 (tourism application)"}

    search_queries = []
    if city_name:
        search_queries.append(f"{place_name_en} {city_name} Palestine")
        search_queries.append(f"{place_name_en}, {city_name}")
    search_queries.append(f"{place_name_en} Palestine")
    search_queries.append(place_name_en)
    if region_name:
        search_queries.append(f"{place_name_en} {region_name}")

    print(f"🔍 البحث عن صور لـ: {place_name_en} (المدينة: {city_name})")

    best_page_title = None
    for query in search_queries:
        print(f"  🔎 بحث: '{query}'")
        page_title = search_wikipedia_page(query, headers)
        if page_title:
            print(f"  ✅ وجد صفحة: {page_title}")
            best_page_title = page_title
            break

    if best_page_title:
        try:
            summary_url = (
                "https://en.wikipedia.org/api/rest_v1/page/summary/"
                + urllib.parse.quote(best_page_title)
            )
            req = urllib.request.Request(summary_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                summary_data = json.loads(response.read().decode("utf-8"))

            thumbnail = summary_data.get("thumbnail")
            if thumbnail and thumbnail.get("source"):
                main_img = thumbnail["source"]
                if main_img.startswith("http://"):
                    main_img = main_img.replace("http://", "https://", 1)
                all_images.append(main_img)
                print(f"  🖼️ الصورة الرئيسية: {main_img}")
        except Exception as e:
            print(f"  ⚠️ تعذر جلب الصورة الرئيسية: {e}")

        page_images = get_images_from_wikipedia_page(best_page_title, headers, max_images=10)
        for img in page_images:
            if img not in all_images:
                all_images.append(img)

    if len(all_images) < 5:
        print(f"  🔄 نحتاج مزيد من الصور ({len(all_images)} فقط)، نبحث في Commons...")

        commons_queries = [
            f'"{place_name_en}" "{city_name}"' if city_name else f'"{place_name_en}"',
            f'"{place_name_en}" Palestine',
        ]

        for query in commons_queries:
            if len(all_images) >= 5:
                break

            try:
                search_url = (
                    "https://commons.wikimedia.org/w/api.php?"
                    + urllib.parse.urlencode({
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srnamespace": 6,
                        "srlimit": 10,
                        "format": "json",
                    })
                )

                req = urllib.request.Request(search_url, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as response:
                    data = json.loads(response.read().decode("utf-8"))

                results = data.get("query", {}).get("search", [])

                for result in results:
                    if len(all_images) >= 5:
                        break

                    title = result.get("title", "")
                    if title.lower().endswith(".svg"):
                        continue

                    img_info_url = (
                        "https://commons.wikimedia.org/w/api.php?"
                        + urllib.parse.urlencode({
                            "action": "query",
                            "titles": title,
                            "prop": "imageinfo",
                            "iiprop": "url|mime",
                            "iiurlwidth": 800,
                            "format": "json",
                        })
                    )

                    req2 = urllib.request.Request(img_info_url, headers=headers)
                    with urllib.request.urlopen(req2, timeout=8) as response2:
                        img_data = json.loads(response2.read().decode("utf-8"))

                    pages = img_data.get("query", {}).get("pages", {})
                    for page in pages.values():
                        imageinfo = page.get("imageinfo", [])
                        if imageinfo:
                            mime = imageinfo[0].get("mime", "")
                            if mime in ("image/svg+xml", "application/pdf"):
                                continue
                            img_url = imageinfo[0].get("url")
                            if img_url and img_url.startswith("https://") and img_url not in all_images:
                                all_images.append(img_url)
                                print(f"  📸 من Commons: {title}")
            except Exception as e:
                print(f"  ⚠️ خطأ في Commons: {e}")

    if len(all_images) < 5:
        print(f"  ⚠️ تم العثور على {len(all_images)} صور فقط")

    return all_images[:10]


# ═══════════════════════════════════════════════════════════
# 6. مسارات API
# ═══════════════════════════════════════════════════════════
@app.route("/api/generate-trip", methods=["POST"])
def api_generate_trip():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"success": False, "message": "يجب إرسال JSON."}), 400

    if "cities" not in data or "number_of_days" not in data:
        return jsonify({"success": False, "message": "بيانات غير مكتملة."}), 400

    if not API_KEY:
        return jsonify({"success": False, "message": "مفتاح Gemini غير مضبوط."}), 500

    user_request = build_user_request_from_options(data)
    options_key = get_options_key(data)

    # previous_plan اختياري: يفضّل أن يرسله التطبيق عند الضغط على "خطة أخرى".
    previous_plan = data.get("previous_plan")
    previous_plans = get_previous_plans(options_key, previous_plan=previous_plan)

    plan = generate_trip_plan(
        user_request=user_request,
        options=data,
        previous_plans=previous_plans,
    )

    if "error" in plan:
        return jsonify({"success": False, "message": plan["error"]}), 500

    remember_plan(options_key, plan)

    return jsonify({"success": True, "plan": plan}), 200


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "places_loaded": int(len(df)),
        "gemini_api_key_configured": bool(API_KEY),
        "model": GEMINI_MODEL,
    }), 200


@app.route("/api/modify-trip", methods=["POST"])
def api_modify_trip():
    """تعديل خطة رحلة موجودة بناءً على طلب المستخدم."""
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"success": False, "message": "يجب إرسال JSON."}), 400

    if "current_plan" not in data or "modification_request" not in data:
        return jsonify({
            "success": False,
            "message": "الخطة الحالية وطلب التعديل مطلوبان."
        }), 400

    current_plan = data["current_plan"]
    modification_request = data["modification_request"]

    if not API_KEY:
        return jsonify({"success": False, "message": "مفتاح Gemini غير مضبوط."}), 500

    prompt = f"""
أنت خبير سياحي فلسطيني محترف.

لديك خطة رحلة حالية بصيغة JSON:
{json.dumps(current_plan, ensure_ascii=False, indent=2)}

المستخدم يطلب هذا التعديل:
"{modification_request}"

قواعد التعديل:
1. طبق التعديل المطلوب بدقة.
2. حافظ على هيكل JSON الأصلي (نفس الحقول والترتيب).
3. يمكنك إضافة أماكن حقيقية وموجودة فعلًا في نفس المدينة حتى لو لم تكن في الخطة. لا تخترع أماكن.
   الأماكن الجديدة تُوضع place_id = null مع place_name_en و is_from_dataset = false.
4. أعد حساب التكاليف والأوقات إذا لزم الأمر.
5. لا تغير الأجزاء التي لم يطلب المستخدم تعديلها.
6. أعد JSON صالحًا فقط، دون Markdown أو شرح.
7. حافظ على الحقول الثنائية اللغة: عند تعديل أي نص عربي عدّل نسخته الإنجليزية (_en) أيضًا،
   واحتفظ بـ latitude/longitude للأماكن الجديدة (إحداثيات تقريبية داخل فلسطين أو null).
   النص العربي بالحروف العربية فقط.

أعد الخطة المعدلة كاملة بصيغة JSON.
"""

    try:
        model = genai.GenerativeModel(
            GEMINI_MODEL,
            generation_config={
                "response_mime_type": "application/json",
                "temperature": 0.3,
                "max_output_tokens": 8192,
            },
        )
        response = model.generate_content(prompt)

        if not getattr(response, "text", None):
            return jsonify({"success": False, "message": "أعاد Gemini استجابة فارغة."}), 500

        modified_plan = json.loads(response.text)

        if isinstance(modified_plan, dict) and isinstance(modified_plan.get("days"), list):
            people = 1
            if isinstance(data.get("number_of_people"), (int, float, str)):
                people = data.get("number_of_people")
            modified_plan = normalize_plan(modified_plan, people)

        return jsonify({
            "success": True,
            "plan": modified_plan,
            "message": "تم تعديل الخطة بنجاح."
        }), 200

    except json.JSONDecodeError as e:
        print(f"❌ Gemini أعاد JSON غير صالح: {e}")
        return jsonify({"success": False, "message": "تعذر قراءة الاستجابة."}), 500
    except Exception as e:
        print(f"❌ خطأ في تعديل الخطة: {e}")
        return jsonify({"success": False, "message": str(e)}), 500


@app.route("/api/place-details", methods=["POST"])
def api_place_details():
    """
    إرجاع وصف تفصيلي (عربي + إنجليزي) للمكان مع صور حقيقية.
    يعمل مع أماكن الملف ومع الأماكن الخارجية التي اقترحها Gemini.
    حقول اختيارية يُفضّل إرسالها للأماكن الخارجية: city, place_name_en
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data.get("place_name"):
        return jsonify({"success": False, "message": "اسم المكان مطلوب."}), 400

    if not API_KEY:
        return jsonify({"success": False, "message": "مفتاح Gemini غير مضبوط."}), 500

    place_name = str(data["place_name"]).strip()
    search_name = place_name.casefold()

    place_info = None
    if not df.empty:
        for _, row in df.iterrows():
            name_ar = str(safe_value(row, "name_ar", "")).strip().casefold()
            name_en = str(safe_value(row, "name_en", "")).strip().casefold()
            if search_name and (
                search_name == name_ar
                or search_name == name_en
                or search_name in name_ar
                or search_name in name_en
            ):
                place_info = row
                break

    if place_info is not None:
        # مكان من الملف
        name_ar = str(safe_value(place_info, "name_ar"))
        name_en = str(safe_value(place_info, "name_en"))
        city = str(safe_value(place_info, "city"))
        region = str(safe_value(place_info, "region"))
        categories = str(safe_value(place_info, "categories"))
        base_description = str(safe_value(place_info, "description_ar"))
    else:
        # مكان خارجي (من اقتراح Gemini): نعتمد على ما أرسله التطبيق
        name_ar = place_name
        name_en = str(data.get("place_name_en") or place_name).strip()
        city = str(data.get("city") or "").strip()
        region = str(data.get("region") or "").strip()
        categories = "غير متوفر"
        base_description = str(data.get("description") or "غير متوفر")

    prompt = f"""
أنت مرشد سياحي فلسطيني خبير.
اكتب وصفًا تاريخيًا وثقافيًا غنيًا وممتعًا في ثلاث فقرات قصيرة عن المكان التالي، مرة بالعربية ومرة بالإنجليزية.

الاسم العربي: {name_ar}
الاسم الإنجليزي: {name_en}
المدينة: {city or "غير محددة"}
المنطقة: {region or "غير محددة"}
التصنيفات: {categories}
الوصف الأساسي: {base_description}

اكتب بأسلوب جذاب وسلس. لا تختلق حقائق؛ إذا لم تكن متأكدًا من معلومة فلا تذكرها.
اذكر معلومة مميزة، ثم نصيحة للزوار. النص العربي بالحروف العربية فقط.
أعد JSON صالحًا فقط بهذا الشكل:
{{"details_ar": "...", "details_en": "..."}}
"""

    try:
        model = genai.GenerativeModel(
            GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json", "temperature": 0.7},
        )
        response = model.generate_content(prompt)
        parsed = json.loads(getattr(response, "text", "") or "{}")
        details_ar = str(parsed.get("details_ar") or "").strip()
        details_en = str(parsed.get("details_en") or "").strip()
        if not details_ar and not details_en:
            raise ValueError("أعاد Gemini وصفًا فارغًا.")
    except Exception as e:
        print(f"❌ خطأ في توليد وصف المكان: {e}")
        return jsonify({"success": False, "message": f"تعذر توليد الوصف: {str(e)}"}), 500

    print(f"\n🖼️ جاري البحث عن صور لـ: {name_en} ({name_ar}) | {city} | {region}")
    images = get_place_images(name_en, city, region)
    print(f"✅ إجمالي الصور: {len(images)}\n")

    return jsonify({
        "success": True,
        "details": details_ar or details_en,   # للتوافق مع التطبيق القديم
        "details_ar": details_ar,
        "details_en": details_en,
        "images": images,
        "image_url": images[0] if images else "",
        "image_count": len(images),
        "place_name_ar": name_ar,
        "place_name_en": name_en,
        "city": city,
        "region": region,
        "is_from_dataset": place_info is not None,
    }), 200


# ═══════════════════════════════════════════════════════════
# 7. تشغيل التطبيق
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
