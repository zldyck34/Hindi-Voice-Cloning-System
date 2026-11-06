"""
Multi-template pools for organic Hindi sentence generation.
108 unique syntactic frames across 8 archetypes with varied conversational
tones, word orders, and speech acts.

Each archetype has 12 templates (disfluent has 8 per repair mode × 3 = 24).
Combined with entity randomization (230+ companies, 120 names, 50 cities,
10^7+ number permutations), this produces >10^15 unique surface sentences.
"""
from __future__ import annotations

# ─────────────────────────────────────────────────────────────
# 1. PNR / BOOKING / TRANSACTION  (Travel / Railway / IRCTC)
#    Keys: org, city, dest_city, name, pnr_num, amount, train_no, product
# ─────────────────────────────────────────────────────────────
PNR_BOOKING_TEMPLATES = [
    # 1 — Standard first-person complaint
    "मैंने {org} से {city} से {dest_city} के लिए {product} बुक किया था। "
    "हमारा पीएनआर नंबर {pnr_num} है और कुल किराया {amount} कटा है। "
    "कृपया पुष्टि करें कि {name} का टिकट कन्फर्म हुआ है या अभी प्रतीक्षा सूची में है।",

    # 2 — Urgent worried tone
    "भाई साहब, {name} की {city} से {dest_city} वाली ट्रेन का पीएनआर {pnr_num} चेक करके बताइए। "
    "{org} से बुकिंग की थी और {amount} कटे हैं खाते से। "
    "अभी तक कन्फर्मेशन नहीं आया है, कल ट्रेन निकलनी है।",

    # 3 — Third-person narrative
    "{name} ने {org} की वेबसाइट से {city} से {dest_city} का {product} बुक करवाया था। "
    "पीएनआर {pnr_num} बताया गया है और टिकट का किराया {amount} काटा गया। "
    "लेकिन अभी तक कोई मैसेज नहीं आया कि सीट कन्फर्म है या नहीं।",

    # 4 — Result-first (topicalized)
    "टिकट अभी तक कन्फर्म नहीं हुआ है {city} से {dest_city} वाला। "
    "{org} से बुकिंग की थी, पीएनआर {pnr_num} है। "
    "{name} के खाते से {amount} कट गए हैं लेकिन कोई अपडेट नहीं मिला।",

    # 5 — Polite self-introduction
    "नमस्ते, मैं {name} बोल रहा हूँ। {org} से {city} से {dest_city} की {product} के लिए "
    "पीएनआर {pnr_num} पर बुकिंग करवाई थी। {amount} का भुगतान हो चुका है, क्या मेरी सीट पक्की हो गई है?",

    # 6 — Frustrated follow-up
    "देखिए, तीसरी बार फोन कर रहा हूँ। {org} से {city} से {dest_city} का पीएनआर {pnr_num} है। "
    "{amount} कट चुके हैं {name} के खाते से, लेकिन न टिकट आया न कोई मैसेज। "
    "कब तक इंतज़ार करना पड़ेगा?",

    # 7 — Condition-then-action
    "अगर {org} से {city} से {dest_city} की बुकिंग कन्फर्म नहीं होती तो {name} को बस से जाना पड़ेगा। "
    "पीएनआर {pnr_num} है और {amount} पहले ही कट चुके हैं। "
    "कृपया आज शाम तक स्थिति बता दीजिए।",

    # 8 — Casual conversational
    "हाँ तो बात ये है कि {name} को {city} से {dest_city} जाना है। "
    "{org} से {product} बुक किया, पीएनआर नंबर {pnr_num} मिला और {amount} भी कट गए। "
    "अब पता नहीं चल रहा कि बर्थ मिलेगी या नहीं।",

    # 9 — Escalation / anger
    "{org} की सेवा से बहुत निराशा हुई है। {city} से {dest_city} का पीएनआर {pnr_num} है "
    "और {name} के खाते से {amount} काटे गए। "
    "न रिफंड मिल रहा है न टिकट, अब शिकायत दर्ज करवानी पड़ेगी।",

    # 10 — With train number emphasis
    "ट्रेन नंबर {train_no} में {city} से {dest_city} की यात्रा के लिए {org} से {product} कराया था। "
    "{name} का पीएनआर {pnr_num} है और भुगतान {amount} हो चुका है। "
    "बर्थ की स्थिति बताइए, यात्रा की तारीख नज़दीक आ रही है।",

    # 11 — Refund inquiry
    "मुझे जानकारी चाहिए {org} की बुकिंग के बारे में। {name} ने {city} से {dest_city} का {product} लिया था, "
    "पीएनआर {pnr_num} है। {amount} काटे जा चुके हैं, "
    "क्या रिफंड मिलेगा अगर अभी कैंसल करें?",

    # 12 — Timeline narrative
    "पिछले हफ्ते {name} ने {org} से {city} से {dest_city} की {product} बुक की थी। "
    "पीएनआर नंबर {pnr_num} आया था और {amount} तुरंत कट गए। "
    "लेकिन अभी तक कोई पुष्टि संदेश नहीं मिला है, कृपया स्थिति बताएं।",
]

# ─────────────────────────────────────────────────────────────
# 2. BANKING / OTP / TRANSFER  (Financial / UPI)
#    Keys: org, city, name, otp_num, account_num, amount, product
# ─────────────────────────────────────────────────────────────
BANKING_OTP_TEMPLATES = [
    # 1 — Standard transfer stuck
    "मैंने {org} {city} शाखा से {name} को {amount} भेजने का प्रयास किया था। "
    "मोबाइल पर ओटीपी {otp_num} आया, लेकिन खाता {account_num} पर लेनदेन अटक गया। "
    "कृपया यह राशि शीघ्र रीकंसाइल करके खाते में वापस जमा करें।",

    # 2 — Frustrated complaint
    "अरे भाई, {org} {city} ब्रांच से {name} को पैसे भेज रहा था। "
    "ओटीपी {otp_num} डाला, {amount} कटे खाता {account_num} से, लेकिन उधर पहुँचे ही नहीं। "
    "ये कैसी सेवा है, तुरंत ठीक करो।",

    # 3 — Third-person narrative
    "{name} ने {org} {city} शाखा में अपने खाता {account_num} से {amount} का ट्रांसफर किया था। "
    "ओटीपी {otp_num} सही डाला गया था लेकिन पैसे कटने के बावजूद प्राप्तकर्ता को राशि नहीं मिली। "
    "इसकी जाँच करवा दीजिए।",

    # 4 — Result-first
    "लेनदेन विफल हो गया है {org} {city} में। {name} ने खाता {account_num} से {amount} भेजे, "
    "ओटीपी {otp_num} भी सही डाला, फिर भी पैसे अटके हुए हैं। "
    "कब तक वापस आएँगे बताइए?",

    # 5 — Polite
    "नमस्कार, मैं {name} बोल रहा हूँ, मेरा खाता {org} {city} शाखा में है। "
    "मेरे खाता {account_num} से {amount} का भुगतान करते समय ओटीपी {otp_num} डालने के बाद "
    "स्क्रीन पर त्रुटि आ गई। कृपया स्थिति बताएं।",

    # 6 — Urgent
    "तुरंत मदद चाहिए। {org} {city} के खाता {account_num} से {name} को {amount} भेजे थे। "
    "ओटीपी {otp_num} भी वेरीफाई हो गया था मगर राशि न इधर है न उधर। "
    "ये बहुत ज़रूरी पैसे हैं, जल्दी कीजिए।",

    # 7 — Condition-result
    "अगर {org} {city} शाखा से {amount} का लेनदेन सफल नहीं होता तो {name} को बड़ी परेशानी होगी। "
    "खाता {account_num} से ओटीपी {otp_num} डालकर ट्रांसफर किया था लेकिन राशि लटकी हुई है। "
    "आज शाम तक ठीक कर दीजिए।",

    # 8 — Timeline narrative
    "कल दोपहर को {name} ने {org} {city} शाखा से {amount} ट्रांसफर किए थे। "
    "ओटीपी {otp_num} तुरंत आया और डाल भी दिया। खाता {account_num} से पैसे कटे "
    "लेकिन अभी तक सामने वाले के खाते में क्रेडिट नहीं हुआ।",

    # 9 — Escalation
    "{org} {city} की सेवा बेहद खराब है। {name} का खाता {account_num} से {amount} कटे, "
    "ओटीपी {otp_num} से वेरीफाई भी हुआ, फिर भी ट्रांसफर फेल दिखा रहा है। "
    "अब बैंकिंग लोकपाल में शिकायत करनी पड़ेगी।",

    # 10 — Casual conversational
    "हाँ तो सुनिए, {org} {city} वाले खाते से {name} को {amount} भेजने थे। "
    "ओटीपी {otp_num} आया, मैंने डाल दिया, खाता नंबर {account_num} से पैसे कट गए "
    "लेकिन ट्रांज़ैक्शन पेंडिंग बता रहा है।",

    # 11 — Formal written complaint
    "मैं {org} {city} शाखा के विरुद्ध शिकायत दर्ज करना चाहता हूँ। {name} के खाता {account_num} से "
    "{amount} की धनराशि स्थानांतरित करते समय ओटीपी {otp_num} प्रविष्ट करने के पश्चात प्रणाली में त्रुटि आई। "
    "कृपया संज्ञान लें।",

    # 12 — Verification / double-check
    "एक बार कन्फर्म कर लेना चाहता हूँ। {org} {city} से {name} को {amount} ट्रांसफर किए हैं। "
    "ओटीपी {otp_num} था और खाता {account_num} से कटे हैं। "
    "क्या सामने वाले को पैसे मिल गए?",
]

# ─────────────────────────────────────────────────────────────
# 3. E-COMMERCE / ORDER / PINCODE
#    Keys: org, city, name, pincode, amount, day, product
# ─────────────────────────────────────────────────────────────
ECOMMERCE_ORDER_TEMPLATES = [
    # 1 — Standard delayed delivery
    "हमने {org} से {city} में अपने पते पर {amount} का {product} ऑर्डर किया था। "
    "डिलीवरी का पिन कोड {pincode} है और ट्रैकिंग में इसे {day} तक पहुँचना दिखाया गया है। "
    "कृपया एजेंट {name} से कहकर पार्सल तुरंत भिजवा दें।",

    # 2 — Frustrated non-delivery
    "अरे भाई, {org} से {product} मँगवाया था {city} में, {amount} दिए। "
    "पिन कोड {pincode} सही दिया था फिर भी {day} निकल गया, सामान नहीं आया। "
    "{name} से बात करवाइए ज़रा, बहुत परेशानी हो रही है।",

    # 3 — Third-person narrative
    "{name} ने {org} से {city} के पिन कोड {pincode} पर {product} का ऑर्डर दिया था। "
    "कुल {amount} का भुगतान हो चुका है और डिलीवरी {day} तक होनी थी। "
    "लेकिन अभी तक पार्सल नहीं पहुँचा, कृपया जाँच करें।",

    # 4 — Result-first
    "ऑर्डर अभी तक नहीं आया {city} में। {org} से {product} लिया था {amount} का, "
    "पिन कोड {pincode} डाला था। {day} तक आने वाला था, "
    "{name} ने फॉलो अप किया पर कोई जवाब नहीं मिला।",

    # 5 — Polite inquiry
    "नमस्ते, मैं {name} बोल रहा हूँ {city} से। {org} पर {amount} का {product} ऑर्डर किया था, "
    "मेरा पिन कोड {pincode} है। {day} तक डिलीवरी बताई गई थी, "
    "क्या कोई अपडेट है कि कब तक मिलेगा?",

    # 6 — Conditional refund threat
    "अगर {org} का {product} {day} तक {city} में पिन कोड {pincode} पर नहीं पहुँचा "
    "तो {name} को पूरा {amount} रिफंड चाहिए। "
    "हर बार ट्रैकिंग में 'डिस्पैच' दिखता है लेकिन सामान आता नहीं।",

    # 7 — Casual tone
    "सुनो, {org} से {product} मँगवाया था {city} के लिए, {amount} का था। "
    "पिन कोड {pincode} सही है, {name} ने खुद चेक किया। "
    "{day} को आना चाहिए था मगर कुछ पता नहीं चल रहा।",

    # 8 — Return / defective product
    "{org} से जो {product} आया है {city} में वो खराब निकला। {amount} दिए थे "
    "और पिन कोड {pincode} पर {day} को मिला। "
    "{name} रिटर्न करना चाहता है, पिकअप कब भेजेंगे?",

    # 9 — Wrong item received
    "गलत सामान भेज दिया {org} ने। {city} में पिन कोड {pincode} पर {name} ने "
    "{product} मँगवाया था {amount} का। {day} को कुछ और ही आ गया, "
    "सही प्रोडक्ट कब मिलेगा?",

    # 10 — Tracking stuck
    "{org} के ऐप में {product} की ट्रैकिंग {day} से अपडेट नहीं हुई। "
    "{city} में पिन कोड {pincode} पर डिलीवरी होनी है "
    "और {name} के खाते से {amount} कट चुके हैं। स्टेटस बताइए।",

    # 11 — Repeated escalation
    "तीन बार शिकायत कर चुका हूँ {org} पर। {city} के पिन कोड {pincode} पर {product} की "
    "डिलीवरी {day} को होनी थी। {name} ने {amount} दिए और अभी तक सामान नहीं आया। "
    "अब सीधे रिफंड ही कर दीजिए।",

    # 12 — Misdelivered to neighbor
    "{org} का {product} {city} में गलत पते पर डिलीवर हो गया। पिन कोड {pincode} सही था "
    "लेकिन {name} के बजाय पड़ोसी को दे दिया। {amount} का सामान है "
    "और {day} को आया था, कृपया तुरंत हल निकालिए।",
]

# ─────────────────────────────────────────────────────────────
# 4. HEALTHCARE / APPOINTMENT / BILL
#    Keys: org, city, name, amount, date_str, time_str, product
# ─────────────────────────────────────────────────────────────
HEALTHCARE_APPOINTMENT_TEMPLATES = [
    # 1 — Standard appointment + bill inquiry
    "मैंने {org} {city} में डॉक्टर {name} के साथ {date_str} को {time_str} "
    "{product} का समय लिया है। अस्पताल का परामर्श शुल्क और बिल {amount} बताया गया है। "
    "क्या यह खर्च हमारी कैशलेस बीमा पॉलिसी में कवर हो जाएगा?",

    # 2 — Concerned family member
    "{name} की तबीयत ठीक नहीं है, {org} {city} में {date_str} को {time_str} "
    "डॉक्टर से मिलने का समय लिया है। {product} के लिए {amount} का अनुमानित खर्च बताया गया है। "
    "कृपया बताएं कि पेमेंट कैसे और कब करना होगा।",

    # 3 — Frustrated with billing
    "अरे भाई, {org} {city} में {name} का {product} हुआ था {date_str} को। "
    "बिल {amount} आया है जो बहुत ज़्यादा लग रहा है। {time_str} अपॉइंटमेंट थी, "
    "इतना खर्च कैसे हो गया, ज़रा समझाइए।",

    # 4 — Insurance coverage query
    "{org} {city} में {name} का {product} {date_str} को {time_str} शेड्यूल है। "
    "कुल लागत {amount} बताई गई है। मेरी बीमा कंपनी कह रही है कि यह कवर नहीं होगा, "
    "कृपया अस्पताल से बात करवाइए।",

    # 5 — Follow-up appointment
    "डॉक्टर {name} ने {org} {city} में अगली मुलाकात {date_str} को {time_str} रखी है। "
    "पिछली बार {product} का बिल {amount} आया था। "
    "क्या इस बार भी इतना ही लगेगा या कोई छूट मिलेगी?",

    # 6 — Result-first (high bill shock)
    "बिल बहुत ज़्यादा आया है {org} {city} का। {name} का {product} {date_str} को हुआ था, "
    "{time_str} अपॉइंटमेंट थी। {amount} माँग रहे हैं, "
    "क्या कोई किस्त या छूट की व्यवस्था हो सकती है?",

    # 7 — Polite appointment confirmation
    "नमस्ते, मैं {name} बोल रहा हूँ। {org} {city} में {date_str} को {time_str} "
    "मेरी {product} की अपॉइंटमेंट है। कुल शुल्क {amount} है, "
    "क्या मैं ऑनलाइन भुगतान कर सकता हूँ या काउंटर पर करना होगा?",

    # 8 — Emergency tone
    "{name} को तुरंत {org} {city} ले जाना है। {product} की ज़रूरत है, "
    "{date_str} से पहले नहीं रुक सकते। {time_str} का स्लॉट मिल जाए तो बहुत अच्छा रहेगा, "
    "{amount} तक का खर्च तैयार है।",

    # 9 — Reschedule request
    "{org} {city} में डॉक्टर {name} के पास {date_str} को {time_str} "
    "{product} की अपॉइंटमेंट थी। {amount} का अग्रिम भुगतान कर दिया है, "
    "क्या तारीख बदली जा सकती है?",

    # 10 — Cost comparison
    "दूसरे अस्पताल में {product} का खर्च कम बता रहे हैं लेकिन "
    "{org} {city} में डॉक्टर {name} से ही इलाज करवाना है। "
    "{date_str} को {time_str} अपॉइंटमेंट है और अनुमानित लागत {amount} है।",

    # 11 — Report collection
    "{name} की {product} रिपोर्ट {org} {city} से {date_str} को {time_str} के बाद मिलेगी। "
    "अभी तक का बिल {amount} है। "
    "क्या रिपोर्ट ऑनलाइन भी मिल सकती है या खुद आना पड़ेगा?",

    # 12 — Family discussion tone
    "देखो, {name} को {org} {city} में {product} के लिए {date_str} को {time_str} ले जाना है। "
    "डॉक्टर ने {amount} का अनुमान बताया है, "
    "तो पैसों का इंतज़ाम पहले से कर लेना चाहिए।",
]

# ─────────────────────────────────────────────────────────────
# 5. GOVT / PF / AADHAAR / PENSION
#    Keys: org, city, name, uan_num, amount, day, product
# ─────────────────────────────────────────────────────────────
GOVT_PF_AADHAAR_TEMPLATES = [
    # 1 — Standard application
    "{org} {city} कार्यालय में मैंने {name} के {product} का आवेदन जमा करवा दिया है। "
    "हमारा पहचान संख्या {uan_num} है और स्वीकृत राशि {amount} तय हुई है। "
    "अगर आगामी {day} तक राशि नहीं आई, तो शिकायत दर्ज करानी होगी।",

    # 2 — Frustrated
    "अरे भाई, {org} {city} में {name} का {product} कितने दिनों से लटका है। "
    "पहचान संख्या {uan_num} है, {amount} मंजूर हो चुके हैं फिर भी पैसे नहीं आए। "
    "{day} तक नहीं आए तो ऊपर शिकायत करूँगा।",

    # 3 — Third-person formal
    "{name} ने {org} {city} में {product} हेतु आवेदन प्रस्तुत किया है। "
    "उनकी पहचान संख्या {uan_num} है एवं स्वीकृत धनराशि {amount} है। "
    "{day} तक भुगतान न होने पर विभागीय स्तर पर शिकायत की जाएगी।",

    # 4 — Result-first
    "पैसे अभी तक नहीं आए {org} {city} से। {name} का {product} मंजूर हो चुका है, "
    "पहचान संख्या {uan_num} है। {amount} आने चाहिए थे {day} तक, "
    "लेकिन खाते में कुछ नहीं दिख रहा।",

    # 5 — Polite self-intro
    "नमस्कार, {name} बोल रहा हूँ {city} से। {org} में मेरा {product} का आवेदन लंबित है, "
    "पहचान संख्या {uan_num} है। {amount} की स्वीकृत राशि {day} तक मिलने की उम्मीद थी, "
    "कृपया अपडेट दीजिए।",

    # 6 — Agent / middleman reference
    "{org} {city} के एजेंट ने कहा था कि {name} का {product} {day} तक पूरा हो जाएगा। "
    "पहचान संख्या {uan_num} है और {amount} मंजूर हो चुके हैं। "
    "लेकिन अभी तक कोई अपडेट नहीं दिया, क्या करें?",

    # 7 — Status check
    "मुझे {org} {city} से {name} के {product} की स्थिति जाननी है। "
    "पहचान संख्या {uan_num} है, {amount} स्वीकृत हो चुके हैं। "
    "{day} की अंतिम तिथि बताई गई थी, क्या कोई प्रगति हुई?",

    # 8 — Escalation / corruption allegation
    "{org} {city} में काम बहुत धीमा चल रहा है। {name} का {product} कई हफ्तों से रुका है, "
    "पहचान संख्या {uan_num} है। {amount} पास हो चुके हैं मगर {day} गुज़र गया "
    "और पैसे नहीं आए।",

    # 9 — Helpline call
    "हेल्पलाइन पर कॉल कर रहा हूँ {org} {city} के बारे में। {name} की पहचान संख्या "
    "{uan_num} है, {product} के लिए {amount} मंजूर थे। "
    "{day} की डेडलाइन निकल गई, कब मिलेंगे पैसे?",

    # 10 — Document follow-up
    "{org} {city} कार्यालय में {name} ने सारे कागज़ात जमा कर दिए हैं {product} के लिए। "
    "पहचान संख्या {uan_num} और राशि {amount} स्वीकृत है। "
    "{day} तक प्रक्रिया पूरी होगी या और इंतज़ार करना पड़ेगा?",

    # 11 — Comparison with others
    "सब लोगों के {product} का पैसा आ गया लेकिन {org} {city} में {name} का अभी तक नहीं आया। "
    "पहचान संख्या {uan_num} सही है, {amount} भी मंजूर हैं। "
    "{day} तक आना चाहिए था, ये भेदभाव क्यों?",

    # 12 — Advice-seeking
    "कोई बताए कि {org} {city} में {name} का {product} कैसे जल्दी मिलेगा। "
    "पहचान संख्या {uan_num} है, {amount} तो पास हो चुके हैं। "
    "{day} का वादा था पर अभी तक कुछ नहीं हुआ।",
]

# ─────────────────────────────────────────────────────────────
# 6. TELECOM / BROADBAND / BILL
#    Keys: org, city, name, meter_num, amount, time_str, product
# ─────────────────────────────────────────────────────────────
TELECOM_BROADBAND_TEMPLATES = [
    # 1 — Standard outage + bill
    "हमारे {org} {city} कनेक्शन का मासिक बिल {amount} भर दिया गया है। "
    "उपभोक्ता आईडी {meter_num} पर {product} सेवा ठप है। "
    "कल {time_str} तक समाधान न मिलने पर हम कनेक्शन रद्द करवाएंगे।",

    # 2 — Frustrated long outage
    "अरे {org} {city} वालों, तीन दिन से {product} बंद पड़ा है। "
    "उपभोक्ता आईडी {meter_num} चेक करो, बिल {amount} हर महीने समय पर भरता हूँ। "
    "{time_str} तक ठीक करो वरना नियामक प्राधिकरण में शिकायत करूँगा।",

    # 3 — Third-person
    "{name} का {org} {city} कनेक्शन पिछले कई दिनों से काम नहीं कर रहा। "
    "उपभोक्ता आईडी {meter_num} है और मासिक शुल्क {amount} नियमित रूप से भरा जा रहा है। "
    "{time_str} तक कोई तकनीशियन नहीं भेजा गया।",

    # 4 — Speed complaint
    "{org} {city} की {product} की गति बहुत कम आ रही है। "
    "उपभोक्ता आईडी {meter_num} पर चेक करवाइए, बिल {amount} पूरा भरा है। "
    "{time_str} के बाद से और खराब हो गई है, {name} काम नहीं कर पा रहा।",

    # 5 — Polite
    "नमस्ते, मेरा {org} {city} का कनेक्शन ठीक से नहीं चल रहा। "
    "मेरी उपभोक्ता आईडी {meter_num} है, {product} सेवा रुक-रुक कर आ रही है। "
    "{amount} का बिल तो भर दिया है, {time_str} तक देख लीजिए।",

    # 6 — Bill dispute
    "{org} {city} ने गलत बिल भेजा है। उपभोक्ता आईडी {meter_num} पर {amount} आया है "
    "जबकि हमारा प्लान इतना महँगा नहीं है। {product} भी ठीक से काम नहीं कर रहा, "
    "{name} बहुत परेशान है।",

    # 7 — New connection issues
    "हफ्ते भर पहले {org} {city} में {product} का नया कनेक्शन लिया था। "
    "उपभोक्ता आईडी {meter_num} मिली और {amount} जमा करवाए। "
    "लेकिन {time_str} के बाद से कनेक्शन ठीक से चल ही नहीं रहा।",

    # 8 — Cancellation threat
    "बस, अब बहुत हो गया {org} {city} से। उपभोक्ता आईडी {meter_num} पर {product} इतना "
    "खराब चलता है और बिल {amount} माँगते हैं। {time_str} तक ठीक नहीं हुआ तो "
    "{name} का कनेक्शन काट दो, दूसरा ले लेंगे।",

    # 9 — Technician reference
    "{org} {city} का तकनीशियन {name} आया था लेकिन {product} अभी भी ठीक नहीं हुआ। "
    "उपभोक्ता आईडी {meter_num} है, बिल {amount} भरा हुआ है। "
    "{time_str} तक दोबारा भेजिए, इस बार अनुभवी कारीगर भेजें।",

    # 10 — Competitor comparison
    "दूसरी कंपनी में इतने {amount} में बेहतर {product} मिल रहा है। "
    "{org} {city} वालों की सेवा बहुत खराब है, उपभोक्ता आईडी {meter_num} चेक कर लो। "
    "{time_str} तक ठीक करो वरना {name} पोर्ट करवा लेगा।",

    # 11 — Equipment issue
    "{org} {city} का राउटर खराब हो गया है। उपभोक्ता आईडी {meter_num} है, "
    "{product} {time_str} से बंद है। बिल {amount} भर रखा है, "
    "नया उपकरण कब मिलेगा {name} को?",

    # 12 — Multiple simultaneous issues
    "{org} {city} में दो समस्याएँ हैं। पहली, {product} {time_str} से ठप है। "
    "दूसरी, बिल {amount} गलत आया है। उपभोक्ता आईडी {meter_num} पर "
    "{name} के नाम से कनेक्शन है, कृपया जाँच करें।",
]

# ─────────────────────────────────────────────────────────────
# 7. LEGAL / PROPERTY / TAX
#    Keys: org, city, name, case_num, amount, date_str, product
# ─────────────────────────────────────────────────────────────
LEGAL_PROPERTY_TEMPLATES = [
    # 1 — Standard court case
    "{org} {city} में {name} के मामले में हमने {amount} का {product} शुल्क जमा करवा दिया है। "
    "वाद संख्या {case_num} है और अगली सुनवाई आगामी {date_str} को तय हुई है। "
    "अनुपस्थिति में न्यायालय द्वारा एकपक्षीय आदेश पारित होगा।",

    # 2 — Worried client
    "वकील साहब, {org} {city} में हमारा {product} मामला कहाँ तक पहुँचा? "
    "वाद संख्या {case_num} है, {amount} तो जमा कर दिए हैं। "
    "{name} को {date_str} को कोर्ट जाना होगा क्या?",

    # 3 — Third-person formal
    "{name} का {product} सम्बन्धी प्रकरण {org} {city} में विचाराधीन है। "
    "वाद संख्या {case_num} दर्ज है एवं {amount} का शुल्क भुगतान किया जा चुका है। "
    "अगली तिथि {date_str} नियत की गई है।",

    # 4 — Result-first (next hearing)
    "अगली सुनवाई {date_str} को है {org} {city} में। "
    "{name} के {product} का वाद संख्या {case_num} चल रहा है। "
    "{amount} का भुगतान हो चुका है, तैयारी करके आना ज़रूरी है।",

    # 5 — Urgent preparation
    "बहुत ज़रूरी है, {org} {city} में {name} का {product} वाला मामला {date_str} को आ रहा है। "
    "वाद संख्या {case_num} है, {amount} फीस है। "
    "समय पर सारे कागज़ात तैयार रखने होंगे।",

    # 6 — Tax overdue / penalty warning
    "{org} {city} में {name} के नाम पर {product} का {amount} बकाया है। "
    "वाद संख्या {case_num} दर्ज हो चुकी है। "
    "{date_str} से पहले भुगतान न करने पर ज़ुर्माना लगेगा।",

    # 7 — Date confirmation inquiry
    "मुझे {org} {city} से जानकारी चाहिए। {name} का {product} मामला वाद संख्या {case_num} पर दर्ज है। "
    "{amount} जमा हो चुके हैं, "
    "{date_str} वाली तारीख पक्की है या बदलने की संभावना है?",

    # 8 — Property dispute
    "{org} {city} में {name} का {product} ज़मीन विवाद से जुड़ा है। "
    "वाद संख्या {case_num} है और {amount} कोर्ट फीस भरी है। "
    "{date_str} को दोनों पक्षों को बुलाया गया है।",

    # 9 — Lawyer consultation
    "हमारे वकील के अनुसार {org} {city} में {name} के {product} का वाद संख्या {case_num} "
    "अगली बार {date_str} को लगेगा। {amount} की अतिरिक्त फीस भी "
    "जमा करनी पड़ सकती है, पैसे तैयार रखिए।",

    # 10 — Appeal
    "{org} {city} के फैसले के खिलाफ {name} अपील दायर करना चाहता है। "
    "{product} का वाद संख्या {case_num} था, {amount} पहले ही खर्च हो चुके हैं। "
    "{date_str} तक अपील की याचिका दाखिल करनी होगी।",

    # 11 — Settlement offer
    "{org} {city} में {name} का {product} मामला वाद संख्या {case_num} पर समझौते की दिशा में बढ़ रहा है। "
    "{amount} का प्रस्ताव रखा गया है। "
    "{date_str} को अंतिम निर्णय होगा।",

    # 12 — Document submission follow-up
    "{name} ने {org} {city} में {product} के लिए सारे दस्तावेज़ जमा कर दिए हैं। "
    "वाद संख्या {case_num} है, {amount} का शुल्क भी भर दिया। "
    "{date_str} को सुनवाई होगी, सभी को तैयार रहना होगा।",
]

# ─────────────────────────────────────────────────────────────
# 8. DISFLUENT / SELF-REPAIR / DELAYS
#    Three sub-pools, one per repair mode.
# ─────────────────────────────────────────────────────────────

# 8a. Amount self-repair
#     Keys: org, city, name, product, filler_0, filler_1, repair_cue,
#           trap_amount, final_amount
DISFLUENT_AMOUNT_TEMPLATES = [
    # 1 — Standard repair
    "{filler_0}, हमने {org} {city} में {product} के लिए आवेदन किया था। "
    "शुरू में फीस {trap_amount} बताई थी, {repair_cue}, कुल फीस {final_amount} थी। "
    "{name} से कन्फर्म करवा लीजिए कि अंतिम भुगतान कितना करना है।",

    # 2 — Questioning the difference
    "देखिए {filler_0}, {org} {city} में {name} ने {product} का बिल माँगा। "
    "पहले {trap_amount} बोला, {repair_cue}, असल में {final_amount} है। "
    "ये अंतर क्यों आया, समझाइए ज़रा।",

    # 3 — Confused tone
    "{filler_0}, {org} {city} वाले {product} का दाम {trap_amount} बता रहे थे। "
    "{filler_1}, {repair_cue}, सही दाम {final_amount} निकला। "
    "{name} काफी परेशान है, क्या कोई लिखित अनुमान दे सकते हैं?",

    # 4 — Narrative self-correction
    "मैंने {org} {city} से {product} लेने की सोची थी, {filler_0}। "
    "कीमत {trap_amount} बताई, {repair_cue}, बाद में {final_amount} माँगने लगे। "
    "{name} ने कहा ये तो सही नहीं है।",

    # 5 — Inquiry to third party
    "{filler_0}, {name} ने {org} {city} में {product} के लिए पूछा। "
    "बोले {trap_amount} लगेगा, {filler_1} {repair_cue}, {final_amount} बताया अब। "
    "सही राशि कौन सी है, कोई बताए तो?",

    # 6 — Informal storytelling
    "अरे {filler_0}, {org} {city} की बात बताता हूँ। "
    "{product} का खर्च {trap_amount} बताया था {name} ने। "
    "{repair_cue}, दरअसल {final_amount} पड़ रहा है, ये तो बहुत फर्क हो गया।",

    # 7 — Counter-based correction
    "{org} {city} में {product} के लिए गए थे, {filler_0}। "
    "काउंटर पर {trap_amount} का बिल बना, {repair_cue}, {final_amount} देना पड़ा। "
    "{name} बोला ये ज़्यादा है, कुछ करो।",

    # 8 — Comparative frustration
    "हाँ {filler_0}, {name} {org} {city} गया था {product} के लिए। "
    "{trap_amount} का कोटेशन मिला था, {repair_cue}, {filler_1} {final_amount} हो गया। "
    "इतना बढ़ कैसे गया भई, कोई तो बताए।",
]

# 8b. Date/time self-repair
#     Keys: org, city, name, product, filler_0, filler_1, repair_cue,
#           trap_time, final_time
DISFLUENT_TIME_TEMPLATES = [
    # 1 — Standard time correction
    "{filler_0}, {org} {city} ने {product} के लिए {trap_time} बुलाया था। "
    "{repair_cue}, {final_time} का समय पक्का किया गया। "
    "{name} को सही समय पर पहुँचना ज़रूरी है।",

    # 2 — Questioning the change
    "देखिए {filler_0}, {name} को {org} {city} में {product} के लिए जाना है। "
    "पहले {trap_time} बोला, {repair_cue}, {filler_1} {final_time} तय हुआ। "
    "भ्रम मत फैलाइए, सही समय बताइए।",

    # 3 — Quick update to someone
    "{filler_0}, {org} {city} में {product} का टाइम बदल गया। "
    "{trap_time} था, {repair_cue}, अब {final_time} कर दिया। "
    "{name} को जल्दी बताना पड़ेगा वरना देर हो जाएगी।",

    # 4 — Confusion expressed
    "अरे {filler_0}, {org} {city} वाले {product} के लिए {trap_time} बोल रहे थे। "
    "{repair_cue}, {final_time} है सही समय। "
    "{name} पूरा कन्फ्यूज़ हो गया इन लोगों की वजह से।",

    # 5 — Complaint about time change
    "{name} ने {org} {city} से {product} के लिए {trap_time} का टाइम लिया था, {filler_0}। "
    "{repair_cue}, {filler_1} {final_time} बताया अब। "
    "दो-दो बार बदलते हैं ये लोग, ये कोई तरीका है?",

    # 6 — Passing information
    "हाँ {filler_0}, {org} {city} में {product} का समय {trap_time} बताया गया। "
    "{repair_cue}, असल समय {final_time} है। "
    "{name} को फोन करके तुरंत बता दो।",

    # 7 — Self-talk planning
    "{filler_0}, {org} {city} जाना है {product} के लिए। "
    "{name} ने {trap_time} नोट किया था, {repair_cue}, {final_time} है सही वाला। "
    "जल्दी निकलना पड़ेगा नहीं तो लेट हो जाएँगे।",

    # 8 — Casual re-telling
    "पहले {org} {city} ने {trap_time} कहा {product} के लिए, {filler_0}। "
    "{repair_cue}, {filler_1} {final_time} कर दिया बाद में। "
    "{name} को भी बताना है, वरना भटकता रहेगा।",
]

# 8c. Code / OTP self-repair
#     Keys: org, city, name, product, filler_0, filler_1, repair_cue,
#           trap_code, final_code
DISFLUENT_CODE_TEMPLATES = [
    # 1 — Standard code correction
    "{filler_0}, {org} {city} से {product} के लिए कोड {trap_code} भेजा गया। "
    "{repair_cue}, सही कोड {final_code} है। "
    "{name} को ये वाला कोड इस्तेमाल करने बोलिए।",

    # 2 — Warning about wrong code
    "अरे {filler_0}, {name} को {org} {city} से {product} का कोड {trap_code} मिला। "
    "{repair_cue}, {filler_1} {final_code} है सही कोड। "
    "गलत वाला मत डालना, खाता ब्लॉक हो जाएगा।",

    # 3 — After wrong attempt
    "{filler_0}, {org} {city} में {product} के लिए पहले कोड {trap_code} बताया। "
    "{repair_cue}, दरअसल कोड {final_code} है। "
    "{name} ने गलत वाला डाल दिया था, अब दोबारा करना होगा।",

    # 4 — Re-sent code
    "देखिए {filler_0}, {org} {city} से {product} का वेरीफिकेशन कोड {trap_code} आया था। "
    "{repair_cue}, {final_code} भेजा दोबारा। "
    "{name} से कहो ये वाला नया कोड डाले।",

    # 5 — Failed first attempt
    "{name} ने {org} {city} में {product} के लिए कोड {trap_code} डाला, {filler_0}। "
    "काम नहीं हुआ, {repair_cue}, {filler_1} {final_code} है सही। "
    "दोबारा कोशिश करो इससे।",

    # 6 — Old code expired
    "हाँ {filler_0}, {org} {city} वाले {product} का कोड {trap_code} था जो ग़लत निकला। "
    "{repair_cue}, {final_code} है नया कोड। "
    "{name} जल्दी कर लो, ये भी समय-सीमित है।",

    # 7 — Two codes received
    "{filler_0}, {org} {city} ने {product} के लिए दो कोड भेजे। "
    "पहला {trap_code} था, {repair_cue}, {filler_1} {final_code} सही वाला है। "
    "{name} को बता दो कि दूसरा वाला डालना है।",

    # 8 — Confused between codes
    "बड़ी उलझन है {filler_0}, {org} {city} से {product} का कोड {trap_code} मिला। "
    "{repair_cue}, अब {final_code} नया आया। {name} को समझ नहीं आ रहा "
    "कि कौन सा डालें, कृपया सही वाला बता दीजिए।",
]

# ─────────────────────────────────────────────────────────────
# Master routing dict for template selection
# ─────────────────────────────────────────────────────────────
TEMPLATE_POOLS = {
    "PNR_BOOKING_TRANSACTION": PNR_BOOKING_TEMPLATES,
    "BANKING_OTP_TRANSFER": BANKING_OTP_TEMPLATES,
    "ECOMMERCE_ORDER_PINCODE": ECOMMERCE_ORDER_TEMPLATES,
    "HEALTHCARE_APPOINTMENT_BILL": HEALTHCARE_APPOINTMENT_TEMPLATES,
    "GOVT_PF_AADHAAR_PENSION": GOVT_PF_AADHAAR_TEMPLATES,
    "TELECOM_BROADBAND_BILL": TELECOM_BROADBAND_TEMPLATES,
    "LEGAL_PROPERTY_TAX": LEGAL_PROPERTY_TEMPLATES,
}

DISFLUENT_POOLS = {
    "amount": DISFLUENT_AMOUNT_TEMPLATES,
    "date_time": DISFLUENT_TIME_TEMPLATES,
    "code": DISFLUENT_CODE_TEMPLATES,
}
