"""
app.py
------
Streamlit web app: upload a skin photo and get a simple, plain-language
result anyone can understand — now available in English, Hindi, Telugu,
and Tamil.

Usage:
    streamlit run app.py
"""

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/skin_disease_model.keras"
CLASS_NAMES_PATH = "models/class_names.json"
IMG_SIZE = (224, 224)

LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "te": "తెలుగు (Telugu)",
    "ta": "தமிழ் (Tamil)",
}

# ---------------------------------------------------------------------------
# UI strings, per language
# ---------------------------------------------------------------------------
UI_TEXT = {
    "en": {
        "page_title": "Skin Disease Detector",
        "app_title": "🩺 Skin Disease Detector",
        "intro": (
            "Take or upload a clear photo of a spot on your skin. "
            "This tool will give you a simple idea of what it might be — "
            "in plain, everyday language."
        ),
        "disclaimer": (
            "💙 **A quick note:** This tool gives you a helpful first impression, "
            "not a medical diagnosis. It can make mistakes. If a spot worries you, "
            "please see a doctor — no matter what this tool says."
        ),
        "uploader_label": "📷 Choose a photo from your device",
        "photo_caption": "Your photo",
        "spinner": "Taking a look...",
        "this_looks_like": "This looks like:",
        "confidence_prefix": "We're",
        "confidence_suffix": "about this",
        "what_should_you_do": "What should you do?",
        "advice_high": "📅 **See a doctor soon.** It's better to get it checked and find out it's nothing, than to wait.",
        "advice_medium": "📅 **Get it checked when you can.** Not an emergency, but worth mentioning to a doctor.",
        "advice_low": "👀 **Keep an eye on it.** If it changes size, shape, or color, or starts bothering you, get it checked.",
        "footer_note": (
            "Remember: this tool looked at one photo and made its best guess. "
            "A doctor can examine it in person, ask about your history, and "
            "use tools this app doesn't have — always the safest next step "
            "for anything that concerns you."
        ),
        "expander_label": "Want to see everything the tool considered?",
        "language_label": "🌐 Language",
        "care_tips_header": "🌿 Care Tips For This Spot",
        "care_tips_note": (
            "These are everyday habits, not a treatment — tailored to what this "
            "particular spot looks like, to help you look after it and support "
            "healthy skin."
        ),
    },
    "hi": {
        "page_title": "Skin Disease Detector",
        "app_title": "🩺 स्किन डिजीज़ डिटेक्टर",
        "intro": (
            "अपनी त्वचा पर मौजूद किसी निशान की एक साफ़ फोटो लें या अपलोड करें। "
            "यह टूल आपको आसान, रोज़मर्रा की भाषा में एक सामान्य अंदाज़ा देगा कि यह क्या हो सकता है।"
        ),
        "disclaimer": (
            "💙 **ज़रूरी सूचना:** यह टूल एक मददगार प्रारंभिक अंदाज़ा देता है, "
            "यह डॉक्टरी निदान (मेडिकल डायग्नोसिस) नहीं है। इसमें गलती हो सकती है। "
            "अगर कोई निशान आपको चिंतित करता है, तो कृपया डॉक्टर से मिलें — चाहे यह टूल कुछ भी कहे।"
        ),
        "uploader_label": "📷 अपने डिवाइस से एक फोटो चुनें",
        "photo_caption": "आपकी फोटो",
        "spinner": "जांच की जा रही है...",
        "this_looks_like": "यह ऐसा लगता है:",
        "confidence_prefix": "हमें",
        "confidence_suffix": "इस बारे में",
        "what_should_you_do": "आपको क्या करना चाहिए?",
        "advice_high": "📅 **जल्द ही डॉक्टर से मिलें।** इंतज़ार करने से बेहतर है कि इसकी जांच करवा लें और निश्चिंत हो जाएं।",
        "advice_medium": "📅 **जब समय मिले, इसकी जांच करवाएं।** यह कोई आपातकालीन स्थिति नहीं है, लेकिन डॉक्टर को बताना ठीक रहेगा।",
        "advice_low": "👀 **इस पर नज़र रखें।** अगर इसका आकार, रंग या रूप बदलता है, या यह परेशान करने लगे, तो जांच करवाएं।",
        "footer_note": (
            "याद रखें: इस टूल ने सिर्फ एक फोटो देखकर अपना सबसे अच्छा अंदाज़ा लगाया है। "
            "डॉक्टर आपको प्रत्यक्ष रूप से जांच सकते हैं, आपका मेडिकल इतिहास पूछ सकते हैं, "
            "और ऐसे साधनों का इस्तेमाल कर सकते हैं जो इस ऐप के पास नहीं हैं — "
            "किसी भी चिंताजनक बात के लिए डॉक्टर से मिलना हमेशा सबसे सुरक्षित कदम है।"
        ),
        "expander_label": "टूल ने और क्या-क्या अंदाज़े लगाए, देखना चाहेंगे?",
        "language_label": "🌐 भाषा",
        "care_tips_header": "🌿 इस निशान के लिए देखभाल सुझाव",
        "care_tips_note": (
            "ये रोज़मर्रा की आदतें हैं, कोई इलाज नहीं — यह निशान जैसा दिखता है उसके हिसाब से "
            "बनाई गई हैं, ताकि आप इसकी बेहतर देखभाल कर सकें।"
        ),
    },
    "te": {
        "page_title": "Skin Disease Detector",
        "app_title": "🩺 స్కిన్ డిసీజ్ డిటెక్టర్",
        "intro": (
            "మీ చర్మంపై ఉన్న మచ్చ యొక్క స్పష్టమైన ఫోటో తీయండి లేదా అప్‌లోడ్ చేయండి. "
            "ఈ టూల్ మీకు సులభమైన, రోజువారీ భాషలో అది ఏమిటో ఒక సాధారణ అంచనా ఇస్తుంది."
        ),
        "disclaimer": (
            "💙 **ఒక ముఖ్యమైన గమనిక:** ఈ టూల్ మీకు ఒక ఉపయోగకరమైన మొదటి అభిప్రాయాన్ని ఇస్తుంది, "
            "ఇది వైద్య నిర్ధారణ (మెడికల్ డయాగ్నసిస్) కాదు. దీనిలో తప్పులు జరగవచ్చు. "
            "ఏదైనా మచ్చ మిమ్మల్ని ఆందోళనకు గురిచేస్తే, ఈ టూల్ ఏమి చెప్పినా, దయచేసి డాక్టర్‌ను సంప్రదించండి."
        ),
        "uploader_label": "📷 మీ పరికరం నుండి ఒక ఫోటోను ఎంచుకోండి",
        "photo_caption": "మీ ఫోటో",
        "spinner": "పరిశీలిస్తున్నాము...",
        "this_looks_like": "ఇది ఇలా కనిపిస్తోంది:",
        "confidence_prefix": "మేము దీని గురించి",
        "confidence_suffix": "గా ఉన్నాము",
        "what_should_you_do": "మీరు ఏమి చేయాలి?",
        "advice_high": "📅 **త్వరలో డాక్టర్‌ను సంప్రదించండి.** ఆలస్యం చేయడం కంటే పరీక్ష చేయించుకుని నిర్ధారించుకోవడం మంచిది.",
        "advice_medium": "📅 **వీలైనప్పుడు దీన్ని పరీక్షించుకోండి.** ఇది అత్యవసరం కాదు, కానీ డాక్టర్‌కు చెప్పడం మంచిది.",
        "advice_low": "👀 **దీనిని గమనిస్తూ ఉండండి.** పరిమాణం, ఆకారం లేదా రంగు మారితే, లేదా ఇబ్బంది కలిగిస్తే, పరీక్షించుకోండి.",
        "footer_note": (
            "గుర్తుంచుకోండి: ఈ టూల్ కేవలం ఒక ఫోటోను చూసి తన అత్యుత్తమ అంచనా వేసింది. "
            "డాక్టర్ మిమ్మల్ని ప్రత్యక్షంగా పరీక్షించగలరు, మీ వైద్య చరిత్రను అడగగలరు, "
            "మరియు ఈ యాప్‌కు లేని పరికరాలను ఉపయోగించగలరు — మిమ్మల్ని ఆందోళనకు గురిచేసే "
            "దేనికైనా డాక్టర్‌ను సంప్రదించడమే ఎప్పుడూ సురక్షితమైన తదుపరి అడుగు."
        ),
        "expander_label": "టూల్ పరిగణించిన అన్ని అవకాశాలను చూడాలనుకుంటున్నారా?",
        "language_label": "🌐 భాష",
        "care_tips_header": "🌿 ఈ మచ్చ కోసం సంరక్షణ చిట్కాలు",
        "care_tips_note": (
            "ఇవి రోజువారీ అలవాట్లు, చికిత్స కాదు — ఈ మచ్చ ఏ రకంగా కనిపిస్తుందో దానికి "
            "తగినట్లుగా రూపొందించబడ్డాయి, తద్వారా మీరు దాన్ని బాగా చూసుకోవచ్చు."
        ),
    },
    "ta": {
        "page_title": "Skin Disease Detector",
        "app_title": "🩺 சரும நோய் கண்டறிதல்",
        "intro": (
            "உங்கள் தோலில் உள்ள ஒரு புள்ளியின் தெளிவான புகைப்படத்தை எடுக்கவும் அல்லது பதிவேற்றவும். "
            "இந்தக் கருவி எளிய, அன்றாட மொழியில் அது என்னவாக இருக்கலாம் என்பதற்கான ஒரு எளிய கருத்தை தரும்."
        ),
        "disclaimer": (
            "💙 **ஒரு குறிப்பு:** இந்தக் கருவி ஒரு பயனுள்ள முதல் அபிப்ராயத்தை தருகிறது, "
            "இது மருத்துவ கண்டறிதல் (Medical Diagnosis) அல்ல. இதில் தவறுகள் ஏற்படலாம். "
            "ஒரு புள்ளி உங்களை கவலைப்படுத்தினால், இந்தக் கருவி என்ன சொன்னாலும், தயவுசெய்து மருத்துவரை அணுகவும்."
        ),
        "uploader_label": "📷 உங்கள் சாதனத்திலிருந்து ஒரு புகைப்படத்தைத் தேர்ந்தெடுக்கவும்",
        "photo_caption": "உங்கள் புகைப்படம்",
        "spinner": "பரிசோதிக்கிறோம்...",
        "this_looks_like": "இது இப்படி தெரிகிறது:",
        "confidence_prefix": "இது குறித்து நாங்கள்",
        "confidence_suffix": "உள்ளோம்",
        "what_should_you_do": "நீங்கள் என்ன செய்ய வேண்டும்?",
        "advice_high": "📅 **விரைவில் மருத்துவரை அணுகவும்.** காத்திருப்பதை விட பரிசோதனை செய்து உறுதிப்படுத்திக் கொள்வது நல்லது.",
        "advice_medium": "📅 **முடிந்தவுடன் பரிசோதனை செய்யுங்கள்.** இது அவசரநிலை அல்ல, ஆனால் மருத்துவரிடம் தெரிவிப்பது நல்லது.",
        "advice_low": "👀 **இதை கவனித்து வாருங்கள்.** அளவு, வடிவம் அல்லது நிறம் மாறினால், அல்லது தொந்தரவு தந்தால், பரிசோதனை செய்யுங்கள்.",
        "footer_note": (
            "நினைவில் கொள்ளுங்கள்: இந்தக் கருவி ஒரே ஒரு புகைப்படத்தை பார்த்து தனது சிறந்த யூகத்தை தந்துள்ளது. "
            "ஒரு மருத்துவர் உங்களை நேரடியாக பரிசோதிக்க முடியும், உங்கள் மருத்துவ வரலாற்றைக் கேட்க முடியும், "
            "மேலும் இந்த ஆப்பில் இல்லாத கருவிகளைப் பயன்படுத்த முடியும் — கவலை அளிக்கும் எதற்கும் "
            "மருத்துவரை அணுகுவதே எப்போதும் பாதுகாப்பான அடுத்த படியாகும்."
        ),
        "expander_label": "கருவி கருத்தில் கொண்ட அனைத்தையும் பார்க்க விரும்புகிறீர்களா?",
        "language_label": "🌐 மொழி",
        "care_tips_header": "🌿 இந்த புள்ளிக்கான பராமரிப்பு குறிப்புகள்",
        "care_tips_note": (
            "இவை அன்றாட பழக்கங்கள், சிகிச்சை அல்ல — இந்த புள்ளி எப்படி தெரிகிறது என்பதற்கு "
            "ஏற்ப தயாரிக்கப்பட்டவை, இதனால் நீங்கள் இதை சிறப்பாக கவனித்துக் கொள்ளலாம்."
        ),
    },
}

# ---------------------------------------------------------------------------
# Per-class info, per language
# risk: "low" (usually nothing to worry about), "medium" (get it checked),
#       "high" (see a doctor soon) — risk level itself doesn't change by
#       language, only the wording does.
# ---------------------------------------------------------------------------
CLASS_RISK = {
    "melanocytic_nevi": "low",
    "benign_keratosis": "low",
    "dermatofibroma": "low",
    "vascular_lesion": "low",
    "actinic_keratoses": "medium",
    "basal_cell_carcinoma": "high",
    "melanoma": "high",
}

CLASS_INFO = {
    "en": {
        "melanocytic_nevi": {
            "simple_name": "A Normal Mole",
            "explanation": "This looks like an everyday mole. Most people have several, and they're usually nothing to worry about.",
        },
        "benign_keratosis": {
            "simple_name": "A Harmless Skin Patch",
            "explanation": "This looks like a rough or scaly patch that many people get, especially as they get older or from years in the sun. It's usually harmless.",
        },
        "dermatofibroma": {
            "simple_name": "A Harmless Bump",
            "explanation": "This looks like a small, firm bump under the skin. These are common and not dangerous.",
        },
        "vascular_lesion": {
            "simple_name": "A Blood Vessel Mark",
            "explanation": "This looks like a mark caused by small blood vessels near the surface of the skin, like a birthmark. Usually harmless.",
        },
        "actinic_keratoses": {
            "simple_name": "A Sun-Damaged Patch",
            "explanation": "This looks like a rough, scaly patch caused by years of sun exposure. It's usually not an emergency, but it's a good idea to get it looked at, since it can sometimes turn into something more serious if ignored.",
        },
        "basal_cell_carcinoma": {
            "simple_name": "A Spot That Needs a Doctor's Check",
            "explanation": "This looks like it could be a common type of skin cancer. The good news: this type is usually slow-growing and very treatable, especially when caught early. It's important to get it checked.",
        },
        "melanoma": {
            "simple_name": "A Spot That Needs Urgent Attention",
            "explanation": "This looks like it could be a more serious type of skin condition that needs prompt medical attention. Please don't wait — get it checked by a doctor as soon as you can.",
        },
    },
    "hi": {
        "melanocytic_nevi": {
            "simple_name": "एक सामान्य तिल",
            "explanation": "यह एक आम तिल जैसा लगता है। ज़्यादातर लोगों के शरीर पर कई तिल होते हैं, और आमतौर पर इनसे चिंता की कोई बात नहीं होती।",
        },
        "benign_keratosis": {
            "simple_name": "एक हानिरहित त्वचा धब्बा",
            "explanation": "यह एक खुरदरा या पपड़ीदार धब्बा जैसा लगता है, जो कई लोगों को उम्र बढ़ने या धूप में ज़्यादा समय बिताने से होता है। यह आमतौर पर हानिरहित होता है।",
        },
        "dermatofibroma": {
            "simple_name": "एक हानिरहित गांठ",
            "explanation": "यह त्वचा के नीचे एक छोटी, सख्त गांठ जैसा लगता है। ये आम हैं और खतरनाक नहीं होतीं।",
        },
        "vascular_lesion": {
            "simple_name": "एक रक्त-वाहिका का निशान",
            "explanation": "यह त्वचा की सतह के पास मौजूद छोटी रक्त वाहिकाओं की वजह से बना निशान जैसा लगता है, जैसे कोई जन्मचिह्न। आमतौर पर हानिरहित।",
        },
        "actinic_keratoses": {
            "simple_name": "धूप से क्षतिग्रस्त धब्बा",
            "explanation": "यह कई सालों की धूप के कारण बना खुरदरा, पपड़ीदार धब्बा जैसा लगता है। यह आमतौर पर आपातकालीन स्थिति नहीं है, लेकिन इसे दिखवाना अच्छा रहेगा, क्योंकि अनदेखा करने पर यह कभी-कभी गंभीर रूप ले सकता है।",
        },
        "basal_cell_carcinoma": {
            "simple_name": "ऐसा निशान जिसे डॉक्टर को दिखाना ज़रूरी है",
            "explanation": "यह त्वचा कैंसर के एक सामान्य प्रकार जैसा लग सकता है। अच्छी बात यह है: यह प्रकार आमतौर पर धीरे-धीरे बढ़ता है और जल्दी पकड़े जाने पर इसका इलाज आसानी से हो सकता है। इसे जांच करवाना ज़रूरी है।",
        },
        "melanoma": {
            "simple_name": "ऐसा निशान जिस पर तुरंत ध्यान देना ज़रूरी है",
            "explanation": "यह त्वचा की एक अधिक गंभीर स्थिति जैसा लग सकता है, जिस पर तुरंत डॉक्टरी ध्यान देने की ज़रूरत है। कृपया इंतज़ार न करें — जितनी जल्दी हो सके डॉक्टर से जांच करवाएं।",
        },
    },
    "te": {
        "melanocytic_nevi": {
            "simple_name": "సాధారణ మచ్చ (మోల్)",
            "explanation": "ఇది ఒక సాధారణ మచ్చలా కనిపిస్తోంది. చాలా మందికి ఇలాంటి మచ్చలు ఉంటాయి, ఇవి సాధారణంగా ఆందోళన కలిగించవు.",
        },
        "benign_keratosis": {
            "simple_name": "హానిచేయని చర్మ మచ్చ",
            "explanation": "ఇది వయసు పెరగడం వల్ల లేదా ఎక్కువ కాలం ఎండలో ఉండటం వల్ల చాలామందికి వచ్చే గరుకైన లేదా పొట్టు లాంటి మచ్చగా కనిపిస్తోంది. ఇది సాధారణంగా హానిచేయనిది.",
        },
        "dermatofibroma": {
            "simple_name": "హానిచేయని గడ్డ",
            "explanation": "ఇది చర్మం కింద ఉన్న చిన్న, గట్టి గడ్డలా కనిపిస్తోంది. ఇవి సాధారణం మరియు ప్రమాదకరం కావు.",
        },
        "vascular_lesion": {
            "simple_name": "రక్తనాళాల గుర్తు",
            "explanation": "ఇది చర్మం ఉపరితలం దగ్గర ఉన్న చిన్న రక్తనాళాల వల్ల ఏర్పడిన గుర్తులా కనిపిస్తోంది, పుట్టుమచ్చ లాగా. సాధారణంగా హానిచేయనిది.",
        },
        "actinic_keratoses": {
            "simple_name": "ఎండ వల్ల దెబ్బతిన్న మచ్చ",
            "explanation": "ఇది చాలా సంవత్సరాల ఎండ వల్ల వచ్చిన గరుకైన, పొట్టు లాంటి మచ్చగా కనిపిస్తోంది. ఇది సాధారణంగా అత్యవసరం కాదు, కానీ నిర్లక్ష్యం చేస్తే ఇది కొన్నిసార్లు మరింత తీవ్రంగా మారవచ్చు కాబట్టి దీన్ని పరీక్షించుకోవడం మంచిది.",
        },
        "basal_cell_carcinoma": {
            "simple_name": "డాక్టర్ పరీక్ష అవసరమైన మచ్చ",
            "explanation": "ఇది ఒక సాధారణ రకమైన చర్మ క్యాన్సర్‌లా కనిపించవచ్చు. మంచి విషయం ఏమిటంటే: ఇది సాధారణంగా నెమ్మదిగా పెరుగుతుంది మరియు ముందుగా గుర్తిస్తే సులభంగా చికిత్స చేయవచ్చు. దీన్ని పరీక్షించుకోవడం ముఖ్యం.",
        },
        "melanoma": {
            "simple_name": "తక్షణ శ్రద్ధ అవసరమైన మచ్చ",
            "explanation": "ఇది తక్షణ వైద్య సహాయం అవసరమైన మరింత తీవ్రమైన చర్మ పరిస్థితిలా కనిపించవచ్చు. దయచేసి ఆలస్యం చేయకండి — వీలైనంత త్వరగా డాక్టర్‌తో పరీక్షించుకోండి.",
        },
    },
    "ta": {
        "melanocytic_nevi": {
            "simple_name": "ஒரு சாதாரண மச்சம்",
            "explanation": "இது ஒரு அன்றாட மச்சம் போல தெரிகிறது. பெரும்பாலான மக்களுக்கு பல மச்சங்கள் இருக்கும், அவை பொதுவாக கவலைப்பட வேண்டியதில்லை.",
        },
        "benign_keratosis": {
            "simple_name": "தீங்கற்ற தோல் திட்டு",
            "explanation": "இது வயதாகும்போது அல்லது நீண்ட காலம் வெயிலில் இருப்பதால் பலருக்கும் ஏற்படும் கரடுமுரடான அல்லது செதில் போன்ற திட்டு போல தெரிகிறது. இது பொதுவாக தீங்கற்றது.",
        },
        "dermatofibroma": {
            "simple_name": "தீங்கற்ற கட்டி",
            "explanation": "இது தோலுக்கு அடியில் உள்ள சிறிய, திடமான கட்டி போல தெரிகிறது. இவை பொதுவானவை மற்றும் ஆபத்தானவை அல்ல.",
        },
        "vascular_lesion": {
            "simple_name": "இரத்த நாள அடையாளம்",
            "explanation": "இது தோலின் மேற்பரப்புக்கு அருகில் உள்ள சிறிய இரத்த நாளங்களால் ஏற்பட்ட அடையாளம் போல தெரிகிறது, பிறப்பு மச்சம் போல. பொதுவாக தீங்கற்றது.",
        },
        "actinic_keratoses": {
            "simple_name": "வெயிலால் பாதிக்கப்பட்ட திட்டு",
            "explanation": "இது பல ஆண்டுகள் வெயிலில் இருந்ததால் ஏற்பட்ட கரடுமுரடான, செதில் போன்ற திட்டு போல தெரிகிறது. இது பொதுவாக அவசரநிலை அல்ல, ஆனால் இதை பரிசோதிப்பது நல்லது, ஏனெனில் புறக்கணித்தால் இது சில நேரங்களில் மேலும் தீவிரமாக மாறலாம்.",
        },
        "basal_cell_carcinoma": {
            "simple_name": "மருத்துவர் பரிசோதனை தேவைப்படும் புள்ளி",
            "explanation": "இது ஒரு பொதுவான வகை சரும புற்றுநோயாக இருக்கலாம். நல்ல செய்தி என்னவென்றால்: இந்த வகை பொதுவாக மெதுவாக வளரும், மேலும் ஆரம்பத்திலேயே கண்டறிந்தால் எளிதில் குணப்படுத்தக்கூடியது. இதை பரிசோதிப்பது முக்கியம்.",
        },
        "melanoma": {
            "simple_name": "உடனடி கவனம் தேவைப்படும் புள்ளி",
            "explanation": "இது உடனடி மருத்துவ கவனம் தேவைப்படும் மிகவும் தீவிரமான சரும நிலையாக இருக்கலாம். தயவுசெய்து காத்திருக்க வேண்டாம் — முடிந்தவரை விரைவில் மருத்துவரிடம் பரிசோதனை செய்யுங்கள்.",
        },
    },
}

RISK_STYLE = {
    "en": {
        "low": {"emoji": "🟢", "banner_word": "Likely Low Concern"},
        "medium": {"emoji": "🟠", "banner_word": "Worth checking"},
        "high": {"emoji": "🔴", "banner_word": "Please see a doctor"},
    },
    "hi": {
        "low": {"emoji": "🟢", "banner_word": "संभवतः चिंता की बात नहीं"},
        "medium": {"emoji": "🟠", "banner_word": "जांच कराना बेहतर होगा"},
        "high": {"emoji": "🔴", "banner_word": "कृपया डॉक्टर से मिलें"},
    },
    "te": {
        "low": {"emoji": "🟢", "banner_word": "పెద్దగా ఆందోళన అక్కర్లేదు"},
        "medium": {"emoji": "🟠", "banner_word": "పరీక్షించుకోవడం మంచిది"},
        "high": {"emoji": "🔴", "banner_word": "దయచేసి డాక్టర్‌ను సంప్రదించండి"},
    },
    "ta": {
        "low": {"emoji": "🟢", "banner_word": "பெரிதாக கவலைப்பட வேண்டாம்"},
        "medium": {"emoji": "🟠", "banner_word": "பரிசோதிப்பது நல்லது"},
        "high": {"emoji": "🔴", "banner_word": "தயவுசெய்து மருத்துவரை அணுகவும்"},
    },
}

CONFIDENCE_WORDS = {
    "en": {
        0.75: "pretty sure",
        0.5: "fairly confident",
        0.3: "somewhat confident",
        0.0: "not very confident",
    },
    "hi": {
        0.75: "काफी हद तक निश्चित",
        0.5: "अच्छे-खासे आश्वस्त",
        0.3: "थोड़े आश्वस्त",
        0.0: "बहुत आश्वस्त नहीं",
    },
    "te": {
        0.75: "చాలా వరకు ఖచ్చితంగా",
        0.5: "బాగా నమ్మకంగా",
        0.3: "కొంతవరకు నమ్మకంగా",
        0.0: "పెద్దగా నమ్మకంగా లేము",
    },
    "ta": {
        0.75: "மிகவும் உறுதியாக",
        0.5: "நல்ல அளவு நம்பிக்கையுடன்",
        0.3: "ஓரளவு நம்பிக்கையுடன்",
        0.0: "அதிக நம்பிக்கை இல்லை",
    },
}


# ---------------------------------------------------------------------------
# Care tips — PER CLASS, per language.
# Only used for "low" risk results (see main()), and picked by the model's
# actual top predicted class, so a mole gets mole-appropriate tips, a
# vascular mark gets different tips, etc. GENERAL_CARE_TIPS is a fallback
# only, for the rare case a class name isn't found in this map.
# ---------------------------------------------------------------------------
CLASS_CARE_TIPS = {
    "en": {
        "melanocytic_nevi": [
            "🔍 Do a monthly self-check using the ABCDE rule: Asymmetry, Border irregularity, Color changes, Diameter growth, and Evolving over time.",
            "☀️ Protect it from sunburn with SPF 30+ sunscreen or clothing — sun exposure is the main thing that can cause a mole to change.",
            "✋ Avoid picking, scratching, or repeatedly rubbing the mole (e.g., from tight clothing or jewelry).",
            "📸 Photograph it today with something for scale (like a coin) next to it, so you can compare later.",
            "🩹 If it ever bleeds without an injury, or suddenly itches persistently, get it looked at.",
        ],
        "benign_keratosis": [
            "🧴 Moisturize the area regularly — a fragrance-free, thick moisturizer helps keep rough patches from cracking.",
            "🚫 Resist the urge to pick, scratch, or peel off the flaky surface; this can cause irritation, bleeding, or infection.",
            "☀️ Use sunscreen on the patch and surrounding skin, since sun exposure is linked to these forming.",
            "🧼 Gently exfoliate with a mild cleanser rather than scrubbing hard, if it feels rough.",
            "👀 It generally doesn't need treatment, but if it suddenly grows quickly, changes color unevenly, or becomes tender, have a doctor take a look.",
        ],
        "dermatofibroma": [
            "✋ Avoid shaving directly over the bump or bumping it hard — these can bleed more than expected because of fibrous tissue underneath.",
            "🧴 Keep the surrounding skin moisturized; the bump itself usually needs no special product.",
            "🚫 Don't try to squeeze or pop it — it isn't a cyst or pimple, and it won't drain.",
            "🩹 If it becomes painful, changes shape, or starts growing noticeably, mention it at your next doctor visit.",
            "👕 If it's in a spot that rubs against clothing, a soft bandage can protect it from friction.",
        ],
        "vascular_lesion": [
            "☀️ Use sunscreen over it, as sun exposure can sometimes make these marks more noticeable.",
            "✋ Avoid friction or trauma to the area (like tight straps or repeated scratching), since these are made of small blood vessels and can bleed more easily if injured.",
            "🩹 If it starts bleeding easily, grows quickly, or changes color, get it checked.",
            "🧴 No special treatment is usually needed — plain moisturizer is fine if the skin around it feels dry.",
            "📸 Take a reference photo now so you can tell if its size or color changes over the months ahead.",
        ],
    },
    "hi": {
        "melanocytic_nevi": [
            "🔍 महीने में एक बार ABCDE नियम से खुद जांच करें: विषमता (Asymmetry), असमान किनारे (Border), रंग में बदलाव (Color), आकार बढ़ना (Diameter), और समय के साथ बदलाव (Evolving)।",
            "☀️ इसे धूप की जलन से बचाने के लिए SPF 30+ सनस्क्रीन लगाएं या कपड़ों से ढकें — धूप ही मुख्य वजह है जिससे तिल में बदलाव आ सकता है।",
            "✋ तिल को खुजलाने, नोचने या बार-बार रगड़ने (जैसे तंग कपड़े या गहनों से) से बचें।",
            "📸 आज ही इसकी फोटो लें, साथ में कोई सिक्का रखकर, ताकि बाद में आकार की तुलना कर सकें।",
            "🩹 अगर बिना किसी चोट के यह कभी खून बहाए, या अचानक लगातार खुजली होने लगे, तो इसे दिखवाएं।",
        ],
        "benign_keratosis": [
            "🧴 इस जगह को नियमित रूप से नमीयुक्त रखें — बिना खुशबू वाला गाढ़ा मॉइस्चराइज़र खुरदरे धब्बे को फटने से बचाने में मदद करता है।",
            "🚫 इसे नोचने, खुजलाने या परतदार सतह को छीलने से बचें; इससे जलन, खून बहना या संक्रमण हो सकता है।",
            "☀️ धब्बे और उसके आस-पास की त्वचा पर सनस्क्रीन लगाएं, क्योंकि धूप इनके बनने से जुड़ी होती है।",
            "🧼 अगर यह खुरदरा महसूस हो, तो ज़ोर से रगड़ने के बजाय हल्के क्लींज़र से धीरे से साफ़ करें।",
            "👀 आमतौर पर इसे इलाज की ज़रूरत नहीं होती, लेकिन अगर यह अचानक तेज़ी से बढ़े, असमान रूप से रंग बदले, या दर्द करने लगे, तो डॉक्टर को दिखाएं।",
        ],
        "dermatofibroma": [
            "✋ गांठ के ऊपर सीधे शेव करने या इसे ज़ोर से टकराने से बचें — नीचे मौजूद रेशेदार ऊतक की वजह से यह उम्मीद से ज़्यादा खून बहा सकती है।",
            "🧴 आस-पास की त्वचा को नमीयुक्त रखें; गांठ को खुद किसी खास उत्पाद की ज़रूरत नहीं होती।",
            "🚫 इसे दबाने या फोड़ने की कोशिश न करें — यह कोई सिस्ट या फुंसी नहीं है, और यह निकलेगी नहीं।",
            "🩹 अगर यह दर्द करने लगे, आकार बदले, या स्पष्ट रूप से बढ़ने लगे, तो अपने अगले डॉक्टर विज़िट में इसका ज़िक्र करें।",
            "👕 अगर यह ऐसी जगह है जो कपड़ों से रगड़ खाती है, तो एक नरम पट्टी इसे रगड़ से बचा सकती है।",
        ],
        "vascular_lesion": [
            "☀️ इसके ऊपर सनस्क्रीन लगाएं, क्योंकि धूप कभी-कभी इन निशानों को और स्पष्ट बना सकती है।",
            "✋ इस जगह पर रगड़ या चोट लगने से बचें (जैसे तंग पट्टियां या बार-बार खुजलाना), क्योंकि ये छोटी रक्त वाहिकाओं से बनी होती हैं और चोट लगने पर आसानी से खून बहा सकती हैं।",
            "🩹 अगर इससे आसानी से खून बहने लगे, यह तेज़ी से बढ़े, या रंग बदले, तो जांच करवाएं।",
            "🧴 आमतौर पर किसी खास इलाज की ज़रूरत नहीं होती — अगर आस-पास की त्वचा सूखी महसूस हो तो सामान्य मॉइस्चराइज़र ठीक है।",
            "📸 अभी एक संदर्भ फोटो लें ताकि आने वाले महीनों में इसके आकार या रंग में बदलाव पता चल सके।",
        ],
    },
    "te": {
        "melanocytic_nevi": [
            "🔍 నెలకు ఒకసారి ABCDE నియమంతో స్వీయ పరిశీలన చేయండి: అసమానత (Asymmetry), అసమాన అంచులు (Border), రంగు మార్పులు (Color), పరిమాణం పెరగడం (Diameter), మరియు కాలక్రమేణా మారడం (Evolving).",
            "☀️ SPF 30+ సన్‌స్క్రీన్ లేదా దుస్తులతో దీన్ని ఎండ నుండి రక్షించండి — మచ్చ మారడానికి ప్రధాన కారణం ఎండకు గురికావడమే.",
            "✋ మచ్చను గోకడం, రుద్దడం లేదా (బిగుతైన బట్టలు లేదా నగలతో) పదేపదే రాపిడికి గురిచేయడం మానుకోండి.",
            "📸 పోల్చి చూసుకోవడానికి, ఈరోజే దాని పక్కన ఒక నాణెం పెట్టి ఫోటో తీయండి.",
            "🩹 గాయం లేకుండా ఇది రక్తస్రావం అయితే, లేదా అకస్మాత్తుగా నిరంతరం దురద పెడితే, పరీక్షించుకోండి.",
        ],
        "benign_keratosis": [
            "🧴 ఆ ప్రాంతాన్ని క్రమం తప్పకుండా తేమగా ఉంచండి — సువాసన లేని మందపాటి మాయిశ్చరైజర్ గరుకైన మచ్చ పగలకుండా సహాయపడుతుంది.",
            "🚫 పొట్టు లాంటి ఉపరితలాన్ని గోకడం, రుద్దడం లేదా ఒలవడం మానుకోండి; దీనివల్ల చికాకు, రక్తస్రావం లేదా ఇన్ఫెక్షన్ రావచ్చు.",
            "☀️ మచ్చ మీద మరియు చుట్టుపక్కల చర్మంపై సన్‌స్క్రీన్ వాడండి, ఎందుకంటే ఎండ వీటి ఏర్పాటుకు సంబంధించినది.",
            "🧼 ఇది గరుకుగా అనిపిస్తే, గట్టిగా రుద్దే బదులు తేలికపాటి క్లెన్సర్‌తో మెల్లగా శుభ్రం చేయండి.",
            "👀 దీనికి సాధారణంగా చికిత్స అవసరం లేదు, కానీ ఇది అకస్మాత్తుగా వేగంగా పెరిగినా, అసమానంగా రంగు మారినా, లేదా నొప్పిగా అనిపించినా, డాక్టర్‌ను సంప్రదించండి.",
        ],
        "dermatofibroma": [
            "✋ గడ్డ మీద నేరుగా షేవ్ చేయడం లేదా గట్టిగా తాకడం మానుకోండి — దాని కింద ఉన్న ఫైబరస్ కణజాలం వల్ల ఇది ఊహించిన దానికంటే ఎక్కువ రక్తస్రావం కావచ్చు.",
            "🧴 చుట్టుపక్కల చర్మాన్ని తేమగా ఉంచండి; గడ్డకు స్వయంగా ప్రత్యేక ఉత్పత్తి అవసరం లేదు.",
            "🚫 దీన్ని నొక్కి పిండటానికి ప్రయత్నించవద్దు — ఇది సిస్ట్ లేదా మొటిమ కాదు, మరియు ఇది బయటకు రాదు.",
            "🩹 ఇది నొప్పిగా మారితే, ఆకారం మారితే, లేదా గణనీయంగా పెరగడం మొదలైతే, మీ తదుపరి డాక్టర్ సందర్శనలో దీని గురించి చెప్పండి.",
            "👕 ఇది బట్టలతో రాపిడికి గురయ్యే ప్రదేశంలో ఉంటే, మృదువైన బ్యాండేజ్ దీన్ని రాపిడి నుండి రక్షించగలదు.",
        ],
        "vascular_lesion": [
            "☀️ దీని మీద సన్‌స్క్రీన్ వాడండి, ఎందుకంటే ఎండ కొన్నిసార్లు ఈ గుర్తులను మరింత స్పష్టంగా చేయగలదు.",
            "✋ ఈ ప్రాంతంపై రాపిడి లేదా గాయం (బిగుతైన పట్టీలు లేదా పదేపదే గోకడం వంటివి) రాకుండా చూసుకోండి, ఎందుకంటే ఇవి చిన్న రక్తనాళాలతో ఏర్పడతాయి మరియు గాయమైతే సులభంగా రక్తస్రావం కావచ్చు.",
            "🩹 ఇది సులభంగా రక్తస్రావం కావడం మొదలుపెడితే, వేగంగా పెరిగితే, లేదా రంగు మారితే, పరీక్షించుకోండి.",
            "🧴 సాధారణంగా ప్రత్యేక చికిత్స అవసరం లేదు — చుట్టుపక్కల చర్మం పొడిగా అనిపిస్తే సాధారణ మాయిశ్చరైజర్ సరిపోతుంది.",
            "📸 రాబోయే నెలల్లో దీని పరిమాణం లేదా రంగు మారుతుందో లేదో చెప్పగలిగేలా ఇప్పుడే ఒక రిఫరెన్స్ ఫోటో తీసుకోండి.",
        ],
    },
    "ta": {
        "melanocytic_nevi": [
            "🔍 மாதம் ஒருமுறை ABCDE விதியைப் பயன்படுத்தி சுயபரிசோதனை செய்யுங்கள்: சமச்சீரின்மை (Asymmetry), ஒழுங்கற்ற விளிம்பு (Border), நிற மாற்றங்கள் (Color), அளவு அதிகரிப்பு (Diameter), காலப்போக்கில் மாறுதல் (Evolving).",
            "☀️ SPF 30+ சன்ஸ்கிரீன் அல்லது ஆடைகள் மூலம் இதை வெயிலில் இருந்து பாதுகாக்கவும் — வெயில் பட வேண்டியதே மச்சம் மாறுவதற்கு முக்கிய காரணம்.",
            "✋ மச்சத்தை கீறுவது, தேய்ப்பது அல்லது (இறுக்கமான ஆடைகள் அல்லது நகைகளால்) மீண்டும் மீண்டும் தேய்க்கப்படுவதைத் தவிர்க்கவும்.",
            "📸 ஒப்பிட்டு பார்ப்பதற்காக, இன்றே அதன் அருகில் ஒரு நாணயத்தை வைத்து புகைப்படம் எடுக்கவும்.",
            "🩹 காயம் இல்லாமல் இது ரத்தம் வந்தால், அல்லது திடீரென தொடர்ந்து அரிப்பு ஏற்பட்டால், பரிசோதிக்கவும்.",
        ],
        "benign_keratosis": [
            "🧴 அந்த பகுதியை தொடர்ந்து ஈரப்பதமாக வைத்திருங்கள் — வாசனை இல்லாத அடர்த்தியான மாய்ஸ்சரைசர் கரடுமுரடான திட்டு வெடிக்காமல் இருக்க உதவும்.",
            "🚫 செதில் போன்ற மேற்பரப்பை கீறுவது, தேய்ப்பது அல்லது உரிப்பதைத் தவிர்க்கவும்; இது எரிச்சல், ரத்தப்போக்கு அல்லது தொற்றுக்கு வழிவகுக்கும்.",
            "☀️ திட்டு மற்றும் அதைச் சுற்றியுள்ள சருமத்தில் சன்ஸ்கிரீன் பயன்படுத்தவும், ஏனெனில் வெயில் இவை ஏற்படுவதற்கு தொடர்புடையது.",
            "🧼 இது கரடுமுரடாக இருந்தால், கடினமாக தேய்ப்பதற்கு பதிலாக மென்மையான க்ளென்சரால் மெதுவாக சுத்தம் செய்யுங்கள்.",
            "👀 இதற்கு பொதுவாக சிகிச்சை தேவையில்லை, ஆனால் இது திடீரென வேகமாக வளர்ந்தால், சமமற்ற முறையில் நிறம் மாறினால், அல்லது வலியை ஏற்படுத்தினால், மருத்துவரிடம் காட்டவும்.",
        ],
        "dermatofibroma": [
            "✋ கட்டியின் மேல் நேரடியாக ஷேவ் செய்வது அல்லது கடினமாக மோதுவதைத் தவிர்க்கவும் — அதற்கு அடியில் உள்ள இழை திசு காரணமாக இது எதிர்பார்த்ததை விட அதிகமாக ரத்தம் வரலாம்.",
            "🧴 சுற்றியுள்ள சருமத்தை ஈரப்பதமாக வைத்திருங்கள்; கட்டிக்கு தனியாக எந்த தயாரிப்பும் தேவையில்லை.",
            "🚫 இதை அழுத்தி வெளியேற்ற முயற்சிக்காதீர்கள் — இது ஒரு சிஸ்ட் அல்லது பரு அல்ல, மேலும் இது வெளியேறாது.",
            "🩹 இது வலியை ஏற்படுத்தினால், வடிவம் மாறினால், அல்லது கவனிக்கத்தக்க அளவில் வளர ஆரம்பித்தால், உங்கள் அடுத்த மருத்துவர் வருகையில் இதைப் பற்றி கூறுங்கள்.",
            "👕 இது ஆடைகளுடன் உராயும் இடத்தில் இருந்தால், ஒரு மென்மையான கட்டு இதை உராய்விலிருந்து பாதுகாக்கும்.",
        ],
        "vascular_lesion": [
            "☀️ இதன் மேல் சன்ஸ்கிரீன் பயன்படுத்துங்கள், ஏனெனில் வெயில் சில நேரங்களில் இந்த அடையாளங்களை மேலும் தெளிவாக்கும்.",
            "✋ இந்த பகுதியில் உராய்வு அல்லது காயத்தை (இறுக்கமான பட்டைகள் அல்லது மீண்டும் மீண்டும் கீறுதல் போன்றவை) தவிர்க்கவும், ஏனெனில் இவை சிறிய இரத்த நாளங்களால் ஆனவை, காயமடைந்தால் எளிதில் ரத்தம் வரலாம்.",
            "🩹 இது எளிதாக ரத்தம் வர ஆரம்பித்தால், வேகமாக வளர்ந்தால், அல்லது நிறம் மாறினால், பரிசோதிக்கவும்.",
            "🧴 பொதுவாக சிறப்பு சிகிச்சை தேவையில்லை — சுற்றியுள்ள சருமம் வறண்டதாக இருந்தால் சாதாரண மாய்ஸ்சரைசர் போதுமானது.",
            "📸 வரும் மாதங்களில் அதன் அளவு அல்லது நிறம் மாறுகிறதா என்று சொல்ல முடியும்படி இப்போதே ஒரு குறிப்பு புகைப்படத்தை எடுத்துக் கொள்ளுங்கள்.",
        ],
    },
}

# Fallback list, used only if a predicted class isn't found in CLASS_CARE_TIPS above.
GENERAL_CARE_TIPS = {
    "en": [
        "☀️ Use sunscreen (SPF 30+) daily, and wear a hat or cover up during 10am–4pm when the sun is strongest.",
        "🧴 Keep skin moisturized to help it stay healthy.",
        "📸 Take a photo of the spot today so you can easily notice if it changes size, shape, or color later.",
    ],
    "hi": [
        "☀️ रोज़ाना सनस्क्रीन (SPF 30+) लगाएं, और सुबह 10 बजे से शाम 4 बजे तक टोपी पहनें या शरीर ढककर रखें।",
        "🧴 त्वचा को स्वस्थ रखने के लिए इसे नमीयुक्त रखें।",
        "📸 आज ही इस निशान की एक फोटो लें, ताकि बाद में बदलाव पहचान सकें।",
    ],
    "te": [
        "☀️ ప్రతిరోజూ సన్‌స్క్రీన్ (SPF 30+) వాడండి, ఎండ బలంగా ఉండే ఉదయం 10 నుండి సాయంత్రం 4 గంటల మధ్య టోపీ ధరించండి.",
        "🧴 చర్మాన్ని ఆరోగ్యంగా ఉంచుకోవడానికి తేమగా ఉంచుకోండి.",
        "📸 ఈ మచ్చ యొక్క ఫోటోను ఈరోజే తీసుకోండి.",
    ],
    "ta": [
        "☀️ தினமும் சன்ஸ்கிரீன் (SPF 30+) பயன்படுத்தவும், வெயில் அதிகமாக இருக்கும் நேரத்தில் தொப்பி அணியவும்.",
        "🧴 சருமத்தை ஆரோக்கியமாக வைத்திருக்க ஈரப்பதமாக வைத்திருங்கள்.",
        "📸 இந்த புள்ளியின் புகைப்படத்தை இன்றே எடுத்துக் கொள்ளுங்கள்.",
    ],
}


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    return model, class_names


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def confidence_words(prob: float, lang: str) -> str:
    """Turn a raw probability into a plain-language confidence phrase."""
    words = CONFIDENCE_WORDS[lang]
    if prob >= 0.75:
        return words[0.75]
    if prob >= 0.5:
        return words[0.5]
    if prob >= 0.3:
        return words[0.3]
    return words[0.0]


def care_tips_for(top_class: str, lang: str):
    """Return care tips specific to the predicted class, falling back to
    a short general list only if the class isn't in our per-class map."""
    return CLASS_CARE_TIPS.get(lang, {}).get(top_class, GENERAL_CARE_TIPS[lang])


def main():
    # Language picker drives every string below it, so resolve it first.
    if "lang" not in st.session_state:
        st.session_state.lang = "en"

    st.set_page_config(page_title="Skin Disease Detector", page_icon="🩺", layout="centered")

    lang_col, _ = st.columns([1, 2])
    with lang_col:
        selected_label = st.selectbox(
            UI_TEXT[st.session_state.lang]["language_label"],
            options=list(LANGUAGES.values()),
            index=list(LANGUAGES.keys()).index(st.session_state.lang),
        )
        st.session_state.lang = [k for k, v in LANGUAGES.items() if v == selected_label][0]

    lang = st.session_state.lang
    T = UI_TEXT[lang]

    st.title(T["app_title"])
    st.write(T["intro"])
    st.info(T["disclaimer"])

    uploaded_file = st.file_uploader(T["uploader_label"], type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption=T["photo_caption"], use_container_width=True)

        model, class_names = load_model()
        img_array = preprocess(image)

        with st.spinner(T["spinner"]):
            preds = model.predict(img_array, verbose=0)[0]

        ranked = sorted(zip(class_names, preds), key=lambda x: x[1], reverse=True)
        top_class, top_prob = ranked[0]
        risk = CLASS_RISK.get(top_class, "medium")
        info = CLASS_INFO[lang].get(top_class, {})
        style = RISK_STYLE[lang][risk]

        st.divider()

        # One big, simple headline result
        if risk == "high":
            st.error(f"## {style['emoji']} {style['banner_word']}")
        elif risk == "medium":
            st.warning(f"## {style['emoji']} {style['banner_word']}")
        else:
            st.success(f"## {style['emoji']} {style['banner_word']}")

        st.markdown(f"### {T['this_looks_like']} {info.get('simple_name', top_class)}")
        st.write(
            f"{T['confidence_prefix']} **{confidence_words(top_prob, lang)}** "
            f"{T['confidence_suffix']} ({top_prob*100:.0f}%)."
        )
        st.write(info.get("explanation", ""))

        st.markdown(f"#### {T['what_should_you_do']}")
        if risk == "high":
            st.write(T["advice_high"])
        elif risk == "medium":
            st.write(T["advice_medium"])
        else:
            st.write(T["advice_low"])
            st.markdown(f"##### {T['care_tips_header']}")
            st.caption(T["care_tips_note"])
            for tip in care_tips_for(top_class, lang):
                st.write(tip)

        st.caption(T["footer_note"])

        # Optional details for anyone curious
        with st.expander(T["expander_label"]):
            for cls, prob in ranked:
                label = CLASS_INFO[lang].get(cls, {}).get("simple_name", cls.replace("_", " ").title())
                st.write(f"{label} — {prob*100:.1f}%")
                st.progress(float(prob))


if __name__ == "__main__":
    main()