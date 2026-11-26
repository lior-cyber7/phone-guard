import type { GuardState, Lang } from './types';

export interface CopyBundle {
  brand: string;
  nav: {
    preview: string;
    memes: string;
    code: string;
    setup: string;
  };
  downloadZip: string;
  downloading: string;
  langToggle: string;
  heroTitle: string;
  heroSubtitle: string;
  modeSimulator: string;
  modeWebcam: string;
  simPickup: string;
  simPutDown: string;
  simTriggerNow: string;
  simPhoneHeld: string;
  simPhoneOnDesk: string;
  simNoPhone: string;
  webcamStart: string;
  webcamStop: string;
  webcamLoadingModel: string;
  webcamReady: string;
  webcamErrorHint: string;
  hotkeys: {
    pause: string;
    resume: string;
    mute: string;
    unmute: string;
    nextMeme: string;
    overlayOn: string;
    overlayOff: string;
    reset: string;
  };
  fsm: {
    title: string;
    confirmProgress: string;
    absenceTimer: string;
    cooldownTimer: string;
    states: Record<GuardState | 'PAUSED', string>;
  };
  settings: {
    title: string;
    strategy: string;
    strategyOptions: {
      hybrid: string;
      proximity: string;
      sustained: string;
    };
    playbackMode: string;
    modeUntilGone: string;
    modePlayOnce: string;
    confirmFrames: string;
    absenceSec: string;
    cooldownSec: string;
    confidence: string;
    jackpotChance: string;
    monitorIndex: string;
    useRoi: string;
    deskRejection: string;
    processEveryN: string;
    cameraSource: string;
  };
  memes: {
    title: string;
    subtitle: string;
    uploadBtn: string;
    resetBtn: string;
    emptyTitle: string;
    emptyDesc: string;
    testPlay: string;
    jackpotBadge: string;
    regularBadge: string;
    toggleJackpot: string;
    remove: string;
  };
  code: {
    title: string;
    subtitle: string;
    copyFile: string;
    copied: string;
    syncedNote: string;
  };
  setup: {
    title: string;
    subtitle: string;
    stepsTitle: string;
    steps: Array<{ title: string; detail: string; cmd?: string }>;
    phoneCamTitle: string;
    phoneCamItems: Array<{ name: string; url: string; note: string }>;
    troubleTitle: string;
    troubleItems: Array<{ issue: string; fix: string }>;
  };
  overlay: {
    jackpotBanner: string;
    stoppingIn: string;
    stopBtn: string;
    nextBtn: string;
    muteBtn: string;
    unmuteBtn: string;
  };
}

export const COPY: Record<Lang, CopyBundle> = {
  ar: {
    brand: 'PhoneGuard Memes',
    nav: {
      preview: 'المعاينة الحية',
      memes: 'مكتبة الميمز',
      code: 'ملفات البايثون',
      setup: 'دليل ويندوز',
    },
    downloadZip: 'تحميل المشروع (.zip)',
    downloading: 'جاري التجهيز...',
    langToggle: 'English',
    heroTitle: 'جرّب PhoneGuard Memes هنا مباشرة ثم نزّل مشروع البايثون الكامل',
    heroSubtitle:
      'اختبر آلة الحالات، منع الوميض (Anti-Flicker)، والتشغيل التلقائي للميمز بملء الشاشة بالكاميرا الحقيقية أو بالمحاكي التفاعلي. أي تعديل في الإعدادات ينحفظ تلقائياً داخل config.yaml عند التحميل.',
    modeSimulator: 'المحاكي التفاعلي (بدون كاميرا)',
    modeWebcam: 'الكاميرا الحية (AI حقيقي)',
    simPickup: 'رفع الهاتف باليد',
    simPutDown: 'وضع الهاتف على المكتب',
    simTriggerNow: 'تشغيل فوري للاختبار',
    simPhoneHeld: 'الهاتف ممسوك باليد (تفعيل)',
    simPhoneOnDesk: 'الهاتف على المكتب (مُتجاهل)',
    simNoPhone: 'لا يوجد هاتف',
    webcamStart: 'تشغيل الكاميرا والذكاء الاصطناعي',
    webcamStop: 'إيقاف الكاميرا',
    webcamLoadingModel: 'جاري تحميل نموذج الرؤية الحاسوبية...',
    webcamReady: 'الكاميرا تعمل — ارفع هاتفك أمام العدسة',
    webcamErrorHint: 'تعذر فتح الكاميرا (أو تم رفض الإذن). يمكنك المتابعة فوراً باستخدام المحاكي التفاعلي.',
    hotkeys: {
      pause: 'إيقاف مؤقت (P)',
      resume: 'استئناف (P)',
      mute: 'كتم الصوت (M)',
      unmute: 'تشغيل الصوت (M)',
      nextMeme: 'الميم التالي (N)',
      overlayOn: 'إخفاء التراكب (D)',
      overlayOff: 'إظهار التراكب (D)',
      reset: 'إعادة ضبط',
    },
    fsm: {
      title: 'حالة النظام الحية',
      confirmProgress: 'إطارات التأكيد',
      absenceTimer: 'مهلة التوقف بعد ترك الهاتف',
      cooldownTimer: 'فترة التهدئة',
      states: {
        IDLE: 'خامل (IDLE)',
        DETECTING: 'جاري التأكيد (DETECTING)',
        PLAYING: 'يعرض الميم (PLAYING)',
        COOLDOWN: 'فترة تهدئة (COOLDOWN)',
        PAUSED: 'متوقف مؤقتاً (PAUSED)',
      },
    },
    settings: {
      title: 'ضبط الإعدادات (تُصدر في config.yaml)',
      strategy: 'استراتيجية التقاط الهاتف',
      strategyOptions: {
        hybrid: 'هجين (قرب اليد أو ثقة مستمرة)',
        proximity: 'قرب اليد/الشخص فقط',
        sustained: 'ثقة عالية مستمرة فقط',
      },
      playbackMode: 'وضع التشغيل',
      modeUntilGone: 'تشغيل حتى يختفي الهاتف',
      modePlayOnce: 'تشغيل الفيديو مرة واحدة',
      confirmFrames: 'إطارات التأكيد (X)',
      absenceSec: 'ثواني الاختفاء قبل الإيقاف (Y)',
      cooldownSec: 'فترة التهدئة (ثانية)',
      confidence: 'حد الثقة (Confidence)',
      jackpotChance: 'نسبة الجاكبوت',
      monitorIndex: 'رقم الشاشة المستهدفة',
      useRoi: 'تفعيل منطقة الاهتمام (ROI)',
      deskRejection: 'رفض الهاتف الثابت على المكتب',
      processEveryN: 'معالجة كل N إطار',
      cameraSource: 'مصدر الكاميرا في البايثون',
    },
    memes: {
      title: 'مكتبة الميمز (مجلد ./memes)',
      subtitle:
        'يختار النظام فيديو عشوائياً بدون تكرار مرتين متتاليتين حتى يمر على الجميع. يمكنك رفع فيديوهاتك (.mp4, .webm, .gif) بأسماء عربية لتجربتها هنا مباشرة.',
      uploadBtn: 'إضافة فيديو / GIF للتجربة',
      resetBtn: 'استعادة الميمز الافتراضية',
      emptyTitle: 'لا توجد فيديوهات ميمز حالياً',
      emptyDesc: 'أضف فيديو من جهازك أو استعد الميمز الجاهزة.',
      testPlay: 'تشغيل تجريبي',
      jackpotBadge: 'جاكبوت',
      regularBadge: 'عادي',
      toggleJackpot: 'تحويل لجاكبوت/عادي',
      remove: 'حذف',
    },
    code: {
      title: 'كود مشروع البايثون الكامل',
      subtitle: 'تصفح كل ملف قبل التحميل. ملف config.yaml يتحدث تلقائياً حسب اختياراتك.',
      copyFile: 'نسخ الملف',
      copied: 'تم النسخ',
      syncedNote: 'متزامن مع إعداداتك الحالية',
    },
    setup: {
      title: 'تشغيل المشروع على ويندوز 10/11 في أقل من 5 دقائق',
      subtitle: 'بعد الضغط على "تحميل المشروع (.zip)" وفك الضغط، اتبع الخطوات التالية:',
      stepsTitle: 'خطوات التثبيت والتشغيل',
      steps: [
        {
          title: '1. تثبيت Python 3.10+ (64-bit) و VLC (64-bit)',
          detail:
            'ثبّت Python مع تفعيل خيار Add python.exe to PATH، وثبّت VLC نسخة 64-bit في المسار الافتراضي لدعم العرض بملء الشاشة مع الصوت.',
        },
        {
          title: '2. إنشاء البيئة الافتراضية وتثبيت المكتبات',
          detail: 'افتح PowerShell داخل مجلد phoneguard بعد فك الضغط ونفّذ:',
          cmd: 'python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npip install -r requirements.txt',
        },
        {
          title: '3. وضع فيديوهات الميمز',
          detail: 'ضع ملفات .mp4 أو .mkv أو .webm أو .gif داخل مجلد memes\\ (يدعم الأسماء العربية).',
        },
        {
          title: '4. تشغيل الاختبارات ثم التطبيق',
          detail: 'يمكنك التشغيل من الطرفية أو بالضغط على F5 داخل VS Code:',
          cmd: 'pytest -v\npython -m phoneguard.main',
        },
      ],
      phoneCamTitle: 'استخدام كاميرا الهاتف عبر الشبكة (Wi-Fi)',
      phoneCamItems: [
        {
          name: 'IP Webcam (أندرويد)',
          url: 'http://192.168.1.5:8080/video',
          note: 'شغّل التطبيق واختر Start server ثم مرّر الرابط عبر --source أو config.yaml',
        },
        {
          name: 'DroidCam (أندرويد / آيفون)',
          url: 'http://192.168.1.5:4747/video',
          note: 'أو استخدم رقم الكاميرا الافتراضية على ويندوز مثل --source 1',
        },
      ],
      troubleTitle: 'حل المشاكل الشائعة',
      troubleItems: [
        {
          issue: 'الكاميرا لا تفتح',
          fix: 'أغلق Zoom/Teams، تأكد من أذونات الكاميرا في إعدادات ويندوز، أو جرّب --source 1.',
        },
        {
          issue: 'مكتبة VLC غير موجودة أو بدون صوت',
          fix: 'تأكد من تثبيت VLC نسخة 64-bit لتطابق بايثون 64-bit في C:\\Program Files\\VideoLAN\\VLC.',
        },
        {
          issue: 'انخفاض FPS على المعالج (CPU)',
          fix: 'اجعل process_every_n_frames = 2 وقلل input_size إلى 416 أو فعّل منطقة ROI.',
        },
      ],
    },
    overlay: {
      jackpotBanner: 'جاكبوت نادر!',
      stoppingIn: 'يتوقف التشغيل خلال',
      stopBtn: 'إيقاف (Esc)',
      nextBtn: 'الميم التالي (N)',
      muteBtn: 'كتم (M)',
      unmuteBtn: 'صوت (M)',
    },
  },
  en: {
    brand: 'PhoneGuard Memes',
    nav: {
      preview: 'Live Preview',
      memes: 'Meme Deck',
      code: 'Python Files',
      setup: 'Windows Setup',
    },
    downloadZip: 'Download Project (.zip)',
    downloading: 'Packaging...',
    langToggle: 'العربية',
    heroTitle: 'Test PhoneGuard Memes live in your browser, then download the Windows Python project',
    heroSubtitle:
      'Try the finite state machine, anti-flicker hysteresis, and fullscreen meme trigger using either your live webcam or the interactive test canvas. Any setting you tune here updates config.yaml in your download.',
    modeSimulator: 'Interactive Simulator (No Camera)',
    modeWebcam: 'Live Webcam (Real AI)',
    simPickup: 'Pick Up Phone',
    simPutDown: 'Put Phone Down',
    simTriggerNow: 'Instant Trigger Test',
    simPhoneHeld: 'Phone Held in Hand (Triggers)',
    simPhoneOnDesk: 'Phone on Desk (Ignored)',
    simNoPhone: 'No Phone in Scene',
    webcamStart: 'Start Webcam & AI Detector',
    webcamStop: 'Stop Webcam',
    webcamLoadingModel: 'Loading computer vision model...',
    webcamReady: 'Camera active — pick up a phone in frame',
    webcamErrorHint: 'Could not open webcam (or permission denied). Switch to Interactive Simulator anytime.',
    hotkeys: {
      pause: 'Pause (P)',
      resume: 'Resume (P)',
      mute: 'Mute (M)',
      unmute: 'Unmute (M)',
      nextMeme: 'Next Meme (N)',
      overlayOn: 'Hide Overlay (D)',
      overlayOff: 'Show Overlay (D)',
      reset: 'Reset FSM',
    },
    fsm: {
      title: 'Live State Machine',
      confirmProgress: 'Confirm Frames',
      absenceTimer: 'Absence Timeout',
      cooldownTimer: 'Cooldown Remaining',
      states: {
        IDLE: 'IDLE',
        DETECTING: 'DETECTING',
        PLAYING: 'PLAYING',
        COOLDOWN: 'COOLDOWN',
        PAUSED: 'PAUSED',
      },
    },
    settings: {
      title: 'Settings (Synced to config.yaml)',
      strategy: 'Pickup Heuristic Strategy',
      strategyOptions: {
        hybrid: 'Hybrid (Proximity OR Sustained)',
        proximity: 'Proximity (Hand / Person Only)',
        sustained: 'Sustained High Confidence Only',
      },
      playbackMode: 'Playback Mode',
      modeUntilGone: 'Loop Until Phone Is Gone',
      modePlayOnce: 'Play Video Once',
      confirmFrames: 'Confirm Frames (X)',
      absenceSec: 'Absence Timeout (Y sec)',
      cooldownSec: 'Cooldown (sec)',
      confidence: 'Confidence Threshold',
      jackpotChance: 'Jackpot Chance',
      monitorIndex: 'Target Monitor Index',
      useRoi: 'Enable ROI Crop Box',
      deskRejection: 'Reject Stationary Desk Phones',
      processEveryN: 'Process Every N Frames',
      cameraSource: 'Python Camera Source',
    },
    memes: {
      title: 'Meme Library (./memes folder)',
      subtitle:
        'Uses a shuffle-bag selector so no meme repeats back-to-back until every clip plays. Upload local .mp4, .webm, or .gif files (including Arabic names) to test them fullscreen here.',
      uploadBtn: 'Upload Video / GIF',
      resetBtn: 'Restore Built-in Memes',
      emptyTitle: 'No memes in playlist',
      emptyDesc: 'Upload a video from your computer or restore the built-in test clips.',
      testPlay: 'Preview',
      jackpotBadge: 'Jackpot',
      regularBadge: 'Regular',
      toggleJackpot: 'Toggle Jackpot',
      remove: 'Remove',
    },
    code: {
      title: 'Complete Windows Python Source Code',
      subtitle: 'Inspect every file before downloading. config.yaml updates live from your settings.',
      copyFile: 'Copy File',
      copied: 'Copied',
      syncedNote: 'Live-synced with your settings',
    },
    setup: {
      title: 'Run on Windows 10/11 in Under 5 Minutes',
      subtitle: 'Download the .zip archive above, extract it, and follow these steps:',
      stepsTitle: 'Setup & Launch Steps',
      steps: [
        {
          title: '1. Install 64-bit Python 3.10+ and 64-bit VLC',
          detail:
            'Install Python with "Add python.exe to PATH" enabled, and install 64-bit VLC to the default directory so python-vlc can play fullscreen audio/video.',
        },
        {
          title: '2. Create Virtual Environment & Install Packages',
          detail: 'Open PowerShell inside the extracted phoneguard folder and run:',
          cmd: 'python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npip install -r requirements.txt',
        },
        {
          title: '3. Add Your Meme Videos',
          detail: 'Place .mp4, .mkv, .webm, or .gif clips into memes\\ (Unicode & Arabic names supported).',
        },
        {
          title: '4. Run Tests & Start PhoneGuard',
          detail: 'Launch via terminal or press F5 in VS Code using the included launch.json:',
          cmd: 'pytest -v\npython -m phoneguard.main',
        },
      ],
      phoneCamTitle: 'Using a Phone Camera Over Wi-Fi',
      phoneCamItems: [
        {
          name: 'IP Webcam (Android)',
          url: 'http://192.168.1.5:8080/video',
          note: 'Tap Start server in the app, then pass the URL via --source or config.yaml',
        },
        {
          name: 'DroidCam (Android / iOS)',
          url: 'http://192.168.1.5:4747/video',
          note: 'Or use the Windows DroidCam virtual webcam index via --source 1',
        },
      ],
      troubleTitle: 'Troubleshooting',
      troubleItems: [
        {
          issue: 'Camera fails to open',
          fix: 'Close Zoom/Teams, check Windows Camera Privacy settings, or try --source 1.',
        },
        {
          issue: 'VLC not found or silent',
          fix: 'Ensure 64-bit VLC is installed at C:\\Program Files\\VideoLAN\\VLC to match 64-bit Python.',
        },
        {
          issue: 'Low FPS on CPU',
          fix: 'Set process_every_n_frames to 2, lower input_size to 416, or enable an ROI box.',
        },
      ],
    },
    overlay: {
      jackpotBanner: 'RARE JACKPOT!',
      stoppingIn: 'Stopping in',
      stopBtn: 'Stop (Esc)',
      nextBtn: 'Next Meme (N)',
      muteBtn: 'Mute (M)',
      unmuteBtn: 'Unmute (M)',
    },
  },
};
